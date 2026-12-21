import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { MalloyAnalyticsService } from "../server/analytics.ts";
import { TypingDatabase } from "../server/db.ts";
import {
  DEFAULT_ROW_LIMIT,
  MAX_ROW_LIMIT,
  computeFieldSuggestions,
} from "../server/malloy-guard.ts";
import { resolveRuntimePaths } from "../server/paths.ts";
import type { AppConfig, RomajiTable } from "../shared/types.ts";

const MODEL_RESOURCE_URI = "malloy://model/typing.malloy";

function jsonText(payload: unknown): string {
  return JSON.stringify(payload, null, 2);
}

/**
 * Builds the Typing Summary MCP server exposing read-only Malloy semantic queries,
 * schema discovery, weakness diagnostics, and the raw Malloy model resource.
 * Note: Never write to stdout here; stdio transport reserves stdout for JSON-RPC frames.
 */
export function createTypingMcpServer(analytics: MalloyAnalyticsService): McpServer {
  const server = new McpServer({
    name: "typing-summary",
    version: "0.2.1",
  });

  server.registerTool(
    "list_views",
    {
      description:
        "List all named Malloy views available on Typing Summary analytics with their source, snippet, and description.",
      inputSchema: {},
    },
    async () => {
      const schema = await analytics.getModelSchema();
      const descriptionMap = new Map<string, string | undefined>();
      for (const source of schema.sources) {
        for (const view of source.views) {
          descriptionMap.set(view.snippet, view.description);
        }
      }

      const views = analytics.getAvailableQueries().map((entry) => {
        const match = /^run:\s*(\w+)\s*->\s*(\w+)$/.exec(entry.snippet);
        return {
          name: entry.name,
          source: match?.[1] ?? "unknown",
          snippet: entry.snippet,
          ...(descriptionMap.get(entry.snippet)
            ? { description: descriptionMap.get(entry.snippet) }
            : {}),
        };
      });

      return {
        content: [
          {
            type: "text",
            text: jsonText({
              engine: schema.engine,
              count: views.length,
              views,
            }),
          },
        ],
      };
    }
  );

  server.registerTool(
    "get_model_schema",
    {
      description:
        "Inspect the compiled Malloy semantic model schema (sources, joins, dimensions, measures, views, output fields, and descriptions).",
      inputSchema: {
        source: z
          .string()
          .optional()
          .describe("Optional source name (e.g. sessions, keystrokes, key_layout, kana_attempts)."),
      },
    },
    async ({ source }) => {
      const schema = await analytics.getModelSchema();
      if (!source) {
        return {
          content: [{ type: "text", text: jsonText(schema) }],
        };
      }

      const matched = schema.sources.find((s) => s.name === source);
      if (!matched) {
        const available = schema.sources.map((s) => s.name);
        return {
          isError: true,
          content: [
            {
              type: "text",
              text: jsonText({
                error: `Unknown source: ${source}`,
                availableSources: available,
                suggestions: computeFieldSuggestions(source, available),
              }),
            },
          ],
        };
      }

      return {
        content: [
          {
            type: "text",
            text: jsonText({
              engine: schema.engine,
              modelPath: schema.modelPath,
              sources: [matched],
            }),
          },
        ],
      };
    }
  );

  server.registerTool(
    "run_view",
    {
      description: "Execute a predefined named Malloy view safely against the read-only typing DB.",
      inputSchema: {
        viewName: z.string().min(1).describe("Named view from list_views."),
        limit: z
          .number()
          .int()
          .min(1)
          .max(MAX_ROW_LIMIT)
          .optional()
          .describe(`Maximum number of rows to return (default ${DEFAULT_ROW_LIMIT}, max ${MAX_ROW_LIMIT}).`),
      },
    },
    async ({ viewName, limit }) => {
      const available = analytics.getAvailableQueries().map((q) => q.name);
      if (!available.includes(viewName)) {
        return {
          isError: true,
          content: [
            {
              type: "text",
              text: jsonText({
                error: `Unknown view: ${viewName}`,
                suggestions: computeFieldSuggestions(viewName, available),
                availableViews: available,
              }),
            },
          ],
        };
      }

      const rowLimit = Math.max(1, Math.min(limit ?? DEFAULT_ROW_LIMIT, MAX_ROW_LIMIT));
      const result = await analytics.runNamedQuery(viewName);
      const truncated = result.rows.length > rowLimit;
      const rows = truncated ? result.rows.slice(0, rowLimit) : result.rows;

      return {
        content: [
          {
            type: "text",
            text: jsonText({
              engine: result.engine,
              viewName,
              malloySnippet: result.malloySnippet,
              rowCount: rows.length,
              truncated,
              rows,
              ...(result.note ? { note: result.note } : {}),
            }),
          },
        ],
      };
    }
  );

  server.registerTool(
    "run_malloy_query",
    {
      description:
        "Validate or execute a restricted read-only ad-hoc Malloy query (enforces compile validation, blocked raw SQL directives, row limit cap, and timeout).",
      inputSchema: {
        query: z.string().min(1).describe("Single Malloy run: query against defined sources."),
        limit: z
          .number()
          .int()
          .min(1)
          .max(MAX_ROW_LIMIT)
          .optional()
          .describe(`Maximum number of rows to return (default ${DEFAULT_ROW_LIMIT}, max ${MAX_ROW_LIMIT}).`),
        validateOnly: z
          .boolean()
          .optional()
          .describe("When true, only compile-checks the query without executing it."),
      },
    },
    async ({ query, limit, validateOnly }) => {
      if (validateOnly) {
        const validation = await analytics.validateAdhocQuery(query);
        return {
          ...(validation.valid ? {} : { isError: true }),
          content: [{ type: "text", text: jsonText(validation) }],
        };
      }

      const result = await analytics.runGuardedAdhocQuery(query, { limit });
      return {
        ...(result.ok ? {} : { isError: true }),
        content: [{ type: "text", text: jsonText(result) }],
      };
    }
  );

  server.registerTool(
    "get_weakness_profile",
    {
      description:
        "Compute the current biomechanical weakness profile (slow/error-prone keys, bigrams, yoon kana, and error classes).",
      inputSchema: {},
    },
    async () => {
      const profile = await analytics.getWeaknessProfile();
      return {
        content: [{ type: "text", text: jsonText(profile) }],
      };
    }
  );

  server.registerResource(
    "typing-malloy-model",
    MODEL_RESOURCE_URI,
    {
      description: "Complete Malloy semantic model definition for Typing Summary.",
      mimeType: "text/plain",
    },
    async () => ({
      contents: [
        {
          uri: MODEL_RESOURCE_URI,
          mimeType: "text/plain",
          text: analytics.getMalloyModelText(),
        },
      ],
    })
  );

  return server;
}

async function main(): Promise<void> {
  const devRootDir = resolve(import.meta.dir, "..", "..");
  const paths = resolveRuntimePaths(devRootDir);
  const configDir = join(paths.resourcesDir, "config");
  const dbPath = Bun.env.TYPING_SUMMARY_DB_PATH?.trim() || paths.dbPath;

  const appConfig = Bun.YAML.parse(
    readFileSync(join(configDir, "app.yaml"), "utf-8")
  ) as AppConfig;
  const romajiTable = Bun.YAML.parse(
    readFileSync(join(configDir, "romaji.yaml"), "utf-8")
  ) as RomajiTable;

  // Initialize DB schema/migrations before DuckDB opens it READ_ONLY.
  const database = new TypingDatabase(dbPath);
  const analytics = new MalloyAnalyticsService(
    database,
    {
      malloyPath: paths.malloyPath,
      duckdbExtensionDir: paths.duckdbExtensionsDir,
    },
    romajiTable,
    appConfig
  );

  const mcpServer = createTypingMcpServer(analytics);
  const transport = new StdioServerTransport();

  let closing = false;
  const cleanup = async () => {
    if (closing) return;
    closing = true;
    try {
      await mcpServer.close();
    } catch {
      // Ignore MCP close errors during shutdown.
    }
    await analytics.close();
    database.close();
  };

  process.on("SIGINT", () => {
    void cleanup().finally(() => process.exit(0));
  });
  process.on("SIGTERM", () => {
    void cleanup().finally(() => process.exit(0));
  });
  transport.onclose = () => {
    void cleanup();
  };

  await mcpServer.connect(transport);
}

if (import.meta.main) {
  main().catch((err) => {
    console.error("[typing-summary-mcp] Fatal error:", err);
    process.exit(1);
  });
}
