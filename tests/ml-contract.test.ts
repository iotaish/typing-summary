import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { validateMlFeatureContract } from "../src/shared/ml-contract.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const rawContract = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "ml-features.yaml"), "utf-8")
) as Record<string, unknown>;

describe("ML Feature Contract (config/ml-features.yaml)", () => {
  test("validates schema, shapes, window bounds, and feature uniqueness", () => {
    const contract = validateMlFeatureContract(rawContract);

    expect(contract.schema_version).toBe("1.0.0");
    expect(contract.scope.input_modes).toEqual(["romaji"]);
    expect(contract.scope.window_size).toBe(24);
    expect(contract.tensors.seq_features.shape).toEqual(["batch", 23, 24]);
    expect(contract.tensors.seq_features.channels).toHaveLength(23);
    expect(contract.tensors.next_key_features.shape).toEqual(["batch", 21]);
    expect(contract.tensors.next_key_features.features).toHaveLength(21);
  });

  test("rejects mismatched tensor shape or duplicate feature names", () => {
    const badShape = structuredClone(rawContract) as {
      tensors: { seq_features: { shape: [string, number, number] } };
    };
    badShape.tensors.seq_features.shape = ["batch", 99, 24];
    expect(() => validateMlFeatureContract(badShape)).toThrow(/shape/);

    const dupFeature = structuredClone(rawContract) as {
      tensors: { next_key_features: { features: string[] } };
    };
    dupFeature.tensors.next_key_features.features[1] =
      dupFeature.tensors.next_key_features.features[0]!;
    expect(() => validateMlFeatureContract(dupFeature)).toThrow(/duplicate/);

    const badWindow = structuredClone(rawContract) as {
      scope: { window_size: number };
    };
    badWindow.scope.window_size = 8;
    expect(() => validateMlFeatureContract(badWindow)).toThrow(/window_size/);
  });
});
