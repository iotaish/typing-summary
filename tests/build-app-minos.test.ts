import { describe, expect, test } from "bun:test";
import { parseMinOSFromOtool } from "../scripts/build-app.ts";

function lcBuildVersion(minos: string, sdk = "26.5"): string {
  return `Mach header
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos ${minos}
      sdk ${sdk}
`;
}

describe("parseMinOSFromOtool", () => {
  test("単一のLC_BUILD_VERSIONからminosを抽出する", () => {
    expect(parseMinOSFromOtool(lcBuildVersion("13.0"))).toBe("13.0");
    expect(parseMinOSFromOtool(lcBuildVersion("27.0", "27.2"))).toBe("27.0");
    expect(parseMinOSFromOtool(lcBuildVersion("11.0"))).toBe("11.0");
  });

  test("universal binaryの複数アーキテクチャでは最大のminosを返す", () => {
    const output = lcBuildVersion("11.0") + lcBuildVersion("13.0");
    expect(parseMinOSFromOtool(output)).toBe("13.0");
  });

  test("バージョンの大小は数値として比較する（文字列比較ではない）", () => {
    const output = lcBuildVersion("9.0") + lcBuildVersion("13.0") + lcBuildVersion("11.0");
    expect(parseMinOSFromOtool(output)).toBe("13.0");
  });

  test("3成分バージョンも扱える", () => {
    const output = lcBuildVersion("13.0") + lcBuildVersion("13.0.1");
    expect(parseMinOSFromOtool(output)).toBe("13.0.1");
  });

  test("minosがなければnullを返す", () => {
    expect(parseMinOSFromOtool("no build version here")).toBeNull();
    expect(parseMinOSFromOtool("")).toBeNull();
  });
});
