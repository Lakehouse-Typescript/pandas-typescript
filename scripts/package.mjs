import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import assert from "node:assert/strict";
const cwd = mkdtempSync(join(tmpdir(), "pandas-typescript-"));
const run = (bin, args) =>
  execFileSync(bin, args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
  });
try {
  const packed = execFileSync(
    "npm",
    ["pack", "--silent", "--pack-destination", cwd],
    { encoding: "utf8" },
  )
    .trim()
    .split("\n")
    .at(-1);
  writeFileSync(
    join(cwd, "package.json"),
    JSON.stringify({ private: true, type: "module" }),
  );
  run("npm", [
    "install",
    "--offline",
    "--no-audit",
    "--no-fund",
    "--ignore-scripts",
    join(cwd, packed),
  ]);
  const base = join(cwd, "node_modules/pandas-typescript");
  const pkg = JSON.parse(readFileSync(join(base, "package.json"), "utf8"));
  assert.equal(Object.keys(pkg.dependencies ?? {}).length, 0);
  const output = run(process.execPath, [join(base, "examples/sales.mjs")]);
  assert.equal(
    output.trim(),
    "region,orders,units,revenue\nEast,2,6,42\nWest,2,4,23",
  );
  const ts = readFileSync("test/types.ts", "utf8").replace(
    "../src/index.js",
    "pandas-typescript",
  );
  writeFileSync(join(cwd, "check.ts"), ts);
  run(resolve("node_modules/.bin/tsc"), [
    "--strict",
    "--target",
    "ES2022",
    "--module",
    "NodeNext",
    "--noEmit",
    "check.ts",
  ]);
  console.log(
    `Installed ${packed} offline, checked public declarations and verified the sales report.`,
  );
} finally {
  rmSync(cwd, { recursive: true, force: true });
}
