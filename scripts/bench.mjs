import assert from "node:assert/strict";
import { DataFrame } from "pandas-typescript";
const n = Number(process.env.ROWS ?? 100000);
if (!Number.isSafeInteger(n) || n < 100)
  throw new RangeError("ROWS must be an integer >= 100");
const keys = Array.from({ length: n }, (_, i) => "k" + (i % 100));
const values = Array.from({ length: n }, (_, i) => i % 1000);
const total = values.reduce((s, v) => s + v, 0);
function timed(label, fn) {
  const start = performance.now();
  const result = fn();
  console.log(
    label.padEnd(24),
    (performance.now() - start).toFixed(1).padStart(9),
    "ms",
  );
  return result;
}
console.log(process.version, n, "rows");
const df = timed(
  "construct",
  () => new DataFrame({ key: keys, value: values }),
);
const ids = new DataFrame({ id: df.index });
const flags = timed("flag unique IDs", () => ids.duplicated("id"));
assert.equal(flags.values.some(Boolean), false);
const latest = timed("last row per value", () =>
  df.dropDuplicates("value", "last"),
);
assert.deepEqual(latest.index, df.index.slice(-1000));
const grouped = timed("group by 100 keys", () => df.groupBy("key").sum());
assert.equal(grouped.get("value").sum(), total);
const merged = timed("many-to-one join", () =>
  df.merge(grouped.resetIndex(), { on: "key", validate: "m:1" }),
);
assert.equal(merged.length, n);
assert.equal(merged.get("value_x").sum(), total);
const means = timed("rolling mean (100)", () =>
  df.get("value").rolling(100).mean(),
);
assert.equal(
  means.iat(-1),
  values.slice(-100).reduce((s, v) => s + v, 0) / 100,
);
const series = df.get("value");
const byLabel = new DataFrame(
  { value: values },
  { index: values.map((_, i) => "row" + i) },
);
const lookups = Array.from({ length: 100 }, (_, i) => (i * 1327) % n);
const expected = lookups.reduce((sum, i) => sum + values[i], 0);
const observed = timed("100 label lookups", () =>
  lookups.reduce((sum, i) => sum + byLabel.at("row" + i, "value"), 0),
);
assert.equal(observed, expected);
const top = timed("10 largest rows", () => df.nlargest(10, "value"));
assert.equal(top.length, 10);
assert.equal(top.index[0], Math.min(n, 1000) - 1);
const bottom = timed("10 smallest values", () => series.nsmallest(10));
assert.equal(bottom.length, 10);
assert.equal(bottom.index[0], 0);
const medians = timed("expanding median", () => series.expanding().median());
assert.equal(medians.iat(-1), series.median());
const width = Math.floor(n / 2);
const p95 = timed(`rolling p95 (${width})`, () =>
  series.rolling(width, { minPeriods: 1 }).quantile(0.95),
);
assert.equal(p95.iat(-1), series.tail(width).quantile(0.95));
const csv = timed("write CSV", () => df.toCSV());
assert.equal(csv.split("\n").length, n + 2);
