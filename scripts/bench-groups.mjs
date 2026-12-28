import { groupByBatches } from "pandas-typescript";
import { sqliteSpill } from "pandas-typescript/node";
import assert from "node:assert/strict";
const cardinality = Number(process.env.KEYS ?? 250000);
if (
  !Number.isSafeInteger(cardinality) ||
  cardinality < 1 ||
  cardinality > 2147483647
)
  throw new RangeError("KEYS must be a positive int32");
function* stream() {
  for (let pass = 1; pass <= 4; pass++)
    for (let i = 0; i < cardinality; i += 512) {
      const rowCount = Math.min(512, cardinality - i);
      yield {
        rowCount,
        columns: {
          key: Int32Array.from({ length: rowCount }, (_, j) => i + j),
          x: new Float64Array(rowCount).fill(pass),
        },
      };
    }
}
let n = 0,
  checksum = 0;
const start = performance.now();
for await (const page of groupByBatches(
  stream(),
  "key",
  { x: ["sum", "mean", "size"] },
  { maxGroups: 128, batchRows: 512, spill: sqliteSpill() },
)) {
  assert.ok(page.length <= 512);
  const values = page.values;
  for (let i = 0; i < page.length; i++) {
    assert.equal(page.index[i], n++);
    assert.deepEqual(values[i], [10, 2.5, 4]);
    checksum += values[i][0];
  }
}
assert.equal(n, cardinality);
assert.equal(checksum, cardinality * 10);
console.log({
  rows: cardinality * 4,
  groups: n,
  checksum,
  seconds: (performance.now() - start) / 1000,
  peakKib: process.resourceUsage().maxRSS,
});
