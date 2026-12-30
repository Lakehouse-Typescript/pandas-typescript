import assert from "node:assert/strict";
import { aggregateBatches, fromBatches } from "pandas-typescript";
import {
  field,
  openIPCFile,
  openIPCFileAsync,
  readIPCStream,
  schema,
  tableFromArrays,
  tableFromIPC,
  tableToIPC,
} from "../../arrow-typescript/dist/index.js";
import {
  streamParquetBatches,
  writeParquet,
} from "../../parquet-typescript/dist/index.js";

const id = [
  9007199254740993n,
  null,
  -9223372036854775808n,
  0n,
  9223372036854775807n,
];
const city = ["Paris", "東京", null, "Oslo", ""];
const rows = id.map((id, i) => ({ id, city: city[i] }));
const arrow = tableFromArrays(
  { id, city },
  schema([field("id", "int64"), field("city", "utf8")]),
);
const file = writeParquet(
  [
    { name: "id", type: "long" },
    { name: "city", type: "string" },
  ],
  rows,
);
const split = arrow.slice(0, 2).concat(arrow.slice(2));
const compression = { compression: "lz4", dictionaryColumns: ["city"] };
const ipc = tableToIPC(split, "file", compression);
const stream = tableToIPC(split, "stream", compression);
const chunks = [stream.subarray(0, 7), stream.subarray(7)];
for (const batches of [
  split,
  arrow.batches[0],
  openIPCFile(ipc),
  await openIPCFileAsync(ipc),
  readIPCStream(chunks),
  tableFromIPC(tableToIPC(arrow, "stream")).batches,
  streamParquetBatches(file, { batchRows: 3 }),
]) {
  const actual = [];
  for await (const frame of fromBatches(batches, { batchRows: 2 })) {
    assert.ok(frame.shape[0] <= 2);
    assert.equal(frame.index[0], actual.length);
    actual.push(...frame.values);
  }
  assert.deepEqual(
    actual,
    rows.map(({ id, city }) => [id, city]),
  );
}
console.log(
  "Arrow IPC and Parquet batches preserved all five rows, including nulls and 64-bit IDs.",
);

for (const source of [
  openIPCFile(ipc),
  await openIPCFileAsync(ipc),
  readIPCStream(chunks),
]) {
  const summary = await aggregateBatches(
    source,
    "odd",
    { id: "sum", cities: { column: "city", agg: "count" } },
    {
      derive: { odd: { column: "id", map: (x) => Boolean(x % 2n) } },
      dropna: false,
      sort: false,
      batchRows: 1,
    },
  );
  assert.deepEqual(summary.index, [true, null, false]);
  assert.deepEqual(summary.values, [
    [id[0] + id[4], 2],
    [0, 1],
    [id[2], 1],
  ]);
}

// Revisit each key through a different physical format and batch boundary.
async function* mixed() {
  yield* tableFromIPC(tableToIPC(arrow, "stream")).batches;
  yield* streamParquetBatches(file, { batchRows: 2 });
}
const spec = {
  total: { column: "id", agg: "sum" },
  records: { column: "id", agg: "size" },
};
const options = { batchRows: 2, dropna: false, sort: false };
const expected = rows.map(({ id }) => [id === null ? 0 : id * 2n, 2]);
const groups = await aggregateBatches(mixed(), "city", spec, options);
assert.deepEqual(groups.index, city);
assert.deepEqual(groups.values, expected);
const [major, minor] = process.versions.node.split(".").map(Number);
if (
  major >= 24 ||
  (major === 23 && minor >= 5) ||
  (major === 22 && minor >= 13)
) {
  const { sqliteSpill } = await import("pandas-typescript/node");
  const spilled = await aggregateBatches(mixed(), "city", spec, {
    ...options,
    maxGroups: 1,
    spill: sqliteSpill(),
  });
  assert.deepEqual(spilled.index, city);
  assert.deepEqual(spilled.values, expected);
}
console.log(
  "Aggregated repeated keys from Arrow IPC and Parquet in a single pass.",
);
