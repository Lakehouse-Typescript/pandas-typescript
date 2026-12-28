import assert from "node:assert/strict";
import test from "node:test";
import { fromBatches } from "pandas-typescript";

async function collect(source) {
  const frames = [];
  for await (const frame of source) frames.push(frame);
  return frames;
}

test("column batches respect backpressure, projection, ownership and early return", async () => {
  const ids = new BigInt64Array([9007199254740993n, -2n, 0n, 3n, 4n]);
  let reads = 0,
    closed = false;
  async function* stream() {
    try {
      yield {
        numRows: ids.length,
        schema: { fields: [{ name: "id" }, { name: "unused" }] },
        getChildAt(i) {
          assert.equal(i, 0);
          return {
            length: ids.length,
            get(j) {
              reads++;
              return ids[j];
            },
          };
        },
      };
      assert.fail("read ahead");
    } finally {
      closed = true;
    }
  }
  const frames = fromBatches(stream(), { batchRows: 2, columns: ["id"] });
  const first = (await frames.next()).value;
  assert.equal(reads, 2);
  ids[0] = 0n;
  assert.deepEqual(first.values, [[9007199254740993n], [-2n]]);
  assert.deepEqual((await frames.next()).value.index, [2, 3]);
  await frames.return();
  assert.equal(closed, true);
  assert.equal(reads, 4);
});

test("Parquet vectors preserve order, row counts and named columns", async () => {
  const frames = await collect(
    fromBatches(
      [
        {
          rowCount: 3,
          columns: {
            id: new Int32Array([1, 2, 3]),
            ["__proto__"]: [null, "é", "x"],
          },
        },
        { rowCount: 1, columns: { ["__proto__"]: ["y"], id: [4] } },
        { rowCount: 0, columns: { id: [], ["__proto__"]: [] } },
      ],
      { batchRows: 2 },
    ),
  );
  assert.deepEqual(
    frames.map((f) => f.index),
    [[0, 1], [2], [3], []],
  );
  assert.deepEqual(
    frames.flatMap((f) => f.values),
    [
      [1, null],
      [2, "é"],
      [3, "x"],
      [4, "y"],
    ],
  );
  assert.deepEqual(frames[3].columns, ["id", "__proto__"]);
  assert.deepEqual(
    (await collect(fromBatches([{ rowCount: 3, columns: {} }])))[0].shape,
    [3, 0],
  );
});

test("invalid sizes, missing or mismatched columns and cancellation stop the stream", async () => {
  const batch = { rowCount: 1, columns: { x: [1] } };
  await assert.rejects(collect(fromBatches([], { batchRows: 0 })), RangeError);
  await assert.rejects(
    collect(fromBatches([batch], { columns: ["y"] })),
    /Missing/,
  );
  await assert.rejects(
    collect(fromBatches([batch], { columns: ["x", "x"] })),
    /unique/,
  );
  await assert.rejects(
    collect(fromBatches([{ ...batch, rowCount: 2 }])),
    /Length/,
  );
  await assert.rejects(
    collect(fromBatches([batch, { ...batch, columns: { y: [1] } }])),
    /Missing/,
  );
  const abort = new AbortController();
  const frames = fromBatches([batch, batch], { signal: abort.signal });
  await frames.next();
  abort.abort(new Error("stop here"));
  await assert.rejects(frames.next(), /stop here/);
});
