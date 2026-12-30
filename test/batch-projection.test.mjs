import assert from "node:assert/strict";
import test from "node:test";
import {
  aggregateBatches,
  fromBatches,
  groupByBatches,
} from "pandas-typescript";

function arrow(columns, read = () => {}) {
  const names = Object.keys(columns);
  return {
    numRows: columns[names[0]].length,
    schema: { fields: names.map((name) => ({ name })) },
    getChildAt(i) {
      const name = names[i],
        column = columns[name];
      assert.notEqual(name, "unselected");
      return {
        length: column.length,
        get(j) {
          read(name, j);
          return column[j];
        },
      };
    },
    [Symbol.iterator]() {
      assert.fail("touched the row iterator");
    },
  };
}

test("single Arrow, Parquet and indexed sources preserve exact values and empty schemas", async () => {
  const ids = [-9223372036854775808n, null, 9223372036854775807n];
  const columns = { id: ids, city: ["A", null, "東京"] };
  const b = arrow(columns);
  for (const input of [
    b,
    { rowCount: 3, columns },
    { schema: b.schema, numRecordBatches: 1, readBatch: () => b },
    {
      schema: b.schema,
      numRecordBatches: 1,
      async readBatch() {
        return b;
      },
    },
  ]) {
    const pages = [];
    for await (const page of fromBatches(input, {
      columns: ["city", "id"],
      batchRows: 2,
    })) {
      pages.push(page);
    }
    assert.deepEqual(
      pages.map((p) => p.index),
      [[0, 1], [2]],
    );
    assert.deepEqual(
      pages.flatMap((p) => p.values),
      ids.map((id, i) => [columns.city[i], id]),
    );
    const result = await aggregateBatches(
      input,
      "city",
      { id: "sum" },
      { dropna: false, sort: false },
    );
    assert.deepEqual(result.index, columns.city);
    assert.deepEqual(result.values, [[ids[0]], [0], [ids[2]]]);
  }
  const empty = {
    schema: { fields: [{ name: "5" }, { name: "2" }, { name: "__proto__" }] },
    numRecordBatches: 0,
    readBatch: assert.fail,
  };
  const page = await fromBatches(empty).next();
  assert.deepEqual(page.value.columns, ["5", "2", "__proto__"]);
  assert.equal(page.value.length, 0);
  await assert.rejects(
    aggregateBatches(empty, "missing", { 5: "sum" }),
    /Missing batch column/,
  );
});

test("one vector read per cell feeds original and derived keys and multiple reductions", async () => {
  const reads = [];
  const data = arrow(
    {
      x: [1n, 2n, 3n, 2n, null],
      unselected: [0, 0, 0, 0, 0],
      group: ["é", "e\u0301", "é", "e\u0301", "a\0b"],
    },
    (name, i) => reads.push([name, i]),
  );
  let calls = 0;
  const summary = await aggregateBatches(
    data,
    ["group", "odd"],
    {
      x: "sum",
      wide: ["sum", "count"],
      items: { column: "odd", agg: "size" },
    },
    {
      derive: {
        odd: { column: "x", map: (x) => Boolean(x % 2n) },
        wide: {
          column: "x",
          map: (x) => {
            calls++;
            return 9007199254740993n * x;
          },
        },
        unused: { column: "unselected", map: assert.fail },
      },
      asIndex: false,
      sort: false,
      dropna: false,
    },
  );
  assert.equal(calls, 4);
  assert.deepEqual(
    reads,
    Array.from({ length: 5 }, (_, i) => [
      ["group", i],
      ["x", i],
    ]).flat(),
  );
  assert.deepEqual(summary.values, [
    ["é", true, 4n, 36028797018963972n, 2, 2],
    ["e\u0301", false, 4n, 36028797018963972n, 2, 2],
    ["a\0b", null, 0, 0, 0, 1],
  ]);
});

test("derived fields refer to physical names, even when shadowed, and preserve null grouping across mixed batches", async () => {
  const spec = {
    shifted: "sum",
    x: "sum",
    count: { column: "x", agg: "count" },
  };
  const derive = {
    ["__proto__"]: { column: "time", map: (t) => Number(t / 10n) },
    shifted: { column: "x", map: (x) => x + 5 },
    x: { column: "x", map: BigInt },
  };
  const source = [
    arrow({ x: [1, 2], time: [11n, 22n] }),
    {
      rowCount: 4,
      columns: { time: [null, 12n, 24n, NaN], x: [10, null, 3, 4] },
    },
    arrow({ time: [15n], x: [7] }),
  ];
  const pages = [];
  for await (const page of groupByBatches(source, "__proto__", spec, {
    derive,
    batchRows: 1,
    sort: false,
    dropna: false,
  })) {
    pages.push(page);
  }
  assert.deepEqual(
    pages.map((p) => p.index),
    [[1], [2], [null]],
  );
  assert.deepEqual(
    pages.flatMap((p) => p.values),
    [
      [18, 8n, 2],
      [15, 5n, 2],
      [24, 14n, 2],
    ],
  );
  const result = await aggregateBatches(source, "__proto__", spec, { derive });
  assert.deepEqual(result.index, [1, 2]);
  assert.deepEqual(result.values, [
    [18, 8n, 2],
    [15, 5n, 2],
  ]);
});

test("derived expression errors close input and aborted indexed reads stop before the next batch", async () => {
  let closed = 0;
  const b = arrow({ key: ["x"], v: [1] });
  async function* input() {
    try {
      yield b;
      assert.fail("read ahead");
    } finally {
      closed++;
    }
  }
  const reason = new Error("invalid cell");
  await assert.rejects(
    aggregateBatches(
      input(),
      "key",
      { v: "sum" },
      {
        derive: {
          v: {
            column: "v",
            map() {
              throw reason;
            },
          },
        },
      },
    ),
    (e) => e === reason,
  );
  assert.equal(closed, 1);
  await assert.rejects(
    aggregateBatches(
      b,
      "key",
      { v: "sum" },
      { derive: { v: { column: "v", map: 1 } } },
    ),
    /map function/,
  );
  await assert.rejects(
    aggregateBatches(
      b,
      "key",
      { v: "sum" },
      { derive: { v: { column: "z", map: Number } } },
    ),
    /Missing batch column z/,
  );
  const controller = new AbortController();
  let fetched = 0;
  const file = {
    schema: b.schema,
    numRecordBatches: 3,
    async readBatch(i) {
      assert.equal(i, 0);
      fetched++;
      controller.abort(reason);
      return b;
    },
  };
  await assert.rejects(
    aggregateBatches(file, "key", { v: "sum" }, { signal: controller.signal }),
    (e) => e === reason,
  );
  assert.equal(fetched, 1);
  const frames = fromBatches({
    ...file,
    readBatch(i) {
      assert.equal(i, 0);
      return b;
    },
  });
  assert.equal((await frames.next()).value.length, 1);
  await frames.return();
});
