import assert from "node:assert/strict";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { aggregateBatches, groupByBatches, DataFrame } from "pandas-typescript";

const [major, minor] = process.versions.node.split(".").map(Number);
const sqlite =
  major >= 24 || (major === 23 && minor >= 5) || (major === 22 && minor >= 13);
const sqliteSpill =
  sqlite && (await import("pandas-typescript/node")).sqliteSpill;
const batch = (k, x) => ({ rowCount: k.length, columns: { k, x } });
const compare = (actual, expected) => {
  for (const p of ["index", "indexNames", "columns", "values"])
    assert.deepEqual(actual[p], expected[p], p);
};

test("streaming reductions match eager grouping across readers, sizes and group eviction", async () => {
  const k = ["B", "A", "B", null, "C", "B", "A", null, "D"];
  const x = [2, NaN, 4, 5, null, 6, -1, null, 0];
  const y = [0, 1, 0, 0, 1, 0, 1, 0, 1];
  const spec = {
    x: [
      "first",
      "last",
      "min",
      "max",
      "count",
      "size",
      "sum",
      "mean",
      "std",
      "var",
      "any",
      "all",
    ],
    n: { column: "k", agg: "count" },
  };
  const df = new DataFrame({ k, x, y });
  async function* source() {
    yield {
      rowCount: 3,
      columns: { k: k.slice(0, 3), x: x.slice(0, 3), y: y.slice(0, 3) },
    };
    yield {
      numRows: 6,
      schema: { fields: ["x", "y", "k", "unused"].map((name) => ({ name })) },
      getChildAt(i) {
        assert.ok(i < 3);
        return {
          length: 6,
          get(j) {
            return [x, y, k][i][j + 3];
          },
        };
      },
    };
  }
  for (const by of ["k", ["k", "y"]])
    for (const options of [
      {},
      { sort: false, asIndex: false, dropna: false },
      { dropna: false },
    ])
      for (const batchRows of [1, 4, 100]) {
        const expected = df.groupBy(by, options).agg(spec);
        compare(
          await aggregateBatches(source(), by, spec, { ...options, batchRows }),
          expected,
        );
        if (sqlite)
          compare(
            await aggregateBatches(source(), by, spec, {
              ...options,
              batchRows,
              maxGroups: 1,
              spill: sqliteSpill(),
            }),
            expected,
          );
      }
});

test("mixed numeric extrema agree across batches while grouped keys stay typed", async () => {
  const k = [1n, 1, 1n, 1];
  const x = [9007199254740993n, 3n, 2 ** 53, -0.5];
  const spec = { x: ["min", "max"] };
  const expected = new DataFrame({ k, x }).groupBy("k").agg(spec);
  assert.deepEqual(expected.index, [1n, 1]);
  assert.deepEqual(expected.values, [
    [2 ** 53, 9007199254740993n],
    [-0.5, 3n],
  ]);
  for (const opts of [
    {},
    ...(sqlite ? [{ maxGroups: 1, spill: sqliteSpill() }] : []),
  ])
    compare(
      await aggregateBatches([batch(k, x)], "k", spec, {
        batchRows: 1,
        ...opts,
      }),
      expected,
    );
});

test("numeric accuracy, int64 sums and all-missing output are stable across batches", async () => {
  const m = Number.MAX_VALUE;
  for (const x of [
    [1e16, 1, -1e16],
    [m, m, m, m],
    [m, m, -m, -m],
    [1e308, -1e308],
    [1e-200, 2e-200],
    [null, NaN, undefined],
    [Infinity, -Infinity],
    [false, true, true],
  ]) {
    const spec = { x: ["sum", "mean", "var", "std"] };
    const eager = new DataFrame({ k: x.map(() => 1), x })
      .groupBy("k")
      .agg(spec);
    const output = await aggregateBatches(
      x.map((v) => batch([1], [v])),
      "k",
      spec,
    );
    compare(output, eager);
  }
  const id = 9007199254740993n;
  const result = await aggregateBatches(
    [batch([id, id, 3n], [id, 4n, 1n])],
    "k",
    { x: "sum" },
    { batchRows: 1 },
  );
  assert.deepEqual(result.index, [3n, id]);
  assert.deepEqual(result.values, [[1n], [id + 4n]]);
  const mixed = await aggregateBatches([batch([1, 1], [2n, 3])], "k", {
    x: ["sum", "prod"],
  });
  assert.deepEqual(mixed.values, [[5n, 6n]]);
});

test("late bigint promotion keeps integer prefixes across eviction and cancellation", async () => {
  const max = Number.MAX_SAFE_INTEGER;
  const rows = [
    [1, max],
    [1n, 2n],
    [1, 2],
    [1n, -3],
    [1, 4],
    [1n, null],
    [1, -max],
    [1n, 5],
    [1, -4n],
    [2, null],
    [3, 1.5],
    [3, 2],
  ];
  const frames = rows.map(([k, x]) => batch([k], [x]));
  const expected = new DataFrame(rows.map(([k, x]) => ({ k, x })))
    .groupBy("k", { sort: false })
    .agg({ x: ["sum", "prod"] });
  assert.deepEqual(expected.index, [1, 1n, 2, 3]);
  assert.deepEqual(expected.values, [
    [2n, 32n * BigInt(max) ** 2n],
    [4n, -30n],
    [0, 1],
    [3.5, 3],
  ]);
  for (const opts of [
    {},
    ...(sqlite ? [{ maxGroups: 1, spill: sqliteSpill() }] : []),
  ]) {
    const options = { ...opts, batchRows: 1, sort: false };
    compare(
      await aggregateBatches(frames, "k", { x: ["sum", "prod"] }, options),
      expected,
    );
    for (const invalid of [0.25, max + 1, Infinity, true]) {
      for (const op of ["sum", "prod"]) {
        for (const [a, b] of [
          [1n, invalid],
          [invalid, 1n],
        ]) {
          await assert.rejects(
            aggregateBatches(
              [batch([1, 2, 1], [a, 4, b])],
              "k",
              { x: op },
              options,
            ),
            /safe integer/,
          );
        }
      }
    }
  }
});

test("paged output has continuous row indices and keeps the schema on empty input", async () => {
  const pages = [];
  for await (const p of groupByBatches(
    [batch([4, 2, 3, 1, 2, 5], [2, 2, 2, 2, 2, 2])],
    "k",
    { x: "sum" },
    { batchRows: 2, asIndex: false },
  ))
    pages.push(p);
  assert.deepEqual(
    pages.map((p) => p.index),
    [[0, 1], [2, 3], [4]],
  );
  assert.deepEqual(
    pages.flatMap((p) => p.values),
    [
      [1, 2],
      [2, 4],
      [3, 2],
      [4, 2],
      [5, 2],
    ],
  );
  for (const source of [[], [batch([], [])], [batch([null], [1])]]) {
    const empty = await aggregateBatches(source, "k", { x: ["count", "mean"] });
    assert.deepEqual(empty.shape, [0, 2]);
    assert.deepEqual(empty.indexNames, ["k"]);
    assert.deepEqual(empty.columns, ["x_count", "x_mean"]);
  }
});

test("invalid plans, mismatched columns and hard group caps fail promptly and close input", async () => {
  let closed = false;
  function* stream() {
    try {
      yield batch([1, 2], [1, 2]);
      assert.fail("read ahead");
    } finally {
      closed = true;
    }
  }
  const spec = { x: "sum" };
  await assert.rejects(
    aggregateBatches(stream(), "k", spec, { maxGroups: 1 }),
    /Group limit/,
  );
  assert.equal(closed, true);
  await assert.rejects(
    aggregateBatches(
      [batch([1], [2]), { rowCount: 1, columns: { k: [1] } }],
      "k",
      spec,
    ),
    /Missing/,
  );
  await assert.rejects(
    aggregateBatches(stream(), "k", spec, { maxGroups: 0 }),
    RangeError,
  );
  await assert.rejects(
    aggregateBatches(stream(), "k", { x: "median" }),
    /streaming reduction/,
  );
  await assert.rejects(
    aggregateBatches(stream(), "k", { x: () => 0 }),
    /streaming reduction/,
  );
  await assert.rejects(aggregateBatches(stream(), "k", {}), /at least one/);
  await assert.rejects(
    aggregateBatches(stream(), [], spec),
    /grouping columns/,
  );
  await assert.rejects(
    aggregateBatches(stream(), "k", { k: "size" }, { asIndex: false }),
    /unique/,
  );
});

test(
  "SQLite sort order and identity match scalar and composite labels",
  { skip: !sqlite },
  async () => {
    const keys = [
      -10n,
      0n,
      2n,
      10n,
      -1n,
      4n,
      -555n,
      -20n,
      1n,
      false,
      true,
      -8.5,
      0,
      1,
      -Infinity,
      Infinity,
      new Date(123),
      new Date(-500),
      "\0",
      "a",
      "aa",
      "a\0",
      "\ud800",
      "\ud801",
      "\ufffd",
      "😀",
      "\uffff",
      null,
      NaN,
    ];
    const k = [...keys].reverse().concat(keys);
    const x = k.map((_, i) => i % 2);
    const spec = { n: { column: "x", agg: "size" } };
    for (const by of ["k", ["k", "x"]])
      for (const sort of [true, false]) {
        const options = { sort, dropna: false };
        const expected = new DataFrame({ k, x }).groupBy(by, options).agg(spec);
        compare(
          await aggregateBatches([batch(k, x)], by, spec, {
            ...options,
            maxGroups: 2,
            spill: sqliteSpill(),
            batchRows: 4,
          }),
          expected,
        );
      }
  },
);

test(
  "scratch files open lazily and close on completion, return, input errors and cancellation",
  { skip: !sqlite },
  async (t) => {
    const directory = mkdtempSync(join(tmpdir(), "pandas-test-"));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const options = {
      batchRows: 1,
      maxGroups: 1,
      spill: sqliteSpill(directory),
    };
    const input = batch([1, 2, 3], [3, 4, 5]);
    const spec = { x: "sum" };
    const single = groupByBatches([batch([1], [1])], "k", spec, options);
    await single.next();
    assert.deepEqual(readdirSync(directory), []);
    await single.return();
    for (const exit of ["abort", "return", "finish", "error"]) {
      const abort = new AbortController();
      async function* batches() {
        yield input;
        if (exit === "error") throw Error("reader failed");
      }
      const pages = groupByBatches(batches(), "k", spec, {
        ...options,
        signal: abort.signal,
      });
      if (exit === "error") await assert.rejects(pages.next(), /reader failed/);
      else {
        assert.equal((await pages.next()).value.length, 1);
        assert.equal(readdirSync(directory).length, 1);
        if (exit === "abort") {
          abort.abort(Error("stop now"));
          await assert.rejects(pages.next(), /stop now/);
        } else if (exit === "return") await pages.return();
        else for await (const page of pages) assert.equal(page.length, 1);
      }
      assert.deepEqual(readdirSync(directory), []);
    }
  },
);

test("compensated mean stays finite when only the correction overflows the sum", async () => {
  for (const sign of [1, -1]) {
    const x = [Number.MAX_VALUE, 2 ** 969, 2 ** 969].map((v) => v * sign);
    const expected = new DataFrame({ k: [1, 1, 1], x })
      .groupBy("k")
      .agg({ x: "mean" }).values[0][0];
    const input = x.map((v) => batch([1, 2], [v, 0]));
    for (const opts of [
      {},
      ...(sqlite ? [{ maxGroups: 1, spill: sqliteSpill() }] : []),
    ]) {
      const result = await aggregateBatches(input, "k", { x: "mean" }, opts);
      assert.equal(result.values[0][0], expected);
    }
  }
});

test("a tiny mean survives cancellation of an overflowing partial sum", async () => {
  const m = Number.MAX_VALUE;
  const input = [m, m, -m, -m, 1e-306].map((v) => batch([1, 2], [v, 0]));
  const result = await aggregateBatches(
    input,
    "k",
    { x: "mean" },
    { batchRows: 1 },
  );
  assert.equal(result.values[0][0], 1e-306 / 5);
});
