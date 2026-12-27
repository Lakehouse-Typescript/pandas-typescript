import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, fromQueryResult } from "pandas-typescript";

test("query columns determine the order even for empty results", () => {
  const columns = [{ name: "item", type: "STRING" }, { name: "id" }];
  const rows = [{ id: 9007199254740993n, item: null }];
  const frame = DataFrame.fromQueryResult({ columns, rows });
  const empty = fromQueryResult({ columns, rows: [] });
  rows[0].id = 1n;
  columns.reverse();
  assert.deepEqual(frame.columns, ["item", "id"]);
  assert.deepEqual(frame.values, [[null, 9007199254740993n]]);
  assert.deepEqual(empty.columns, frame.columns);
  assert.deepEqual(empty.shape, [0, 2]);
});

test("positional results support arbitrary labels and native values", () => {
  const date = new Date(1000);
  const bytes = new Uint8Array([1, 2]);
  const frame = fromQueryResult({
    columns: ["__proto__", "constructor", "10", "2"],
    rows: [[date, bytes, "10.00", false]],
  });
  assert.deepEqual(frame.values, [[date, bytes, "10.00", false]]);
  assert.deepEqual(frame.row(0), {
    ["__proto__"]: date,
    constructor: bytes,
    10: "10.00",
    2: false,
  });
  assert.deepEqual(
    fromQueryResult({ columns: [], rows: [[], []] }).shape,
    [2, 0],
  );
});

test("query inputs require unambiguous aliases and a value for each column", () => {
  for (const columns of [["a", { name: "a" }], [""], [{}], [null], null])
    assert.throws(() => fromQueryResult({ columns, rows: [] }), /column/i);
  for (const rows of [
    null,
    [null],
    [3],
    [["a"], { a: 2 }],
    [[1, 2]],
    [[]],
    [Array(1)],
    [{ b: 1 }],
    [{ a: 1, b: 2 }],
    [{ a: undefined }],
    [Object.create({ a: 1 })],
  ])
    assert.throws(() => fromQueryResult({ columns: ["a"], rows }), /query/i);
});
