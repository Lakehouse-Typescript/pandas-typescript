import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, fromQueryResult } from "pandas-typescript";

test("SQL int64 filters compare by value without rounding adjacent IDs", () => {
  const edge = 2 ** 53;
  const next = 9007199254740993n;
  const df = fromQueryResult({
    columns: ["id"],
    rows: [[next], [0n], [-2n], [null], [BigInt(edge)]],
  });
  const ids = df.get("id");
  assert.deepEqual(df.filter(ids.gt(0)).values, [[next], [BigInt(edge)]]);
  assert.deepEqual(df.filter(ids.lt(0)).values, [[-2n]]);
  assert.deepEqual(df.filter(ids.eq(edge)).values, [[BigInt(edge)]]);
  assert.deepEqual(df.filter(ids.between(-2.5, 0)).values, [[0n], [-2n]]);
  assert.deepEqual(df.filter(ids.between(0n, null)).values, []);
  assert.deepEqual(df.filter(ids.isin([edge, -2])).values, [
    [-2n],
    [BigInt(edge)],
  ]);
  const numbers = new DataFrame({ id: [edge, edge + 2, null] });
  assert.deepEqual(numbers.gt(next).raw("id"), [false, true, false]);
  assert.deepEqual(numbers.le(next).raw("id"), [true, false, false]);
  assert.deepEqual(numbers.ne(BigInt(edge)).raw("id"), [false, true, true]);
  assert.deepEqual(numbers.eq(BigInt(edge)).raw("id"), [true, false, false]);
  assert.deepEqual(numbers.ge(next).raw("id"), [false, true, false]);
  assert.deepEqual(numbers.lt(next).raw("id"), [true, false, false]);
});

test("mixed numeric values share ranks and retain distinct key identities", () => {
  const df = new DataFrame({ x: [100n, 5, -1.5, 5n, null, -1n] });
  const x = df.get("x");
  assert.deepEqual(x.sortValues().values, [-1.5, -1n, 5, 5n, 100n, null]);
  assert.deepEqual(
    df.sortValues("x", { ascending: false, naPosition: "first" }).index,
    [4, 0, 1, 3, 5, 2],
  );
  assert.deepEqual(x.rank().values, [5, 3.5, 1, 3.5, null, 2]);
  assert.deepEqual(x.isin([5n]).values, x.eq(5).values);
  assert.equal(x.min(), -1.5);
  assert.equal(x.max(), 100n);
  assert.equal(df.groupBy("x").ngroups, 5);
  assert.deepEqual(df.merge(new DataFrame({ x: [5n] }), { on: "x" }).values, [
    [5n],
  ]);
});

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
