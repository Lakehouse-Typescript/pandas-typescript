import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame } from "pandas-typescript";

test("rolling frames use the requested degrees of freedom in each column", () => {
  const df = new DataFrame({ x: [1, 3, 5], y: [null, 2, 6] });
  const w = df.rolling(2, { minPeriods: 1 });
  assert.deepEqual(w.var(0).values, [
    [0, null],
    [1, 0],
    [1, 4],
  ]);
  assert.deepEqual(w.std(0).values, [
    [0, null],
    [1, 0],
    [1, 2],
  ]);
  assert.deepEqual(w.var().values, [
    [null, null],
    [2, null],
    [2, 8],
  ]);
  assert.deepEqual(w.std().values, w.std(1).values);
  assert.equal(df.rolling(3).var(2).at(2, "x"), 8);
  assert.throws(() => w.var(-1), RangeError);
  assert.throws(() => w.std(0.5), RangeError);
});

test("centered and expanding frame windows preserve labels and column order", () => {
  const df = new DataFrame(
    { x: [null, 4, 2, 8], y: [1, 5, Infinity, 2] },
    {
      columns: ["y", "x"],
      index: [
        ["a", 1],
        ["a", 1],
        ["b", 2],
        ["b", 3],
      ],
      indexNames: ["key", "row"],
    },
  );
  const centered = df
    .rolling(3, { center: true, minPeriods: 2 })
    .quantile(0.25);
  assert.deepEqual(centered.values, [
    [2, null],
    [2, 2.5],
    [2.75, 3],
    [null, 3.5],
  ]);
  const expanding = df.expanding(2);
  for (const result of [centered, expanding.quantile(0.95), expanding.sum()]) {
    assert.deepEqual(result.index, df.index);
    assert.deepEqual(result.indexNames, df.indexNames);
    assert.deepEqual(result.columns, df.columns);
  }
  for (const name of df.columns) {
    const column = df.get(name).expanding(2);
    for (const op of ["sum", "count", "mean", "min", "max", "median"]) {
      assert.deepEqual(expanding[op]().raw(name), column[op]().values);
    }
    assert.deepEqual(expanding.std(0).raw(name), column.std(0).values);
    assert.deepEqual(expanding.var(2).raw(name), column.var(2).values);
    assert.deepEqual(
      expanding.quantile(0.95).raw(name),
      column.quantile(0.95).values,
    );
  }
});

test("expanding frames handle exact integers, empty shapes and short histories", () => {
  const wide = 9007199254740993n;
  const df = new DataFrame({ cents: [2, null, wide] });
  assert.deepEqual(df.expanding().sum().raw("cents"), [2n, 2n, wide + 2n]);
  assert.deepEqual(df.expanding(4).max().raw("cents"), [null, null, null]);
  assert.deepEqual(df.head(0).expanding().min().shape, [0, 1]);
  assert.deepEqual(df.select([]).expanding().mean().shape, [3, 0]);
});
