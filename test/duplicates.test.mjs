import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, Series } from "pandas-typescript";

test("duplicate flags and retained rows follow positions with repeated labels", () => {
  const index = ["x", "x", "y", "x", "z", "z", "y", "w", "y"];
  const frame = new DataFrame(
    { id: [5, 5n, null, 5, "5", NaN, 5, -0, 0], row: index.map((_, i) => i) },
    { index, indexName: "order" },
  );
  const series = frame.get("id");
  for (const [keep, rows] of [
    ["first", [0, 1, 2, 4, 7]],
    ["last", [1, 4, 5, 6, 8]],
    [false, [1, 4]],
  ]) {
    const expected = index.map((_, i) => !rows.includes(i));
    for (const mask of [
      frame.duplicated("id", keep),
      series.duplicated(keep),
    ]) {
      assert.deepEqual(mask.values, expected);
      assert.deepEqual(mask.index, index);
      assert.equal(mask.indexName, "order");
    }
    const kept = frame.dropDuplicates(["id"], keep);
    assert.deepEqual(kept.raw("row"), rows);
    assert.deepEqual(
      kept.index,
      rows.map((i) => index[i]),
    );
    assert.equal(kept.indexName, "order");
    assert.deepEqual(series.dropDuplicates(keep).values, kept.raw("id"));
  }
});

test("dates and tuples compare by value without collisions with string keys", () => {
  const date = new Date(1);
  const values = [date, "d1", new Date(1), [1], "a2:f1", [1], [1n], null];
  const s = new Series(values);
  const frame = new DataFrame({ v: values });
  assert.deepEqual(s.dropDuplicates().index, [0, 1, 3, 4, 6, 7]);
  assert.deepEqual(frame.dropDuplicates().index, s.dropDuplicates().index);
  date.setTime(NaN);
  assert.deepEqual(frame.dropDuplicates("v", false).index, [1, 2, 4, 6]);
  assert.throws(() => new Series([{}]).duplicated(), /scalar or tuple/);
});

test("compound keys retain field boundaries and distinguish numeric types", () => {
  const frame = new DataFrame({
    a: ["a", "a|b", "a", "a", "a", "a", "a"],
    b: ["b|c", "c", "b|c", 1, 1n, 1, "b|c"],
  });
  assert.deepEqual(frame.dropDuplicates().index, [0, 1, 3, 4]);
  assert.deepEqual(
    frame.dropDuplicates(["a", "b"], "last").index,
    [1, 4, 5, 6],
  );
  assert.deepEqual(frame.dropDuplicates(undefined, false).index, [1, 4]);
  assert.deepEqual(frame.dropDuplicates([], "last").index, [6]);
  assert.deepEqual(frame.head(0).duplicated().values, []);
});

test("sparse record gaps share the missing key and get a boolean flag", () => {
  const rows = new Array(4);
  rows[1] = { k: 3 };
  rows[3] = { k: null };
  const frame = new DataFrame(rows, { columns: ["k"] });
  assert.deepEqual(frame.duplicated().values, [false, false, true, true]);
  assert.deepEqual(frame.dropDuplicates("k", "last").index, [1, 3]);
  assert.deepEqual(frame.dropDuplicates("k", false).index, [1]);
});
