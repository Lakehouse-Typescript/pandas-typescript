import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, Series } from "pandas-typescript";

test("top rows keep the first ties, exact integers and original labels", () => {
  const high = 9007199254740993n;
  const x = [
    null,
    5n,
    5,
    5n,
    2 ** 53,
    high,
    5,
    -Infinity,
    ...Array(16).fill(5),
  ];
  const s = new Series(x, {
    name: "amount",
    index: x.map((_, i) => "row" + (i % 3)),
    indexName: "order",
  });
  assert.deepEqual(s.nlargest(), s.take([5, 4, 1, 2, 3]));
  assert.deepEqual(s.nsmallest(3), s.take([7, 1, 2]));
  assert.deepEqual(
    new Series([null, NaN, null, null, NaN]).nlargest(1).index,
    [0],
  );
  assert.deepEqual(new Series([0, -0, 0, 1, 0]).nsmallest(1).values, [0]);
});

test("multi-column selection matches stable sorting at every cutoff", () => {
  const rows = Array.from({ length: 65 }, (_, i) => i);
  const df = new DataFrame(
    {
      score: rows.map((i) => [5, 5n, 2n, null, -1.5, 4, Infinity][i % 7]),
      date: rows.map((i) => (i % 13 ? new Date(i % 3) : null)),
      id: rows,
    },
    { index: rows.map((i) => ["a", i % 4]), indexNames: ["region", "slot"] },
  );
  const by = ["score", "date"];
  for (const op of ["nlargest", "nsmallest"]) {
    const sorted = df.sortValues(by, { ascending: op === "nsmallest" });
    for (let n = 0; n <= df.length + 1; n++) {
      const actual = df[op](n, by);
      const expected = sorted.head(n);
      assert.deepEqual(actual.values, expected.values);
      assert.deepEqual(actual.index, expected.index);
      assert.deepEqual(actual.indexNames, df.indexNames);
      assert.deepEqual(actual.columns, df.columns);
    }
  }
});

test("top rows handle repeated replacements, empty inputs and invalid limits", () => {
  const rows = Array.from({ length: 10000 }, (_, i) => i);
  const s = new Series(rows);
  assert.deepEqual(s.nlargest(31).values, rows.slice(-31).reverse());
  const rising = new Series([...rows, -1]);
  assert.deepEqual(rising.nlargest(31).index, rows.slice(-31).reverse());
  const descending = new Series(rows.toReversed());
  assert.deepEqual(
    descending.nsmallest(32),
    descending.take(rows.slice(-32).reverse()),
  );
  const df = new DataFrame({ x: [] });
  assert.deepEqual(df.nlargest(5, "x").shape, [0, 1]);
  assert.deepEqual(s.nsmallest(0).values, []);
  assert.deepEqual(s.nsmallest(Number.MAX_SAFE_INTEGER), s);
  assert.throws(() => df.nlargest(0, "missing"), /Unknown column/);
  for (const n of [-1, 1.5, Infinity, NaN]) {
    assert.throws(() => s.nlargest(n), RangeError);
    assert.throws(() => df.nsmallest(n, "x"), RangeError);
  }
});

test("object keys select the same rows as a stable sort", () => {
  const id = Array.from({ length: 15 }, (_, i) => i);
  const key = id.map((i) => ({ id: i }));
  const s = new Series(key);
  const df = new DataFrame({ group: id.map(() => 1), key, id });
  const by = ["group", "key"];
  for (const op of ["nlargest", "nsmallest"]) {
    const opts = { ascending: op === "nsmallest" };
    assert.deepEqual(s[op](3), s.sortValues(opts).head(3));
    assert.deepEqual(
      df[op](3, by).values,
      df.sortValues(by, opts).head(3).values,
    );
  }
});

test("an object comparison after seeding can still change the cutoff", () => {
  const values = Array.from({ length: 20 }, (_, i) =>
    i === 0 || i === 19 ? null : { id: i },
  );
  const s = new Series(values);
  for (const op of ["nlargest", "nsmallest"]) {
    const sorted = s.sortValues({ ascending: op === "nsmallest" });
    assert.deepEqual(s[op](3), sorted.head(3));
  }
});
