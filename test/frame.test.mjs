import test from "node:test";
import assert from "node:assert/strict";
import { DataFrame, Series, concat, merge } from "pandas-typescript";
test("numeric feature matrices follow selected columns and reject missing values", () => {
  const d = new DataFrame({ name: ["A", "B"], x: Float64Array.of(3, 4), y: [1, 2] });
  const matrix = d.toMatrix(["y", "x"]);
  assert.deepEqual(matrix, [[1, 3], [2, 4]]);
  matrix[0][0] = 99;
  assert.equal(d.raw("y")[0], 1);
  assert.throws(() => d.toMatrix(), /name at row 0/);
  assert.throws(() => d.toMatrix(["z"]), /Unknown/);
  assert.throws(() => d.toMatrix(["x", "x"]), /unique/);
  for (const value of [1n, null, true, NaN, Infinity, "1"])
    assert.throws(() => new DataFrame({ x: [0, value] }).toMatrix(), /x at row 1/);
  assert.deepEqual(new DataFrame({ x: [] }).toMatrix(), []);
});
const df = new DataFrame(
  {
    team: ["b", "a", "b", "a", null],
    n: [3, 1, null, 2, 10],
    cost: [2, 4, 8, 4, 0],
  },
  { index: ["u", "v", "w", "x", "y"] },
);
test("construct from sparse records, arrays and typed arrays", () => {
  const d = DataFrame.fromRecords([{ x: 1 }, { y: 2, x: undefined }]);
  assert.deepEqual(d.columns, ["x", "y"]);
  assert.deepEqual(d.values, [
    [1, null],
    [null, 2],
  ]);
  assert.deepEqual(d.dtypes, { x: "number", y: "number" });
  assert.deepEqual(d.shape, [2, 2]);
  assert.deepEqual(
    new DataFrame({ x: new Float32Array([1, 2]) }).get("x").values,
    [1, 2],
  );
  assert.deepEqual(DataFrame.fromRows([[1], [2]], ["x"]).values, [[1], [2]]);
  assert.throws(() => new DataFrame({ a: [1], b: [] }), /Length/);
  assert.throws(() => DataFrame.fromRows([[1, 2]], ["a"]), /Length/);
  assert.throws(() => new DataFrame([], { columns: ["x", "x"] }), /unique/);
  assert.throws(() => df.column("unknown"), /Unknown/);
});
test("a supplied projection reads just the selected record fields", () => {
  const row = new Proxy({ x: 1 }, {
    ownKeys() { throw new Error("unexpected column discovery"); },
  });
  const frame = new DataFrame([row], { columns: ["y", "x"] });
  assert.deepEqual(frame.values, [[null, 1]]);
  assert.deepEqual(new DataFrame([row], {columns: []}).shape, [1, 0]);
});
test("slices preserve labeled columns and follow array bounds", () => {
  const a = new DataFrame(
    { ["__proto__"]: [1, 2, 3, 4], v: [null, true, false, null] },
    {
      index: [
        ["a", 1],
        ["b", 2],
        ["a", 1],
        ["d", 4],
      ],
      indexNames: ["key", "id"],
    },
  );
  for (const args of [
    [],
    [-3, -1],
    [2, 1],
    [-8, 20],
    [1.5, Infinity],
    [NaN, 2],
  ]) {
    const expected = a.take([0, 1, 2, 3].slice(...args));
    const actual = a.slice(...args);
    assert.ok(actual.equals(expected));
    assert.deepEqual(actual.indexNames, a.indexNames);
  }
  assert.ok(a.tail(-1).equals(a.take([1, 2, 3])));
  assert.ok(a.head(-1).equals(a.take([0, 1, 2])));
});
test("empty shapes survive projections and concatenation", () => {
  const d = new DataFrame([{}, {}]);
  assert.deepEqual(d.shape, [2, 0]);
  assert.deepEqual(d.head(1).shape, [1, 0]);
  assert.deepEqual(d.resetIndex({ drop: true }).shape, [2, 0]);
  assert.deepEqual(concat([d, d]).shape, [4, 0]);
  assert.deepEqual(df.select([]).shape, [5, 0]);
  assert.deepEqual(df.head(0).columns, df.columns);
  assert.deepEqual(
    df.head(0).groupby("team").sum().resetIndex().columns,
    df.columns,
  );
  assert.deepEqual(
    new DataFrame({}, { index: ["a", "b"], columns: ["x"] }).values,
    [[null], [null]],
  );
});
test("constructor and assign align labeled columns and validate lengths", () => {
  const x = new Series([2, 3], { index: ["c", "a"] }),
    y = new Series([4, 5], { index: ["b", "a"] });
  const d = new DataFrame({ x, y });
  assert.deepEqual(d.index, ["a", "b", "c"]);
  assert.deepEqual(d.values, [
    [3, 5],
    [null, 4],
    [2, null],
  ]);
  const e = d.assign({ x: y, z: (f) => f.get("x").mul(2), flag: true });
  assert.deepEqual(e.values, [
    [5, 5, 10, true],
    [4, 4, 8, true],
    [null, null, null, true],
  ]);
  assert.equal(d.at("a", "x"), 3);
  assert.throws(() => d.assign({ price: [1] }), /Length/);
});
test("named single and multiple indexes round trip", () => {
  const d = df.set_index(["team", "cost"]);
  assert.deepEqual(d.index[0], ["b", 2]);
  assert.equal(d.at(["b", 2], "n"), 3);
  assert.deepEqual(d.loc([["a", 4]]).get("n").values, [1, 2]);
  assert.deepEqual(d.reset_index().select(df.columns).values, df.values);
  assert.throws(
    () => df.setIndex("team", { verifyIntegrity: true }),
    /Duplicate/,
  );
  assert.throws(
    () => df.setIndex("team", { drop: false }).resetIndex(),
    /unique/,
  );
  assert.deepEqual(df.reindex(["z", "v"], 0).values, [
    [0, 0, 0],
    ["a", 1, 4],
  ]);
});
test("selection, filtering and stable sorting retain original row labels", () => {
  assert.equal(df.iat(-2, -1), 4);
  assert.deepEqual(df.iloc(-1), { team: null, n: 10, cost: 0 });
  assert.deepEqual(df.loc(["v", "u"]).index, ["v", "u"]);
  assert.deepEqual(df.filter((r) => r.cost > 3).index, ["v", "w", "x"]);
  assert.deepEqual(df.filter(df.get("n").gt(2)).index, ["u", "y"]);
  assert.deepEqual(
    df.sort_values(["team", "n"], { ascending: [true, false] }).index,
    ["x", "v", "u", "w", "y"],
  );
  assert.deepEqual(df.nlargest(2, "cost").index, ["w", "v"]);
  assert.deepEqual(df.drop("team").rename({ n: "amount" }).columns, [
    "amount",
    "cost",
  ]);
  assert.throws(() => df.rename({ n: "cost" }), /unique/);
  assert.throws(
    () => df.sortValues(["team", "n"], { ascending: [true] }),
    /Length/,
  );
});
test("dropna, fillna, row application and deduplication", () => {
  assert.deepEqual(df.dropna().index, ["u", "v", "x"]);
  assert.deepEqual(df.dropna({ thresh: 2 }).index, df.index);
  assert.deepEqual(df.fillna({ n: 0 }).iloc(2), { team: "b", n: 0, cost: 8 });
  assert.equal(df.fillna({ n: 0 }).iloc(4).team, null);
  assert.deepEqual(df.drop_duplicates("team", false).index, ["y"]);
  assert.deepEqual(
    df.applyRows((r) => (r.n === null ? null : r.n * r.cost)).values,
    [6, 4, null, 8, 0],
  );
  assert.deepEqual(df.select(["n", "cost"]).sum().values, [16, 18]);
  assert.deepEqual(df.describe().columns, ["n", "cost"]);
  assert.equal(df.corr().at("n", "n"), 1);
  assert.deepEqual(df.select(["cost"]).rolling(2).sum().values, [
    [null],
    [6],
    [12],
    [12],
    [4],
  ]);
});
test("group reductions include null groups on request, preserve discovery order and expose keys", () => {
  const g = df.groupby("team", { sort: false, dropna: false });
  assert.equal(g.ngroups, 3);
  assert.deepEqual(g.getGroup("b").index, ["u", "w"]);
  assert.deepEqual(g.sum().resetIndex().values, [
    ["b", 3, 10],
    ["a", 3, 8],
    [null, 10, 0],
  ]);
  assert.deepEqual(g.size().values, [[2], [2], [1]]);
  assert.deepEqual(
    g.agg({ n: ["sum", "count"], avg: { column: "cost", agg: "mean" } })
      .columns,
    ["n_sum", "n_count", "avg"],
  );
  assert.deepEqual(g.agg({ cost: (s) => s.max() - s.min() }).values, [
    [6],
    [0],
    [0],
  ]);
  assert.deepEqual(g.filter((d) => d.length > 1).index, ["u", "v", "w", "x"]);
  assert.deepEqual(g.apply((d) => ({ total: d.get("cost").sum() })).values, [
    [10],
    [8],
    [0],
  ]);
  assert.deepEqual(g.head(1).index, ["u", "v", "y"]);
  assert.deepEqual(g.tail(1).index, ["w", "x", "y"]);
  assert.deepEqual(df.groupby("team").transform("cost", "mean").values, [
    5,
    4,
    5,
    4,
    null,
  ]);
  assert.deepEqual(g.cumcount().values, [0, 0, 1, 1, 0]);
  assert.deepEqual(df.groupBy("team", { asIndex: false }).count().values, [
    ["a", 2, 2],
    ["b", 1, 2],
  ]);
  assert.deepEqual(df.groupBy(["team", "cost"]).sum().resetIndex().values, [
    ["a", 4, 3],
    ["b", 2, 3],
    ["b", 8, 0],
  ]);
});
test("single-column grouping and joins preserve typed keys and match by value", () => {
  const left = new DataFrame({
    k: [1, "1", [1, "x"], new Date(0), [1, "x"], null, NaN],
    v: [1, 2, 3, 4, 5, 6, 7],
  });
  const totals = left.groupBy("k", { sort: false, dropna: false }).sum();
  assert.deepEqual(totals.index, [1, "1", [1, "x"], new Date(0), null]);
  assert.deepEqual(totals.get("v").values, [1, 2, 8, 4, 13]);
  const right = new DataFrame({
    k: [new Date(0), [1, "x"], "1", 1, null],
    total: [4, 8, 2, 1, 13],
  });
  const result = left.merge(right, { on: "k", validate: "m:1" });
  assert.deepEqual(result.get("total").values, [1, 2, 8, 4, 8, 13, 13]);
  assert.deepEqual(
    right.merge(left, { on: "k", how: "right", validate: "1:m" }).get("v").values,
    left.get("v").values,
  );
  assert.throws(
    () => right.merge(left, { on: "k", how: "right", validate: "1:1" }),
    /Right keys/,
  );
});
test("inferred and projected columns materialize sparse row gaps as nulls", () => {
  const rows = new Array(5);
  rows[1] = { key: "tea" };
  rows[3] = { qty: 2, key: null };
  const index = ["a", "b", "c", "d", "e"];
  for (const columns of [undefined, ["key", "qty"]]) {
    const frame = DataFrame.fromRecords(rows, { columns, index });
    assert.deepEqual(frame.columns, ["key", "qty"]);
    assert.deepEqual(frame.raw("key"), [null, "tea", null, null, null]);
    assert.deepEqual(frame.raw("qty"), [null, null, null, 2, null]);
    assert.deepEqual(frame.row(0), { key: null, qty: null });
    assert.deepEqual(frame.dropDuplicates().index, ["a", "b", "d"]);
  }
  assert.deepEqual(new DataFrame(new Array(3)).shape, [3, 0]);
  assert.throws(() => new DataFrame([undefined]), /row records/);
});
test("single-column keys include gaps in sparse record arrays", () => {
  const rows = [{ k: 1 }, , { k: 2 }];
  const frame = new DataFrame(rows, { columns: ["k"] });
  assert.deepEqual(
    frame.groupBy("k", { dropna: false }).size().index,
    [1, 2, null],
  );
  const missing = new DataFrame({ k: [null], matched: [true] });
  assert.deepEqual(frame.merge(missing, { on: "k", how: "left" }).values, [
    [1, null],
    [null, true],
    [2, null],
  ]);
  assert.deepEqual(missing.merge(frame, { on: "k" }).values, [[null, true]]);
  const other = new DataFrame({ k: [3] });
  assert.deepEqual(other.merge(frame, { on: "k", how: "outer" }).values, [
    [1], [2], [3], [null],
  ]);
});
test("outer join orders keys, expands duplicates and matches nulls", () => {
  const a = new DataFrame({ k: [2, 1, 2, null], x: [1, 2, null, 4] }),
    b = new DataFrame({ k: [3, 2, 2, null], x: [7, 8, 9, 10] });
  const joined = merge(a, b, { on: "k", how: "outer", indicator: true });
  assert.deepEqual(joined.columns, ["k", "x_x", "x_y", "_merge"]);
  assert.deepEqual(joined.values, [
    [1, 2, null, "left_only"],
    [2, 1, 8, "both"],
    [2, 1, 9, "both"],
    [2, null, 8, "both"],
    [2, null, 9, "both"],
    [3, null, 7, "right_only"],
    [null, 4, 10, "both"],
  ]);
  assert.deepEqual(a.merge(b, { on: "k", how: "left_anti" }).index, [2]);
  assert.deepEqual(a.merge(b, { on: "k", how: "right_anti" }).values, [
    [3, null, 7],
  ]);
  assert.equal(a.merge(b, { how: "cross" }).length, 16);
  assert.throws(() => a.merge(b, { on: "k", validate: "1:m" }), /Left/);
  assert.throws(() => a.merge(b, { on: "k", validate: "m:1" }), /Right/);
  assert.throws(() => a.merge(b, { on: "k", suffixes: ["", ""] }), /unique/);
  assert.throws(() => a.merge(b, { how: "cross", on: "k" }));
});
test("composite joins and differently named keys retain both columns", () => {
  const a = new DataFrame({ id: [1, 1], v: ["a", "b"] }),
    b = new DataFrame({ key: [1, 2], v: ["b", "b"] });
  assert.deepEqual(
    a.merge(b, { leftOn: ["id", "v"], rightOn: ["key", "v"] }).values,
    [[1, "b", 1]],
  );
  assert.deepEqual(
    a.merge(b, { leftOn: "id", rightOn: "key", how: "right" }).values,
    [
      [1, "a", 1, "b"],
      [1, "b", 1, "b"],
      [null, null, 2, "b"],
    ],
  );
  assert.deepEqual(a.head(0).merge(b, { on: "v", how: "left" }).columns, [
    "id",
    "v",
    "key",
  ]);
  assert.throws(() => a.merge(b, { leftOn: "id" }));
});
test("vertical and horizontal concatenation align axes", () => {
  const a = new DataFrame({ x: [1, 2], y: [3, 4] }, { index: ["a", "b"] }),
    b = new DataFrame({ y: [5], z: [6] }, { index: ["c"] });
  assert.deepEqual(concat([a, b]).values, [
    [1, 3, null],
    [2, 4, null],
    [null, 5, 6],
  ]);
  assert.deepEqual(
    concat([a, b], { join: "inner", ignoreIndex: true }).values,
    [[3], [4], [5]],
  );
  assert.deepEqual(concat([a, b.get("z")], { axis: 1 }).values, [
    [1, 3, null],
    [2, 4, null],
    [null, null, 6],
  ]);
  assert.deepEqual(
    concat([a, b.get("z")], { axis: 1, join: "inner" }).shape,
    [0, 3],
  );
  assert.throws(() => concat([a, a], { verifyIntegrity: true }), /Overlapping/);
  assert.throws(() => concat([a, a], { axis: 1 }), /unique/);
  assert.deepEqual(concat([a.get("x"), b.get("y")]).values, [1, 2, 5]);
});
test("pivot, melt and pivot tables handle sparse combinations and repeats", () => {
  const d = new DataFrame({
    k: ["a", "a", "b"],
    field: ["x", "y", "x"],
    val: [1, 2, 3],
  });
  const opts = { index: "k", columns: "field", values: "val" };
  const wide = d.pivot(opts);
  assert.deepEqual(wide.values, [
    [1, 2],
    [3, null],
  ]);
  assert.deepEqual(
    wide.resetIndex().melt({ idVars: "k", varName: "field", valueName: "val" })
      .values,
    [
      ["a", "x", 1],
      ["b", "x", 3],
      ["a", "y", 2],
      ["b", "y", null],
    ],
  );
  const repeated = concat([d, d]);
  assert.throws(() => repeated.pivot(opts), /Duplicate/);
  assert.deepEqual(
    repeated.pivot_table({ ...opts, aggfunc: "sum", fillValue: 0 }).values,
    [
      [2, 4],
      [6, 0],
    ],
  );
});
test("frame arithmetic aligns both dimensions and broadcasts by column", () => {
  const a = new DataFrame({ y: [1, 2], x: [3, 4] }, { index: ["a", "b"] });
  const b = new DataFrame({ z: [5, 6], x: [7, 8] }, { index: ["c", "b"] });
  assert.deepEqual(a.add(b).columns, ["x", "y", "z"]);
  assert.deepEqual(a.add(b).values, [
    [null, null, null],
    [12, null, null],
    [null, null, null],
  ]);
  assert.deepEqual(a.mul(new Series([10, 20], { index: ["x", "y"] })).values, [
    [30, 20],
    [40, 40],
  ]);
  assert.deepEqual(a.gt(2).values, [
    [false, true],
    [false, true],
  ]);
  assert.deepEqual(a.T.T.values, a.values);
  assert.deepEqual(a.T.index, ["y", "x"]);
  assert.deepEqual(df.selectDtypes("number").columns, ["n", "cost"]);
});
test("index joins expand matching pairs even for identical duplicate labels", () => {
  const a = new DataFrame({ x: [1, 2] }, { index: ["b", "b"] });
  const b = new DataFrame({ y: [3, 4] }, { index: ["b", "b"] });
  assert.deepEqual(a.join(b).values, [
    [1, 3],
    [1, 4],
    [2, 3],
    [2, 4],
  ]);
  assert.throws(() => a.join(a), /unique/);
  assert.deepEqual(a.join(a, { rsuffix: "_r" }).columns, ["x", "x_r"]);
  assert.deepEqual(
    a.join(new DataFrame({ y: [5] }, { index: ["a"] }), { how: "outer" })
      .values,
    [
      [null, 5],
      [1, null],
      [2, null],
    ],
  );
});
test("explode arrays while retaining empty lists and original labels", () => {
  const d = new DataFrame({
    x: [[1, 2], [], 3, null],
    y: ["a", "b", "c", "d"],
  });
  assert.deepEqual(d.explode("x").index, [0, 0, 1, 2, 3]);
  assert.deepEqual(d.explode("x").values, [
    [1, "a"],
    [2, "a"],
    [null, "b"],
    [3, "c"],
    [null, "d"],
  ]);
});
test("frame metadata, scalar comparisons, and index order", () => {
  const d = DataFrame.fromColumns(
    { x: [3, 1, null] },
    { index: ["z", "x", "y"] },
  );
  assert.equal(d.size, 3);
  assert.equal(d.tail(0).empty, true);
  assert.deepEqual(d.sortIndex().index, ["x", "y", "z"]);
  const checks = {
    eq: [false, true, false],
    ne: [true, false, true],
    ge: [true, true, false],
    lt: [false, false, false],
    le: [false, true, false],
  };
  for (const [method, expected] of Object.entries(checks))
    assert.deepEqual(d[method](1).get("x").values, expected);
  assert.deepEqual(d.tail(1).index, ["y"]);
});
test("sorted column concatenation and melt preserve aligned row labels", () => {
  const a = new DataFrame(
    { p: [11, 12] },
    { index: ["b", "a"], indexName: "sku" },
  );
  const b = new DataFrame(
    { q: [20, 21] },
    { index: ["c", "a"], indexName: "sku" },
  );
  const w = concat([a, b], { axis: 1, sort: true });
  assert.deepEqual(w.index, ["a", "b", "c"]);
  assert.equal(w.indexName, "sku");
  assert.equal(w.melt({ ignoreIndex: false }).indexName, "sku");
  assert.equal(concat([a.get("p"), b.get("q")]).indexName, "sku");
  assert.equal(
    concat([a.get("p"), b.get("q")], { ignoreIndex: true }).indexName,
    undefined,
  );
  assert.deepEqual(w.values, [
    [12, 21],
    [11, null],
    [null, 20],
  ]);
  assert.deepEqual(w.melt({ ignoreIndex: false }).index, [
    "a",
    "b",
    "c",
    "a",
    "b",
    "c",
  ]);
});

test("toMatrix lets an imputer distinguish missing measurements from real zeros", () => {
  const data = new DataFrame({
    x: [0, null, 3],
    y: Float64Array.of(NaN, 1, 2),
    name: ["alpha", "beta", "gamma"],
  });
  const values = data.toMatrix(["y", "x"], { naValue: NaN });
  assert.deepEqual(values, [
    [NaN, 0],
    [1, NaN],
    [2, 3],
  ]);
  assert.deepEqual(data.toMatrix(["x"], { naValue: 0 }), [[0], [0], [3]]);
  assert.deepEqual(data.raw("x"), [0, null, 3]);
  assert.throws(() => data.toMatrix(["x"]), /x at row 1/);
  assert.throws(
    () => data.toMatrix(["name"], { naValue: NaN }),
    /name at row 0/,
  );
  for (const invalid of [null, "0", Infinity, -Infinity])
    assert.throws(() => data.toMatrix(["x"], { naValue: invalid }), /naValue/);
  assert.throws(
    () => new DataFrame({ x: [Infinity] }).toMatrix(["x"], { naValue: NaN }),
    /x at row 0/,
  );
});
