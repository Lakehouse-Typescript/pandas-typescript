import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, readCSV, readJSON, Series } from "pandas-typescript";

const wide = 9007199254740993n;

test("sales keep exact cents through a price lookup and regional totals", () => {
  const orders = readCSV(`region,sku,units
West,tea,3
East,tea,2
East,coffee,4
West,coffee,1
East,tea,
`);
  const prices = readJSON(`[
    {"sku":"tea","cents":9007199254740991},
    {"sku":"coffee","cents":9007199254740993}
  ]`);
  const priced = orders
    .dropna({ subset: "units" })
    .merge(prices, { on: "sku", validate: "m:1" })
    .assign({ revenue: (df) => df.get("units").mul(df.get("cents")) });
  const tea = wide - 2n;
  assert.deepEqual(priced.get("revenue").values, [
    3n * tea,
    2n * tea,
    4n * wide,
    wide,
  ]);
  const totals = priced
    .groupBy("region", { asIndex: false })
    .agg({ units: "sum", revenue: "sum" });
  assert.deepEqual(totals.values, [
    ["East", 6, 2n * tea + 4n * wide],
    ["West", 4, 3n * tea + wide],
  ]);
});

test("arithmetic aligns repeated labels and propagates missing cells", () => {
  const options = { name: "cents", indexName: "sku" };
  const a = new Series([wide, 2, null], { ...options, index: ["b", "b", "c"] });
  const b = new Series([3, -1, 1.5, 2], {
    ...options,
    index: ["b", "b", "c", "a"],
  });
  const delta = a.sub(b);
  assert.deepEqual(delta.index, ["a", "b", "b", "b", "b", "c"]);
  assert.equal(delta.name, "cents");
  assert.equal(delta.indexName, "sku");
  assert.deepEqual(delta.values, [null, wide - 3n, wide + 1n, -1n, 3n, null]);
  assert.deepEqual(a.add(a).values, [2n * wide, 4n, null]);
  assert.deepEqual(a.mul(-2).values, [-2n * wide, -4n, null]);
  assert.deepEqual(a.values, [wide, 2, null]);
});

test("differences support signed periods, nulls and repeated labels", () => {
  const s = new Series([wide, wide + 1n, null, -2, 2], {
    name: "cents",
    index: ["a", "a", "b", "c", "d"],
  });
  assert.deepEqual(s.diff().values, [null, 1n, null, null, 4n]);
  assert.deepEqual(s.diff(-1).values, [-1n, null, null, -4n, null]);
  assert.deepEqual(s.diff(0).values, [0n, 0n, null, 0n, 0n]);
  assert.deepEqual(s.toFrame().diff().raw("cents"), s.diff().values);
});

test("frames choose precision per column with scalars, series and frames", () => {
  const df = new DataFrame({ cents: [wide, 2], units: [1, 3] });
  const rates = new Series([0.5, 2], { index: ["units", "cents"] });
  assert.deepEqual(df.mul(rates).values, [
    [wide * 2n, 0.5],
    [4n, 1.5],
  ]);
  const other = new DataFrame(
    { units: [2n, 5n], cents: [3, 4] },
    { index: [1, 0] },
  );
  assert.deepEqual(df.add(other).values, [
    [wide + 4n, 6n],
    [5n, 5n],
  ]);
  assert.deepEqual(df.sub(wide).values, [
    [0n, 1n - wide],
    [2n - wide, 3n - wide],
  ]);
});

test("exact arithmetic accepts safe integers in either order", () => {
  for (const value of [1.5, 2 ** 53, Infinity, -Infinity, true, "3"]) {
    for (const op of ["add", "sub", "mul"]) {
      assert.throws(() => new Series([value])[op](wide), /safe integer/);
      assert.throws(() => new Series([wide])[op](value), /safe integer/);
    }
    assert.throws(() => new Series([value, wide]).diff(), /safe integer/);
  }
  assert.deepEqual(new Series([1, null, NaN]).mul(wide).values, [
    wide,
    null,
    null,
  ]);
  assert.deepEqual(new Series([1.5, 2]).mul(1.5).values, [2.25, 3]);
  assert.deepEqual(new Series(["a", null]).add("b").values, ["ab", null]);
  assert.throws(() => new Series([wide]).div(2), /numeric/);
});
