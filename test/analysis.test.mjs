import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  Series,
  toDatetime,
  crosstab,
  get_dummies,
  factorize,
} from "pandas-typescript";
test("rolling sums recover as extreme values leave the window", () => {
  const s = new Series([1e308, 1e308, 1, 3, -1e308, -1e308, 4, 6]);
  assert.deepEqual(s.rolling(2).mean().values, [
    null, 1e308, 5e307, 2, -5e307, -1e308, -5e307, 5,
  ]);
  assert.deepEqual(s.rolling(2).sum().values, [
    null, Infinity, 1e308, 4, -1e308, -Infinity, -1e308, 10,
  ]);
  const max = Number.MAX_VALUE;
  const many = new Series([max, max, max, max, null, null, null, null, 2]);
  assert.deepEqual(many.rolling(4, { minPeriods: 1 }).mean().values, [
    max, max, max, max, max, max, max, null, 2,
  ]);
});
test("rolling deviations track changes in magnitude and closely spaced values", () => {
  const max = Number.MAX_VALUE;
  const s = new Series([max, -max, 0, 1e-200, -1e-200, 1, 1 + Number.EPSILON]);
  assert.deepEqual(s.rolling(2).std(0).values, [
    null, max, max / 2, 5e-201, 1e-200, 0.5, 2 ** -53,
  ]);
  const outliers = new Series([1e5, 1, 1e-20, -1e-20, 0]);
  assert.equal(outliers.rolling(3).std().iat(4), 1e-20);
  const values = [max, -max, null, 1e-200, -1e-200, 0, 0, 0];
  const rolling = new Series(values).rolling(3, { minPeriods: 2 });
  for (const op of ["std", "var"]) {
    const expected = values.map((_, i) =>
      new Series(values.slice(Math.max(0, i - 2), i + 1))[op](),
    );
    assert.deepEqual(rolling[op]().values, expected);
  }
});
test("factorization and indicator columns retain category identity", () => {
  const s = new Series(["b", "a", null, "b"]);
  assert.deepEqual(factorize(s), { uniques: ["b", "a"], codes: [0, 1, -1, 0] });
  assert.deepEqual(factorize(s, { sort: true, useNASentinel: false }), {
    uniques: ["a", "b", null],
    codes: [1, 0, 2, 1],
  });
  assert.deepEqual(get_dummies(s, { dummyNA: true }).columns, [
    "a",
    "b",
    "nan",
  ]);
  assert.deepEqual(get_dummies(s, { dummyNA: true }).values, [
    [false, true, false],
    [true, false, false],
    [false, false, true],
    [false, true, false],
  ]);
  const df = new DataFrame({ n: [1, 2, 3, 4], k: s });
  assert.deepEqual(get_dummies(df, { dropFirst: true }).columns, ["n", "k_b"]);
  assert.throws(
    () => get_dummies(new Series(["nan", null]), { dummyNA: true }),
    /unique/,
  );
});
test("cross-tabulation aligns row labels and normalizes per axis", () => {
  const s = new Series(["x", "x", "y", "z"], { name: "team" });
  const t = new Series(["a", "b", "a", null], { index: [2, 0, 1, 3] });
  assert.deepEqual(crosstab(s, t).values, [
    [1, 1],
    [1, 0],
  ]);
  assert.deepEqual(crosstab(s, t, { normalize: "index" }).values, [
    [0.5, 0.5],
    [1, 0],
  ]);
  assert.deepEqual(crosstab(s, t, { normalize: "columns" }).values, [
    [0.5, 1],
    [0.5, 0],
  ]);
  assert.deepEqual(crosstab(s, t, { normalize: true }).values, [
    [1 / 3, 1 / 3],
    [1 / 3, 0],
  ]);
  assert.deepEqual(crosstab(s, t, { dropna: false }).index, ["x", "y", "z"]);
});
test("time bins sort chronologically, fill gaps and handle boundary timestamps", () => {
  const t = toDatetime([
    "2024-02-29T01:15Z",
    "2024-02-29T01:00Z",
    "2024-02-29T02:05Z",
    null,
  ]);
  const d = new DataFrame({ t, x: [2, 1, 4, 10] });
  const r = d.resample("30min", { on: "t" });
  assert.deepEqual(r.sum().values, [[3], [0], [4]]);
  assert.deepEqual(r.first().values, [[1], [null], [4]]);
  assert.deepEqual(r.last().values, [[2], [null], [4]]);
  assert.deepEqual(r.mean().values, [[1.5], [null], [4]]);
  assert.deepEqual(r.count().values, [[2], [0], [1]]);
  assert.deepEqual(
    r.agg({ x: "max" }).index.map((x) => x.toISOString()),
    [
      "2024-02-29T01:00:00.000Z",
      "2024-02-29T01:30:00.000Z",
      "2024-02-29T02:00:00.000Z",
    ],
  );
  assert.deepEqual(
    d.setIndex("t").resample("h", { closed: "right", label: "right" }).sum()
      .values,
    [[1], [2], [4]],
  );
  assert.throws(() => d.resample("ms", { on: "t", maxBins: 100 }), /maxBins/);
  assert.throws(() => d.resample("D"), /Date/);
  assert.throws(() => d.resample("0h", { on: "t" }), RangeError);
});
test("group and row iteration preserve labels and ordered values", () => {
  const d = new DataFrame(
    { k: ["x", "y", "x"], a: [2, 4, 6] },
    { index: [4, 3, 1] },
  );
  const groups = d.groupby("k");
  assert.deepEqual(
    [...groups].map(([k, g]) => [k, g.index]),
    [
      ["x", [4, 1]],
      ["y", [3]],
    ],
  );
  assert.deepEqual(
    [...d.iterrows()].map(([i, r]) => [i, r.a]),
    [
      [4, 2],
      [3, 4],
      [1, 6],
    ],
  );
  for (const [op, result] of Object.entries({
    mean: 4,
    min: 2,
    max: 6,
    first: 2,
    last: 6,
    nunique: 2,
    median: 4,
    std: Math.sqrt(8),
    var: 8,
  })) {
    assert.equal(groups[op]().at("x", "a"), result);
  }
  assert.deepEqual(groups.aggregate({ a: "count" }).values, [[2], [1]]);
  assert.deepEqual(
    groups.transform("a", (s) => s.sub(s.mean())).values,
    [-2, 0, 2],
  );
  assert.throws(() => groups.transform("a", (s) => s.head(1)), /length/);
  assert.throws(() => groups.getGroup("missing"), /Unknown/);
});
test("group transforms align sorted running totals to the original orders", () => {
  const orders = new DataFrame(
    { team: ["x", "y", "x", null, "y"], sales: [90, 80, 10, 7, 20] },
    { index: ["a", "b", "c", "d", "e"], indexName: "order" },
  );
  const totals = orders
    .groupBy("team")
    .transform("sales", (s) => s.sortValues().cumsum());
  assert.deepEqual(totals.values, [100, 100, 10, null, 20]);
  assert.deepEqual(totals.index, orders.index);
  assert.equal(totals.indexName, "order");
  assert.equal(totals.name, "sales");
});
test("group transforms match labels within each group and leave absent labels null", () => {
  const groups = new DataFrame(
    { team: ["x", "y", "x", "y"], sales: [90, 80, 10, 20] },
    { index: [1, 1, 1n, 2] },
  ).groupBy("team");
  assert.deepEqual(
    groups.transform("sales", (s) => s.sortValues().cumsum()).values,
    [100, 100, 10, 20],
  );
  assert.deepEqual(
    groups.transform("sales", (s) => new Series(s.values, { index: [2, 1] }))
      .values,
    [10, 20, null, 80],
  );
});
test("group transforms only reindex unambiguous results with repeated labels", () => {
  const groups = new DataFrame(
    { team: ["x", "x", "x"], sales: [3, 1, 2] },
    { index: ["a", "a", "b"] },
  ).groupBy("team");
  assert.deepEqual(
    groups.transform("sales", (s) => s.mul(2)).values,
    [6, 2, 4],
  );
  const prices = new Series([10, 20, 30], { index: ["a", "b", "c"] });
  assert.deepEqual(
    groups.transform("sales", () => prices).values,
    [10, 10, 20],
  );
  assert.throws(
    () => groups.transform("sales", (s) => s.sortValues()),
    /duplicate labels/,
  );
});
test("date and string accessors compose across nullable inputs", () => {
  const s = new Series(["ab.c", null, "ba.a"]);
  assert.deepEqual(s.str.upper().values, ["AB.C", null, "BA.A"]);
  assert.deepEqual(s.str.startswith("a").values, [true, null, false]);
  assert.deepEqual(s.str.endswith("a").values, [false, null, true]);
  assert.deepEqual(s.str.replace(".", "!").str.split("!").values, [
    ["ab", "c"],
    null,
    ["ba", "a"],
  ]);
  assert.deepEqual(s.str.replace(/a/, "X").values, ["Xb.c", null, "bX.X"]);
  const d = toDatetime(["2024-12-31T23:16Z"]);
  assert.deepEqual(
    [d.dt.year, d.dt.quarter, d.dt.hour, d.dt.minute].map((s) => s.iat(0)),
    [2024, 4, 23, 16],
  );
  assert.throws(() => s.dt.day, /Date/);
});
test("covariance matrices are symmetric and agree with column variances", () => {
  const base = 2 ** 52;
  const frame = new DataFrame({ x: [base, base + 1], y: [1, 2], z: [1, null] });
  assert.deepEqual(frame.cov().values, [
    [0.5, 0.5, null],
    [0.5, 0.5, null],
    [null, null, null],
  ]);
  assert.equal(frame.cov(3).at("x", "y"), null);
  const labeled = new DataFrame(
    { x: [base + 1, base, base], y: [0, 1, 2], tag: ["a", "b", "c"] },
    { index: ["a", "a", "b"] },
  );
  for (const op of ["cov", "corr"]) {
    const matrix = labeled[op]();
    assert.deepEqual(matrix.columns, ["x", "y"]);
    for (const a of matrix.columns) {
      for (const b of matrix.columns) {
        assert.equal(matrix.at(a, b), labeled.get(a)[op](labeled.get(b)));
        assert.equal(matrix.at(a, b), matrix.at(b, a));
      }
      assert.equal(matrix.at(a, a), op === "cov" ? labeled.get(a).var() : 1);
    }
  }
});
test("rolling statistics, shifts and reductions compose column-wise", () => {
  const df = new DataFrame({ x: [1, 2, 3], y: [4, 5, 6] });
  for (const op of [
    "sum",
    "min",
    "max",
    "mean",
    "std",
    "var",
    "count",
    "median",
  ]) {
    assert.deepEqual(
      df.rolling(2)[op]().get("x").values,
      df.get("x").rolling(2)[op]().values,
    );
    assert.equal(df[op]().iat(0), df.get("x")[op]());
  }
  assert.deepEqual(df.quantile(0.5).values, [2, 5]);
  assert.deepEqual(df.nunique().values, [3, 3]);
  assert.deepEqual(df.cov().values, [
    [1, 1],
    [1, 1],
  ]);
  assert.deepEqual(df.shift().get("x").values, [null, 1, 2]);
  assert.deepEqual(df.diff().get("x").values, [null, 1, 1]);
  assert.deepEqual(df.pctChange().get("x").values, [null, 1, 0.5]);
  assert.deepEqual(df.cumsum().get("x").values, [1, 3, 6]);
  assert.deepEqual(df.shift().bfill().values, [
    [1, 4],
    [1, 4],
    [2, 5],
  ]);
  assert.deepEqual(df.shift(-1).ffill().values, [
    [2, 5],
    [3, 6],
    [3, 6],
  ]);
  assert.deepEqual(df.replace(1, null).isna().values, [
    [true, false],
    [false, false],
    [false, false],
  ]);
  assert.deepEqual(df.notna().get("y").values, [true, true, true]);
  assert.deepEqual(df.rank().values, [
    [1, 1],
    [2, 2],
    [3, 3],
  ]);
  assert.deepEqual(df.div(2).round().values, [
    [0, 2],
    [1, 2],
    [2, 3],
  ]);
  assert.deepEqual(df.sub(4).abs().get("x").values, [3, 2, 1]);
  assert.deepEqual(
    df.query((r) => r.x > 1).pipe((f) => f.nsmallest(1, "x")).values,
    [[2, 5]],
  );
  assert.deepEqual(
    df.join(new DataFrame({ z: [2] }, { index: [2] }), { how: "right" }).values,
    [[3, 6, 2]],
  );
});
test("resampled extrema and medians retain empty days", () => {
  const bins = new DataFrame(
    { x: [5, 1, 7] },
    { index: toDatetime(["2000-01-01", "2000-01-01", "2000-01-03"]).values },
  ).resample("D");
  assert.deepEqual(bins.min().values, [[1], [null], [7]]);
  assert.deepEqual(bins.max().values, [[5], [null], [7]]);
  assert.deepEqual(bins.median().values, [[3], [null], [7]]);
});
