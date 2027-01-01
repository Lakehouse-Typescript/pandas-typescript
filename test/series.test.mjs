import test from "node:test";
import assert from "node:assert/strict";
import {
  Series,
  isna,
  notna,
  dateRange,
  toDatetime,
  toNumeric,
} from "pandas-typescript";
const s = new Series([4, null, 2, 4, 0], {
  index: ["a", "b", "c", "d", "e"],
  name: "x",
});
test("normalize missing sentinels and protect the input", () => {
  const input = [1, NaN, null, undefined, new Date("bad")];
  const a = new Series(input);
  input[0] = 9;
  assert.deepEqual(a.values, [1, null, null, null, null]);
  assert.deepEqual(a.isna().values, [false, true, true, true, true]);
  assert.equal(a.dtype, "number");
  assert.throws(() => a.values.push(4));
  assert.equal(isna(0), false);
  assert.equal(notna(false), true);
  assert.equal(a.dropna().iat(0), 1);
  assert.deepEqual(a.toFrame().columns, ["0"]);
});
test("positions, labels, slices and empty boundaries", () => {
  assert.equal(s.iat(-1), 0);
  assert.equal(s.at("c"), 2);
  assert.deepEqual(s.iloc([-1, 0]).index, ["e", "a"]);
  assert.deepEqual(s.loc(["c", "c", "a"]).values, [2, 2, 4]);
  assert.deepEqual(s.head(-2).values, [4, null, 2]);
  assert.deepEqual(s.tail(-3).values, [4, 0]);
  assert.equal(s.tail(0).length, 0);
  assert.throws(() => s.iat(-6), RangeError);
  assert.throws(() => s.iat(1.2), RangeError);
  assert.throws(() => s.at("x"), /Unknown/);
  assert.deepEqual(s.reindex(["b", "a", "z"], 9).values, [null, 4, 9]);
});
test("duplicate labels align one-to-one when identical and expand otherwise", () => {
  const a = new Series([1, 2, 3], { index: ["z", "z", "a"] });
  const b = new Series([2, 3, 4], { index: ["a", "a", "z"] });
  assert.deepEqual(a.add(a).values, [2, 4, 6]);
  assert.deepEqual(a.add(b).index, ["a", "a", "z", "z"]);
  assert.deepEqual(a.add(b).values, [5, 6, 5, 6]);
  assert.deepEqual(a.loc(["z"]).values, [1, 2]);
  assert.throws(() => a.at("z"), /Ambiguous/);
  assert.throws(() => a.reindex(["z"]), /duplicate/);
  assert.deepEqual(s.sub(new Series([3, 4], { index: ["a", "w"] })).values, [
    1,
    null,
    null,
    null,
    null,
    null,
  ]);
});
test("labels preserve types, dates and composite key boundaries", () => {
  const labels = [
    ["a", "b:c"],
    ["a:b", "c"],
    1,
    "1",
    null,
    new Date(10),
    10,
    1n,
  ];
  const series = new Series(
    labels.map((_, i) => i),
    { index: labels },
  );
  assert.deepEqual(
    series.loc([...labels].reverse()).values,
    [7, 6, 5, 4, 3, 2, 1, 0],
  );
  assert.equal(series.at(new Date(10)), 5);
  assert.throws(() => new Series([1], { index: [{}] }), /scalars/);
});
test("boolean masks align by label and reject incomplete masks", () => {
  const mask = new Series([true, false, false, false, true], {
    index: ["e", "b", "c", "a", "d"],
  });
  assert.deepEqual(s.filter(mask).index, ["d", "e"]);
  assert.deepEqual(s.where(mask, -1).values, [-1, -1, -1, 4, 0]);
  assert.throws(() => s.filter([true]), /Length/);
  assert.throws(() => s.filter(new Series([true])), /Unalignable/);
  assert.throws(() => s.filter([0, 0, 0, 0, 0]), /boolean/);
  assert.deepEqual(s.filter(s.ge(2).and(s.lt(4))).values, [2]);
  assert.deepEqual(s.between(2, 4).values, [true, false, true, true, false]);
  assert.deepEqual(s.isin([null, 4]).values, [true, true, false, true, false]);
});
test("interpolation keeps finite values across wide ranges and preserves labels", () => {
  const index = ["a", "b", "c", "d", "e"];
  const s = new Series([-1e308, null, 1e308, null, null], { index });
  assert.deepEqual(s.interpolate().values, [-1e308, 0, 1e308, 1e308, 1e308]);
  assert.deepEqual(s.interpolate().index, index);
  const ramp = new Series([0, null, null, null, 1e308]);
  assert.deepEqual(
    ramp.interpolate().values,
    [0, 2.5e307, 5e307, 7.5e307, 1e308],
  );
});
test("distinct counts use value equality for dates and normalized nulls", () => {
  const s = new Series([new Date(0), new Date(0), 0, "0", null, NaN]);
  assert.equal(s.nunique(), 3);
  assert.equal(s.nunique(false), 4);
});
test("fill, interpolate and shift preserve holes", () => {
  const a = new Series([null, 1, null, null, 7, null]);
  assert.deepEqual(a.interpolate().values, [null, 1, 3, 5, 7, 7]);
  assert.deepEqual(a.ffill(1).values, [null, 1, 1, null, 7, 7]);
  assert.deepEqual(a.bfill(1).values, [1, 1, null, 7, 7, null]);
  assert.deepEqual(a.shift(-2, 0).values, [null, null, 7, null, 0, 0]);
  assert.deepEqual(s.pct_change().values, [null, null, null, 1, -1]);
  assert.deepEqual(s.diff(-1).values, [null, null, -2, 4, null]);
  assert.deepEqual(s.cumprod().values, [4, null, 8, 32, 0]);
  assert.deepEqual(s.cumsum().values, [4, null, 6, 10, 10]);
});
test("descriptive statistics, quantiles and stable summation", () => {
  assert.equal(s.sum(), 10);
  assert.equal(s.mean(), 2.5);
  assert.equal(s.median(), 3);
  assert.equal(s.sum({ skipna: false }), null);
  assert.equal(s.sum({ minCount: 5 }), null);
  assert.equal(s.var(0), 2.75);
  assert.equal(s.std(), Math.sqrt(11 / 3));
  assert.equal(s.quantile(0.25), 1.5);
  assert.equal(s.quantile(0.5, "nearest"), 4);
  assert.throws(() => s.quantile(-1));
  assert.equal(new Series([1e16, 1, -1e16]).sum(), 1);
  assert.equal(new Series(["a", null, "b"]).sum(), "ab");
  assert.equal(new Series([1n, 2n]).prod(), 2n);
  assert.equal(new Series([false, true, true]).mean(), 2 / 3);
  assert.throws(() => new Series(["a"]).mean(), /numeric/);
  const empty = new Series();
  assert.deepEqual(
    [
      empty.sum(),
      empty.prod(),
      empty.mean(),
      empty.std(),
      empty.min(),
      empty.all(),
      empty.any(),
    ],
    [0, 1, null, null, null, true, false],
  );
  assert.equal(s.corr(s), 1);
  assert.equal(new Series([2, 2]).corr(new Series([1, 2])), null);
  assert.equal(new Series([1, 2, 3]).cov(new Series([2, 4, 6])), 2);
});
test("mean and standard deviation preserve representable results", () => {
  for (const x of [1e-200, 1e200, 1e308, Number.MIN_VALUE, Number.MAX_VALUE]) {
    assert.equal(new Series([x, null, x, x]).mean(), x);
    assert.equal(new Series([-x, null, x]).std(0), x);
  }
  assert.equal(new Series([1e308, 1e308, -1e308, -1e308]).mean(), 0);
  assert.equal(new Series([1e16, 1e16 + 2]).var(0), 1);
  assert.equal(new Series([1, Infinity]).mean(), Infinity);
  assert.equal(new Series([-Infinity, Infinity]).mean(), null);
  assert.equal(new Series([1, Infinity]).std(), null);
});
test("quantiles and correlations stay finite across extreme scales", () => {
  const extremes = new Series([-1e308, 1e308]);
  assert.equal(extremes.median(), 0);
  assert.equal(extremes.quantile(0.75), 5e307);
  const offsets = new Series([0, 2, 4, 6]);
  assert.equal(offsets.add(1e16).corr(offsets), 1);
  assert.equal(offsets.corr(offsets.add(1e16)), 1);
  for (const scale of [1e-200, 1e-100, 1e100, 1e200]) {
    const values = new Series([scale, 2 * scale, 3 * scale, null]);
    assert.equal(values.corr(values), 1);
    const reversed = new Series([3 * scale, 2 * scale, scale, 1e308]);
    assert.ok(Math.abs(values.corr(reversed) + 1) < 1e-12);
  }
});
test("covariance centers aligned pairs before averaging large offsets", () => {
  const base = 2 ** 52;
  const x = new Series([base, base + 1]);
  const y = new Series([1, 2]);
  assert.equal(x.cov(y), 0.5);
  assert.equal(y.cov(x), 0.5);
  assert.equal(x.cov(x), x.var());
  assert.equal(x.cov(y, 0), 0.25);
  assert.equal(x.cov(y, 2), null);
  const a = new Series([null, base, base + 1, 1e308], {
    index: ["a", "b", "c", "d"],
  });
  const b = new Series([null, -1, 1, 1e308], {
    index: ["d", "c", "b", "a"],
  });
  assert.equal(a.cov(b, 1, 2), -1);
  assert.equal(b.cov(a, 1, 2), -1);
  assert.equal(a.cov(b, 1, 3), null);
  assert.equal(a.corr(b), -1);
});
test("covariance restores both units without intermediate overflow or underflow", () => {
  const huge = new Series([-(2 ** 1023), 2 ** 1023]);
  const tiny = new Series([-Number.MIN_VALUE, Number.MIN_VALUE]);
  assert.equal(huge.cov(tiny), 2 ** -50);
  assert.equal(tiny.cov(huge), 2 ** -50);
  const near = new Series([2 ** 550, 2 ** 550 + 2 ** 498]);
  assert.equal(near.cov(near), 2 ** 995);
  const subnormal = new Series([-(2 ** -538), 2 ** -538]);
  assert.equal(
    subnormal.cov(new Series([-(2 ** -537), 2 ** -537])),
    Number.MIN_VALUE,
  );
  assert.equal(huge.cov(new Series([0, 0])), 0);
  assert.equal(huge.cov(new Series([0, Infinity])), null);
  assert.equal(huge.cov(new Series([null, null]), 0, 0), null);
  assert.equal(huge.cov(new Series([null, 0]), 0), 0);
});
test("value counts, tied ranks, stable sorting and duplicates", () => {
  assert.deepEqual(s.value_counts().values, [2, 1, 1]);
  assert.deepEqual(
    s.valueCounts({ dropna: false, normalize: true }).values,
    [0.4, 0.2, 0.2, 0.2],
  );
  assert.deepEqual(s.rank().values, [3.5, null, 2, 3.5, 1]);
  assert.deepEqual(s.rank({ method: "dense", pct: true }).values, [
    1,
    null,
    2 / 3,
    1,
    1 / 3,
  ]);
  assert.deepEqual(
    s.sort_values({ ascending: false, naPosition: "first" }).index,
    ["b", "a", "d", "c", "e"],
  );
  assert.deepEqual(s.drop_duplicates(false).values, [null, 2, 0]);
  assert.deepEqual(s.dropDuplicates("last").values, [null, 2, 4, 0]);
  assert.equal(s.nunique(false), 4);
  assert.deepEqual(
    new Series([0.5, 1.5, 2.5, -1.5]).round().values,
    [0, 2, 2, -2],
  );
});
test("rolling order statistics match stable per-window sorting", () => {
  const a = new Series(
    [null, -0, 0, false, 4, Infinity, true, 4, NaN, -Infinity, -1e308, 1e308],
    { name: "v", indexName: "day" },
  );
  for (const width of [1, 2, 5, 6, 19]) {
    for (const center of [false, true]) {
      for (const minPeriods of [0, 1, width]) {
        const w = a.rolling(width, { center, minPeriods });
        for (const q of [0, 0.25, 0.5, 0.9, 1]) {
          const actual = q === 0.5 ? w.median() : w.quantile(q);
          assert.deepEqual(
            actual,
            w.apply((s) => s.quantile(q)),
          );
        }
      }
    }
  }
  assert.deepEqual(
    a.expanding().median(),
    a.expanding().apply((s) => s.median()),
  );
  const b = new Series(["x", null, 8, 2]);
  assert.deepEqual(b.rolling(2).median().values, [null, null, null, 5]);
  assert.throws(() => b.rolling(1).median(), /numeric/);
  assert.throws(() => a.rolling(2).quantile(2), /Quantile/);
  assert.deepEqual(
    a.rolling(20).quantile(2).values,
    Array(a.length).fill(null),
  );
});
test("rolling and expanding windows use valid counts and sample variance", () => {
  const a = new Series([1, null, 3, 5]);
  assert.deepEqual(a.rolling(2).mean().values, [null, null, null, 4]);
  assert.deepEqual(a.rolling(2).count().values, [null, 1, 1, 2]);
  assert.deepEqual(
    a.rolling(3, { center: true, minPeriods: 1 }).median().values,
    [1, 2, 4, 4],
  );
  assert.deepEqual(a.expanding().sum().values, [1, 1, 4, 9]);
  assert.deepEqual(
    a.rolling(2, { minPeriods: 0 }).apply((x) => x.length).values,
    [1, 2, 2, 2],
  );
  assert.equal(new Series([13, 2, 4, 4, 4]).rolling(3).std().iat(-1), 0);
  assert.throws(() => a.rolling(0));
  assert.throws(() => a.rolling(3, { minPeriods: 4 }));
});
test("numeric coercion, unicode string operations, and UTC calendar access", () => {
  assert.deepEqual(
    toNumeric([" 4 ", "", "x", null], { errors: "coerce" }).values,
    [4, null, null, null],
  );
  assert.throws(() => toNumeric(["x"]));
  const text = new Series([" A🙂 ", "tea", null]);
  assert.deepEqual(text.str.strip().str.lower().values, ["a🙂", "tea", null]);
  assert.deepEqual(text.str.len().values, [4, 3, null]);
  assert.deepEqual(text.str.contains(/a/gi).values, [true, true, null]);
  assert.deepEqual(text.str.slice(1, 3).values, ["A🙂", "ea", null]);
  const dates = toDatetime([...dateRange("2024-02-28", 3), "bad"], {
    errors: "coerce",
  });
  assert.deepEqual(dates.dt.day.values, [28, 29, 1, null]);
  assert.deepEqual(dates.dt.dayofweek.values, [2, 3, 4, null]);
  assert.deepEqual(dates.dt.month.values, [2, 2, 3, null]);
  assert.equal(
    toDatetime(["2020-05-01T13:24:00+02:00"])
      .dt.floor("h")
      .iat(0)
      .toISOString(),
    "2020-05-01T11:00:00.000Z",
  );
});
test("windows recover after extreme values leave", () => {
  for (const v of [1e16, 1e20, Infinity, -Infinity]) {
    const window = new Series([v, 1, 2, 3]).rolling(2);
    assert.deepEqual(window.sum().values.slice(2), [3, 5]);
    assert.deepEqual(window.std().values.slice(2), [
      Math.SQRT1_2,
      Math.SQRT1_2,
    ]);
    assert.deepEqual(window.count().values, [null, 2, 2, 2]);
  }
});
test("exponential weights distinguish absolute and relative positions", () => {
  const s = new Series([1, null, 3, 5, null, null, 7]);
  assert.deepEqual(
    s.ewm({ span: 3, adjust: false, ignoreNA: true }).mean().values,
    [1, 1, 2, 3.5, 3.5, 3.5, 5.25],
  );
  assert.equal(s.ewm({ alpha: 0.5 }).mean().iat(2), 2.6);
  assert.equal(s.ewm({ com: 1, adjust: false }).mean().iat(2), 7 / 3);
  assert.equal(s.ewm({ halflife: 1, minPeriods: 2 }).mean().iat(1), null);
  assert.throws(() => s.ewm({ span: 1, com: 1 }));
  assert.throws(() => s.ewm({ alpha: 0 }));
});
test("Series container metadata and conversions preserve nullable values", () => {
  const a = s.rename("values");
  assert.equal(a.size, 5);
  assert.deepEqual(a.shape, [5]);
  assert.equal(a.head(0).empty, true);
  assert.deepEqual(JSON.parse(JSON.stringify(a)), a.toList());
  assert.ok(a.equals(s));
  assert.equal(a.name, "values");
  assert.deepEqual(
    a.apply((v) => v ?? 0).pipe((x) => x.pow(2)).values,
    [16, 0, 4, 16, 0],
  );
  assert.deepEqual(a.fillna(1).values, [4, 1, 2, 4, 0]);
  assert.deepEqual(a.notna().values, [true, false, true, true, true]);
  assert.deepEqual(a.duplicated().values, [false, false, false, true, false]);
  assert.deepEqual(a.sortIndex({ ascending: false }).index, [
    "e",
    "d",
    "c",
    "b",
    "a",
  ]);
  assert.deepEqual(a.nlargest(2).index, ["a", "d"]);
  assert.deepEqual(a.nsmallest(2).index, ["e", "c"]);
  assert.deepEqual(a.clip(1, 3).values, [3, null, 2, 3, 1]);
  assert.deepEqual(a.cummin().values, [4, null, 2, 2, 0]);
  assert.deepEqual(a.cummax().values, [4, null, 4, 4, 4]);
  assert.deepEqual(a.rolling(3, { minPeriods: 2 }).quantile(0.25).values, [
    null,
    null,
    2.5,
    2.5,
    1,
  ]);
});
test("comparisons, remainders, truth values and scalar keys", () => {
  assert.deepEqual(s.le(2).or(s.eq(4)).values, [true, false, true, true, true]);
  assert.deepEqual(s.ne(4).values, [false, true, true, false, true]);
  assert.deepEqual(new Series([-3, 2, 3]).mod(2).values, [1, 0, 1]);
  assert.deepEqual(new Series([-3, 2, 3]).mod(-2).values, [-1, 0, -1]);
  assert.deepEqual(s.astype("boolean").unique(), [true, null, false]);
  assert.equal(new Series([{}, []]).dtype, "object");
  assert.throws(() => new Series([{}]).unique(), /scalar/);
  assert.equal(new Series([1n, 2n]).dtype, "bigint");
  assert.equal(s.agg("any"), true);
  assert.equal(s.agg("all"), false);
  assert.equal(s.prod(), 0);
  assert.throws(() => s.agg("unknown"), /Unknown reduction/);
});
test("remainders preserve small values against large divisors", () => {
  assert.deepEqual(new Series([1, 2, 3]).mod(1e20).values, [1, 2, 3]);
  assert.deepEqual(new Series([-1, -2, -3]).mod(-1e20).values, [-1, -2, -3]);
  assert.deepEqual(new Series([1, null]).mod(0).values, [null, null]);
});

test("upper quantiles preserve small endpoint contributions", () => {
  const s = new Series([-(2 ** 54), 1]);
  const q = 1 - 2 ** -53;
  assert.equal(s.quantile(q), -1);
  assert.deepEqual(s.rolling(2).quantile(q).values, [null, -1]);
});

test("describe matches individual reductions with missing values", () => {
  for (const values of [[], [null, NaN], [4, null, 2, NaN, 1, 4]]) {
    const s = new Series(values);
    assert.deepEqual(s.describe().values, [
      s.count(),
      s.mean(),
      s.std(),
      s.min(),
      s.quantile(0.25),
      s.median(),
      s.quantile(0.75),
      s.max(),
    ]);
  }
});
