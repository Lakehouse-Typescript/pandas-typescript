import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  DataFrame,
  aggregateBatches,
  Series,
  concat,
  factorize,
  getDummies,
  crosstab,
} from "pandas-typescript";
import assert from "node:assert/strict";
let seed = 72541;
function rand(n) {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return seed % n;
}
function sample(n, values) {
  return Array.from({ length: n }, () => values[rand(values.length)]);
}
const keys = ["z", "a", null, "b", "w"];
const cases = Array.from({ length: Number(process.env.CASES ?? 40) }, () => {
  const n = 5 + rand(18),
    m = 2 + rand(12);
  return {
    data: {
      k: sample(n, keys),
      x: sample(n, [-9, -4, -1, 0, 1, 3, 6, 15, null, null, 2]),
      y: sample(n, [2, 1, 3, null, 4]),
    },
    right: { k: sample(m, keys), x: sample(m, [5, 10, 0, -3, null]) },
  };
});
const run = spawnSync(
  process.env.PYTHON ?? "python3",
  [fileURLToPath(new URL("oracle.py", import.meta.url))],
  {
    input: JSON.stringify(cases),
    encoding: "utf8",
    maxBuffer: 128 * 1024 * 1024,
  },
);
if (run.error) throw run.error;
if (run.status !== 0) throw Error(run.stderr);
const { version, results } = JSON.parse(run.stdout);
function normalize(value) {
  if (value instanceof Series)
    return { index: value.index, values: value.values };
  if (value instanceof DataFrame)
    return { columns: value.columns, index: value.index, values: value.values };
  return value;
}
function compare(a, b, path) {
  if (a === b) return;
  if (
    typeof a === "number" &&
    typeof b === "number" &&
    Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b))
  )
    return;
  if (a && b && typeof a === "object" && typeof b === "object") {
    assert.deepEqual(Object.keys(a), Object.keys(b), path);
    for (const k of Object.keys(a)) compare(a[k], b[k], path + "." + k);
    return;
  }
  assert.deepEqual(a, b, path);
}
let count = 0;
const errors = new Map();
for (const [i, { data, right }] of cases.entries()) {
  const df = new DataFrame(data),
    r = new DataFrame(right),
    s = df.get("x"),
    t = df.get("y");
  const a = new Series(data.x, { index: data.k }),
    b = new Series(right.x, { index: right.k });
  const checked = new Set();
  function check(name, value) {
    checked.add(name);
    count++;
    try {
      compare(normalize(value), results[i][name], name);
    } catch (error) {
      if (!errors.has(name))
        errors.set(name, {
          i,
          message: error.message,
          actual: normalize(value),
          expected: results[i][name],
        });
    }
  }
  const { codes, uniques } = factorize(data.k, { sort: true });
  check("factorize", [codes, uniques]);
  check("dummies", getDummies(df, { columns: "k" }));
  check("crosstab", crosstab(df.get("k"), t, { normalize: "index" }));
  const dates = data.x.map((x) =>
    x === null ? null : new Date(1709164800000 + (x + 10) * 60000),
  );
  const bins = new DataFrame({ y: data.y }, { index: dates }).resample("5min");
  if (dates.some(Boolean))
    for (const op of [
      "sum",
      "mean",
      "count",
      "first",
      "last",
      "min",
      "max",
      "median",
    ]) {
      const output = normalize(bins[op]());
      check("resample" + op, { ...output, index: output.index.map(Number) });
    }
  for (const adjust of [true, false])
    for (const ignoreNA of [true, false])
      check(
        "ewm" + Number(adjust) + Number(ignoreNA),
        s.ewm({ alpha: 0.35, adjust, ignoreNA, minPeriods: 2 }).mean(),
      );
  const lhs = df.setIndex("k"),
    rhs = r.setIndex("k");
  const events = df.assign({ time: data.k.map((_, j) => Math.floor(j / 2)) });
  const changes = r.assign({
    time: right.k.map((_, j) => Math.floor(j / 3) * 2),
  });
  for (const direction of ["backward", "forward", "nearest"]) {
    for (const allowExactMatches of [false, true]) {
      for (const tolerance of [undefined, 1]) {
        check(
          "asof" + direction + Number(allowExactMatches) + (tolerance ?? "any"),
          events.mergeAsOf(changes, {
            on: "time",
            by: "k",
            direction,
            allowExactMatches,
            tolerance,
          }),
        );
      }
    }
  }
  for (const how of ["inner", "left", "right", "outer"])
    check("indexJoin" + how, lhs.join(rhs, { how, rsuffix: "_r" }));
  check("frameAdd", lhs.add(rhs));
  check("frameMul", lhs.mul(new Series([2, 3], { index: ["x", "y"] })));
  check("transpose", df.T);
  check(
    "explode",
    new DataFrame({
      k: data.k,
      x: data.x.map((x, j) => (x === null ? [] : [x, data.y[j]])),
    }).explode("x"),
  );
  check("add", a.add(b));
  check("subtract", a.sub(b));
  check("corr", s.corr(t));
  check("cov", s.cov(t));
  check("describe", s.describe());
  check(
    "quantiles",
    ["linear", "midpoint", "nearest", "higher", "lower"].flatMap((mode) =>
      [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1].map((q) => s.quantile(q, mode)),
    ),
  );
  check("counts", s.valueCounts({ dropna: false }));
  for (const op of [
    "cumsum",
    "cummax",
    "cummin",
    "cumprod",
    "diff",
    "ffill",
    "bfill",
    "interpolate",
  ])
    check(op, s[op]());
  for (const method of ["average", "min", "max", "first", "dense"])
    check("rank" + method, s.rank({ method, pct: true, ascending: false }));
  const numeric = df.select(["x", "y"]);
  for (const [width, minPeriods, center] of [
    [1, 1, false],
    [2, 0, true],
    [3, 2, false],
    [4, 1, true],
    [7, 4, true],
    [0, 1, false],
  ]) {
    const w = width ? s.rolling(width, { minPeriods, center }) : s.expanding();
    const prefix = width ? "rolling" + width : "expanding";
    for (const op of [
      "sum",
      "count",
      "mean",
      "min",
      "max",
      "var",
      "std",
      "median",
    ]) {
      check(prefix + op, w[op]());
    }
    check(prefix + "p95", w.quantile(0.95));
    const frame = width
      ? numeric.rolling(width, { minPeriods, center })
      : numeric.expanding(2);
    check(prefix + "FrameVar", frame.var(0));
    check(prefix + "FrameStd", frame.std(0));
    check(prefix + "FrameP95", frame.quantile(0.95));
  }
  for (const keep of ["first", "last", false])
    check("dups" + keep, df.dropDuplicates(["k", "y"], keep));
  check("sort", df.sortValues(["k", "x"], { ascending: [true, false] }));
  for (const op of ["nlargest", "nsmallest"]) {
    check("series" + op, s[op](3));
    check("frame" + op, df[op](3, ["x", "y"]));
  }
  check("dropna", df.dropna({ subset: ["x", "y"], how: "all" }));
  check("melt", df.melt({ idVars: "k", ignoreIndex: false }));
  for (const dropna of [true, false])
    for (const sort of [true, false]) {
      const g = df.groupBy("k", { dropna, sort }),
        suffix = String(+dropna) + Number(sort);
      check(
        "group" + suffix,
        g
          .agg({
            total: { column: "x", agg: "sum" },
            avg: { column: "y", agg: "mean" },
            med: { column: "x", agg: "median" },
            distinct: { column: "y", agg: "nunique" },
            first: { column: "x", agg: "first" },
            last: { column: "y", agg: "last" },
          })
          .resetIndex(),
      );
      check("transform" + suffix, g.transform("x", "mean"));
      check(
        "transformSorted" + suffix,
        g.transform("x", (group) => group.sortValues().cumsum()),
      );
      check("cumcount" + suffix, g.cumcount());
      check(
        "multi" + suffix,
        df.groupBy(["k", "y"], { dropna, sort }).sum().resetIndex(),
      );
      check(
        "multi" + suffix,
        await aggregateBatches(
          [{ rowCount: data.k.length, columns: data }],
          ["k", "y"],
          { x: "sum" },
          { dropna, sort, batchRows: 3, asIndex: false },
        ),
      );
    }
  for (const how of [
    "inner",
    "left",
    "right",
    "outer",
    "cross",
    "left_anti",
    "right_anti",
  ])
    check(
      "join" + how,
      df.merge(r, {
        how,
        on: how === "cross" ? undefined : "k",
        indicator: true,
      }),
    );
  for (const how of ["left_anti", "right_anti"]) {
    check(
      "sorted" + how,
      df.merge(r, { how, on: "k", sort: true, indicator: true }),
    );
  }
  check("concat", concat([df, r]));
  check(
    "pivot",
    df.pivotTable({
      index: "k",
      columns: "y",
      values: "x",
      aggfunc: "sum",
      fillValue: 0,
    }),
  );
  assert.deepEqual([...checked].sort(), Object.keys(results[i]).sort());
}
console.log(
  `pandas ${version}: ${count} comparisons across ${cases.length} datasets, ${errors.size} operations with differences`,
);
for (const [name, error] of errors)
  console.error(name, JSON.stringify(error).slice(0, 800));
if (errors.size) process.exitCode = 1;
