import assert from "node:assert/strict";
import test from "node:test";
import { aggregateBatches, DataFrame, Series } from "pandas-typescript";

const tiny = Number.MIN_VALUE;
const max = Number.MAX_VALUE;
const cases = [
  [[1e16, 1, -1e16], 1, 1 / 3],
  [[1e100, 1e30, 1, -1e30, -1e100], 1, 0.2],
  [[0.1, 0.2, -1e-100, 2 ** 50, -(2 ** 50)], 0.3, 0.060000000000000005],
  [[max, max, -max], max, max / 3],
  [[max, max, tiny, -max, -max], tiny, 0],
  [[max, max], Infinity, max],
  [[1, 2 ** -53, tiny], 1 + Number.EPSILON, 0.33333333333333337],
  [[1, 2 ** -53, 0], 1, 0.33333333333333337],
  [[1e16, 1, 4], 10000000000000004, 3333333333333335],
];

test("sums and means round after cancellation and division, in either order", () => {
  for (const [values, sum, mean] of cases) {
    for (const sign of [1, -1]) {
      for (const order of [values, values.toReversed()]) {
        const x = order.map((v) => sign * v);
        x.splice(1, 0, null);
        const s = new Series(x);
        assert.equal(s.sum(), sign * sum);
        assert.equal(s.mean(), sign * mean);
        assert.equal(s.cumsum().iat(-1), sign * sum);
        assert.equal(s.expanding().sum().iat(-1), sign * sum);
        assert.equal(s.expanding().mean().iat(-1), sign * mean);
        assert.deepEqual(
          new DataFrame({ x, k: x.map(() => 1) })
            .groupBy("k")
            .agg({ x: ["sum", "mean"] }).values,
          [[sign * sum, sign * mean]],
        );
      }
    }
  }
});

test("each window retains the low bits after large rows leave", () => {
  const x = [
    max,
    max,
    tiny,
    -max,
    -max,
    1e30,
    1,
    -1e30,
    null,
    2,
    null,
    null,
    null,
    4,
  ];
  const s = new Series(x);
  for (const center of [false, true]) {
    for (const width of [1, 3, 4, 5, 8]) {
      for (const op of ["sum", "mean"]) {
        assert.deepEqual(
          s.rolling(width, { center, minPeriods: 0 })[op]().values,
          x.map((_, i) => {
            const end = i + 1 + (center ? Math.floor((width - 1) / 2) : 0);
            return new Series(x.slice(Math.max(end - width, 0), end))[op]();
          }),
        );
      }
    }
  }
});

test("non-finite observations keep their distinct reduction and window semantics", () => {
  const s = new Series([2, Infinity, null, 1, -Infinity, 4]);
  assert.equal(s.sum(), null);
  assert.equal(s.mean(), null);
  assert.deepEqual(s.cumsum().values, [
    2,
    Infinity,
    null,
    Infinity,
    null,
    null,
  ]);
  assert.deepEqual(
    s.rolling(2, { minPeriods: 0 }).sum().values,
    [2, 2, 0, 1, 1, 4],
  );
});

test("exponential means stay finite and keep decaying after large inputs", () => {
  for (const scale of [2 ** 1023, -(2 ** 1023)]) {
    // The numerator overflows even though the weighted mean fits. The
    // repeated observations must still accumulate weight before the gap.
    const values = [1.75, 1.75, null, 1.5, -1.75, 0];
    const scaled = new Series(
      values.map((x) => (x === null ? null : x * scale)),
    );
    for (const adjust of [true, false]) {
      for (const ignoreNA of [true, false]) {
        const options = { alpha: 0.25, adjust, ignoreNA, minPeriods: 2 };
        const expected = new Series(values).ewm(options).mean();
        assert.deepEqual(
          scaled.ewm(options).mean().values,
          expected.values.map((x) => (x === null ? null : x * scale)),
        );
      }
    }
  }
});

test("exponential means preserve constants and round tiny inputs after weighting", () => {
  for (const adjust of [true, false]) {
    const options = { alpha: 0.5, adjust };
    for (const x of [max, -max, tiny, -tiny]) {
      const s = new Series([x, x, x]);
      assert.deepEqual(s.ewm(options).mean().values, s.values);
    }
    assert.equal(
      new Series([tiny, 2 * tiny]).ewm(options).mean().iat(1),
      2 * tiny,
    );
  }
});

test("exponential means stay between adjacent observations", () => {
  const high = 1 + Number.EPSILON;
  const s = new Series([1, high]);
  assert.equal(s.ewm({ alpha: 0.668 }).mean().iat(1), high);
});

test("group totals survive one-row batches and SQLite eviction", async () => {
  const [major, minor] = process.versions.node.split(".").map(Number);
  const sqlite =
    major >= 24 ||
    (major === 23 && minor >= 5) ||
    (major === 22 && minor >= 13);
  const modes = [{}];
  if (sqlite) {
    const { sqliteSpill } = await import("pandas-typescript/node");
    modes.push({ maxGroups: 1, spill: sqliteSpill() });
  }
  for (const [x, sum, mean] of cases) {
    const input = x.map((v) => ({
      rowCount: 2,
      columns: { k: [1, 2], x: [v, null] },
    }));
    for (const mode of modes) {
      const result = await aggregateBatches(
        input,
        "k",
        { x: ["sum", "mean"] },
        { batchRows: 1, ...mode },
      );
      assert.deepEqual(result.values, [
        [sum, mean],
        [0, null],
      ]);
    }
  }
});
