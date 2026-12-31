import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, Series } from "pandas-typescript";

test("medians preserve cancellation, subnormal midpoints and finite large values", () => {
  const tiny = Number.MIN_VALUE;
  for (const [a, b, expected] of [
    [-1e16, 1e16 + 2, 1],
    [tiny, 2 * tiny, 2 * tiny],
    [1e308, 1.5e308, 1.25e308],
  ]) {
    for (const sign of [-1, 1]) {
      const x = [sign * a, sign * b];
      const s = new Series(x);
      const answer = sign * expected;
      assert.equal(s.median(), answer);
      assert.equal(s.quantile(0.5), answer);
      assert.equal(s.quantile(0.1, "midpoint"), answer);
      assert.equal(s.expanding().median().iat(1), answer);
      assert.equal(s.rolling(2).quantile(0.5).iat(1), answer);
      assert.equal(new DataFrame({ x }).rolling(2).median().at(1, "x"), answer);
    }
  }
});

test("quantiles match a stable sort through repeated evictions and empty windows", () => {
  const values = [null, -0, 0, true, false, 2, -3, 2, Infinity, -Infinity, 4];
  let seed = 113;
  const s = new Series(
    Array.from({ length: 120 }, (_, i) => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return i >= 40 && i < 75 ? null : values[seed % values.length];
    }),
    { name: "v", indexName: "row" },
  );
  for (const width of [16, 31, 180]) {
    for (const center of [false, true]) {
      const minPeriods = center ? 3 : 0;
      const window = s.rolling(width, { center, minPeriods });
      for (const q of [0, 0.1, 0.5, 0.95, 1]) {
        assert.deepEqual(
          window.quantile(q),
          window.apply((part) => part.quantile(q)),
        );
      }
    }
  }
});

test("large windows track both increasing and decreasing ranks", () => {
  const rows = Array.from({ length: 12000 }, (_, i) => i);
  const width = 4096;
  assert.deepEqual(
    new Series(rows).expanding().quantile(0.75).values,
    rows.map((i) => 0.75 * i),
  );
  assert.deepEqual(
    new Series(rows.toReversed()).rolling(width).median().values,
    rows.map((i) =>
      i + 1 < width ? null : rows.length - 1 - i + (width - 1) / 2,
    ),
  );
});
