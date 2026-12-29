import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, readJSON, Series } from "pandas-typescript";

const wide = 9007199254740993n;

test("absolute changes preserve the full distance between signed values", () => {
  const changes = new DataFrame({ cents: [-wide, wide, 2, null, 3] })
    .diff()
    .abs()
    .get("cents");
  assert.deepEqual(changes.values, [null, 2n * wide, wide - 2n, null, null]);
  assert.equal(changes.rolling(2).max().iat(2), 2n * wide);
  assert.deepEqual(new Series([-0, -1.5, -wide, null, 0n]).abs().values, [
    0, 1.5, wide, null, 0n,
  ]);
});

test("rolling highs and drawdowns keep exact cents from a running balance", () => {
  const ledger = readJSON(
    '[{"cents":9007199254740993},{"cents":-1},{"cents":2},{"cents":-3}]',
  );
  const balance = ledger.get("cents").cumsum();
  const high = balance.rolling(2, { minPeriods: 1 }).max();
  assert.deepEqual(high.values, [wide, wide, wide + 1n, wide + 1n]);
  assert.deepEqual(high.sub(balance).values, [0n, 1n, 0n, 3n]);
  assert.deepEqual(balance.cummax().values, high.values);
  assert.deepEqual(balance.cummin().values, [
    wide,
    wide - 1n,
    wide - 1n,
    wide - 2n,
  ]);
});

test("mixed extrema preserve the first winning type and the source labels", () => {
  const values = [5n, 5, null, 4.5, 2 ** 53, wide, -wide, -Infinity];
  const options = {
    name: "value",
    index: ["a", "b", "c", "c", "d", "e", "f", "g"],
    indexName: "event",
  };
  const s = new Series(values, options);
  for (const op of ["min", "max"]) {
    const running = s["cum" + op]();
    assert.deepEqual(
      running.values,
      values.map((v, i) => (v === null ? null : s.head(i + 1)[op]())),
    );
    const expanding = s.expanding()[op]();
    assert.deepEqual(
      expanding.values,
      values.map((_, i) =>
        s
          .head(i + 1)
          .replace(-Infinity, null)
          [op](),
      ),
    );
    for (const result of [running, expanding]) {
      assert.equal(result.name, options.name);
      assert.equal(result.indexName, options.indexName);
      assert.deepEqual(result.index, options.index);
    }
  }
  assert.deepEqual(s.values, values);
});

test("centered and trailing windows match a fresh reduction through each eviction", () => {
  const data = [
    null,
    1,
    1n,
    wide,
    wide - 1n,
    null,
    null,
    null,
    -wide,
    -wide + 1n,
    0.5,
    4n,
    4,
    5n,
    6n,
    7n,
    8n,
    9n,
    10n,
    11n,
    12n,
    13n,
  ];
  const frame = new DataFrame({ data });
  for (const width of [1, 2, 3, 4, 7, 31]) {
    for (const center of [false, true]) {
      for (const minPeriods of [0, 1, width]) {
        const window = frame.rolling(width, { center, minPeriods });
        for (const op of ["min", "max"]) {
          const expected = data.map((_, i) => {
            const end = i + 1 + (center ? Math.floor((width - 1) / 2) : 0);
            const s = new Series(data.slice(Math.max(end - width, 0), end));
            return s.count() < minPeriods ? null : s[op]();
          });
          assert.deepEqual(window[op]().raw("data"), expected);
        }
      }
    }
  }
  assert.deepEqual(new Series([]).expanding().max().values, []);
  assert.deepEqual(new Series([true, false]).rolling(2).min().values, [
    null,
    0,
  ]);
  assert.throws(() => new Series([1n, "2"]).rolling(2).min(), /numeric/);
});
