import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, readJSON, Series } from "pandas-typescript";

const wide = 9007199254740993n;

test("JSON whole numbers aggregate exactly per group and keep their input types", () => {
  const orders = readJSON(`[
    {"region":"EU","amount":9007199254740993},
    {"region":"US","amount":5},
    {"region":"EU","amount":2},
    {"region":"EU","amount":null}
  ]`);
  const amount = orders.get("amount");
  assert.equal(amount.sum(), wide + 7n);
  assert.equal(amount.prod(), wide * 10n);
  assert.equal(amount.sum({ skipna: false }), null);
  assert.equal(amount.prod({ minCount: 4 }), null);
  assert.deepEqual(orders.select(["amount"]).sum().values, [wide + 7n]);
  const groups = orders.groupBy("region");
  assert.deepEqual(groups.agg({ amount: ["sum", "prod"] }).values, [
    [wide + 2n, wide * 2n],
    [5, 5],
  ]);
  assert.deepEqual(groups.transform("amount", "sum").values, [
    wide + 2n,
    5,
    wide + 2n,
    wide + 2n,
  ]);
  assert.equal(amount.dtype, "object");
  assert.deepEqual(amount.values, [wide, 5, 2, null]);
});

test("running totals choose bigint before the first unsafe intermediate result", () => {
  const max = Number.MAX_SAFE_INTEGER;
  const s = new Series([max, 2, null, -wide, 0], {
    index: ["a", "b", "c", "d", "e"],
    indexName: "day",
    name: "amount",
  });
  const m = BigInt(max);
  const sum = s.cumsum(),
    product = s.cumprod();
  assert.deepEqual(sum.values, [m, wide, null, 0n, 0n]);
  assert.deepEqual(product.values, [m, 2n * m, null, -2n * m * wide, 0n]);
  for (const result of [sum, product]) {
    assert.deepEqual(result.index, s.index);
    assert.equal(result.indexName, s.indexName);
    assert.equal(result.name, s.name);
  }
  assert.deepEqual(s.toFrame().cumsum().get("amount").values, sum.values);
  assert.deepEqual(new Series([wide, -1n]).cumsum().values, [wide, wide - 1n]);
});

test("sliding and expanding totals retain exact values across window boundaries", () => {
  const data = [null, 1, wide, 2, -wide, null, 5, 9];
  const values = new Series(data);
  for (const width of [1, 2, 3, 8, 11]) {
    for (const center of [false, true]) {
      for (const minPeriods of [0, 1, width]) {
        const expected = data.map((_, i) => {
          const end = i + 1 + (center ? Math.floor((width - 1) / 2) : 0);
          const window = data
            .slice(Math.max(end - width, 0), end)
            .filter((v) => v !== null);
          return window.length < minPeriods
            ? null
            : window.reduce((a, b) => a + BigInt(b), 0n);
        });
        assert.deepEqual(
          values.rolling(width, { center, minPeriods }).sum().values,
          expected,
        );
      }
    }
  }
  assert.deepEqual(values.expanding().sum().values, [
    null,
    1n,
    wide + 1n,
    wide + 3n,
    3n,
    3n,
    8n,
    17n,
  ]);
  const df = new DataFrame({ data });
  assert.deepEqual(
    df.rolling(2).sum().get("data").values,
    values.rolling(2).sum().values,
  );
});

test("bigint reductions enforce exact inputs in both orders", () => {
  for (const invalid of [1.25, 2 ** 53, Infinity, -Infinity, true, "2"]) {
    for (const pair of [
      [wide, invalid],
      [invalid, wide],
    ]) {
      const s = new Series(pair);
      for (const operation of ["sum", "prod", "cumsum", "cumprod"])
        assert.throws(() => s[operation](), /safe integer/);
      assert.throws(() => s.rolling(2).sum(), /safe integer/);
    }
  }
  assert.equal(new Series([1e16, 1, -1e16]).sum(), 1);
  assert.equal(new Series([false, true, true]).sum(), 2);
  assert.equal(new Series([null]).prod(), 1);
});
