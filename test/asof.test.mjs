import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, merge_asof, mergeAsOf } from "pandas-typescript";

const obs = new DataFrame(
  { t: [0, 2, 2, 4, 6, 7], shop: ["A", "A", "B", "A", "A", "C"] },
  { index: [0, 1, 1, 1, 2, 2] },
);
const rates = new DataFrame({
  t: [1, 2, 2, 2, 6],
  shop: ["A", "A", "B", "A", "A"],
  price: [10, 20, 30, 40, 60],
});

test("interleaved keys, exact ties and unmatched observations follow pandas order", () => {
  assert.equal(mergeAsOf, merge_asof);
  for (const [direction, exact, prices] of [
    ["backward", true, [null, 40, 30, 40, 60, null]],
    ["forward", true, [10, 20, 30, 60, 60, null]],
    ["nearest", true, [10, 40, 30, 40, 60, null]],
    ["backward", false, [null, 10, null, 40, 40, null]],
    ["forward", false, [10, 60, null, 60, null, null]],
    ["nearest", false, [10, 10, null, 40, 40, null]],
  ]) {
    const result = mergeAsOf(obs, rates, {
      on: "t",
      by: "shop",
      direction,
      allowExactMatches: exact,
    });
    assert.deepEqual(result.columns, ["t", "shop", "price"]);
    assert.deepEqual(result.index, [0, 1, 2, 3, 4, 5]);
    assert.deepEqual(result.raw("price"), prices);
    assert.deepEqual(result.select(obs.columns).values, obs.values);
  }
});

test("inclusive tolerances preserve exact bigint distances, signed keys and dates", () => {
  for (const time of [
    (x) => 2n ** 100n + BigInt(x),
    (x) => new Date(x - 2),
    (x) => x - 2,
  ]) {
    const events = new DataFrame({ at: [1, 2, 3, 4, 5, 6].map(time) });
    const prices = new DataFrame({ since: [2, 5].map(time), amount: [10, 20] });
    const opts = {
      leftOn: "at",
      rightOn: "since",
      tolerance: typeof time(1) === "bigint" ? 1n : 1,
    };
    const asof = events.mergeAsOf(prices, opts);
    assert.deepEqual(asof.raw("amount"), [null, 10, 10, null, 20, 20]);
    assert.deepEqual(asof.raw("since"), [
      null,
      time(2),
      time(2),
      null,
      time(5),
      time(5),
    ]);
    assert.deepEqual(
      events.mergeAsOf(prices, { ...opts, direction: "nearest" }).raw("amount"),
      [10, 10, 10, 20, 20, 20],
    );
    assert.deepEqual(
      events.mergeAsOf(prices, { ...opts, tolerance: 0 }).raw("amount"),
      [null, 10, null, null, 20, null],
    );
  }
});

test("composite group names, typed keys, nulls and overlapping values stay separate", () => {
  const left = new DataFrame({
    team: ["a", "a", "a", "a|b", "a"],
    id: [1, "1", 1n, "c", "b|c"],
    at: [5, 5, 5, 5, 5],
    x: [1, 2, 3, 4, 5],
  });
  const right = new DataFrame({
    team: ["a", "a", "a", "a", "a|b"],
    account: [1n, "1", 1, "b|c", "c"],
    at: [1, 2, 3, 4, 5],
    x: [30, 20, 10, 50, 40],
  });
  const options = {
    on: "at",
    leftBy: ["team", "id"],
    rightBy: ["team", "account"],
    suffixes: ["", "_price"],
  };
  const result = left.mergeAsOf(right, options);
  assert.deepEqual(result.columns, [
    "team",
    "id",
    "at",
    "x",
    "account",
    "x_price",
  ]);
  assert.deepEqual(result.raw("x_price"), [10, 20, 30, 40, 50]);
  const a = new DataFrame({ t: [1], key: [null] });
  assert.deepEqual(
    a.mergeAsOf(new DataFrame({ t: [1], key: [null], data: [3] }), {
      on: "t",
      by: "key",
    }).values,
    [[1, null, 3]],
  );
  assert.throws(
    () => left.mergeAsOf(right, { ...options, suffixes: ["", ""] }),
    /unique/,
  );
});

test("index matches preserve left labels and names even for repeated observations", () => {
  const a = new DataFrame(
    { t: [1, 3, 3], x: [1, 2, 3] },
    { index: [1, 3, 3], indexName: "time" },
  );
  const b = new DataFrame({ t: [2, 4], y: [20, 40] }, { index: [2, 4] });
  for (const options of [
    { leftIndex: true, rightIndex: true },
    { leftIndex: true, rightOn: "t" },
    { leftOn: "t", rightIndex: true },
  ]) {
    const result = a.mergeAsOf(b, options);
    assert.deepEqual(result.index, a.index);
    assert.deepEqual(result.indexNames, ["time"]);
    assert.deepEqual(result.raw("y"), [null, 20, 20]);
    assert.deepEqual(result.raw("t_y"), [null, 2, 2]);
    if (options.leftIndex !== options.rightIndex)
      assert.deepEqual(result.raw("t"), [1, 3, 3]);
  }
});

test("fully matched index joins retain the right timestamps, including repeated matches", () => {
  for (const time of [Number, BigInt, (t) => new Date(t)]) {
    const index = [2, 3, 5].map(time);
    const quotes = new DataFrame({
      t: [1, 4, 6].map(time),
      shop: ["a", "a", "a"],
      price: [10, 40, 60],
    });
    for (const by of [undefined, "shop"]) {
      const orders = new DataFrame(
        { shop: ["a", "a", "a"] },
        { index, indexName: by && "t" },
      );
      const keys = { leftIndex: true, rightOn: "t", by };
      const result = orders.mergeAsOf(quotes, keys);
      assert.deepEqual(result.index, index);
      assert.deepEqual(result.raw("t"), [1, 1, 4].map(time));
      assert.deepEqual(result.raw("price"), [10, 10, 40]);
      assert.deepEqual(
        orders.mergeAsOf(quotes, { ...keys, direction: "forward" }).raw("t"),
        [4, 4, 6].map(time),
      );
      // One unmatched row makes pandas use the left key for this column.
      const limited = orders.mergeAsOf(quotes, { ...keys, tolerance: 1 });
      assert.deepEqual(limited.raw("t"), index);
      assert.deepEqual(limited.raw("price"), [10, null, 40]);
    }
  }
});

test("a mixed index and column join exposes the observation time alongside grouped matches", () => {
  const x = { x: [10, 20, 30], shop: [1, 1, 1] };
  const index = [0, 5, 7];
  const right = new DataFrame({
    shop: [1, 1, 1],
    t: [1, 3, 5],
    y: [100, 200, 300],
  });
  const left = new DataFrame(x, { index });
  const keys = { leftIndex: true, rightOn: "t" };
  const ungrouped = left.mergeAsOf(right, keys);
  assert.deepEqual(ungrouped.raw("t"), index);
  assert.deepEqual(ungrouped.raw("y"), [null, 300, 300]);
  const opts = { ...keys, by: "shop" };
  const grouped = left.mergeAsOf(right, opts);
  assert.deepEqual(grouped.columns, ["x", "key_1", "shop", "t", "y"]);
  assert.deepEqual(grouped.raw("key_1"), index);
  assert.deepEqual(grouped.raw("t"), [null, 5, 5]);
  const named = new DataFrame(x, { index, indexName: "t" });
  assert.deepEqual(named.mergeAsOf(right, opts).raw("t"), index);
  const dated = new DataFrame(x, { index, indexName: "when" });
  assert.deepEqual(dated.mergeAsOf(right, opts).raw("t"), [null, 5, 5]);
  const repeated = new DataFrame({ ...x, t: index }, { index, indexName: "t" });
  assert.deepEqual(repeated.mergeAsOf(right, opts).columns, [
    "x",
    "shop",
    "t_x",
    "t_y",
    "y",
  ]);
});

test("empty inputs preserve schema and fractional keys compare at the requested distance", () => {
  const a = new DataFrame({ t: [0.25, 0.5, 0.75] });
  const b = new DataFrame({ t: [0.5], x: [4] });
  assert.deepEqual(a.mergeAsOf(b, { on: "t", tolerance: 0.25 }).raw("x"), [
    null,
    4,
    4,
  ]);
  assert.deepEqual(a.mergeAsOf(b.head(0), { on: "t" }).raw("x"), [
    null,
    null,
    null,
  ]);
  const empty = a.head(0).mergeAsOf(b, { on: "t" });
  assert.deepEqual(empty.columns, ["t", "x"]);
  assert.deepEqual(empty.values, []);
});

test("invalid options and trailing invalid keys fail before returning a result", () => {
  for (const options of [
    {},
    { on: "t", leftOn: "t" },
    { leftOn: "t" },
    { leftOn: "t", rightOn: "t", leftIndex: true },
    { on: "t", by: "shop", rightBy: "shop" },
    { on: "t", leftBy: "shop" },
    { on: "t", leftBy: "shop", rightBy: [] },
    { on: "t", by: "missing" },
    { on: "t", by: [] },
    { on: "t", by: null },
    { on: "t", leftBy: [], rightBy: [] },
    { on: "t", suffixes: ["_x"] },
    { on: "t", suffixes: "ab" },
    { on: "t", suffixes: [null, false] },
    { on: "t", by: "t" },
    { on: "t", direction: "previous" },
    { on: "t", allowExactMatches: 1 },
    ...[-1, -1n, NaN, Infinity, "2", 1n].map((tolerance) => ({
      on: "t",
      tolerance,
    })),
  ])
    assert.throws(() => obs.mergeAsOf(rates, options));
  const a = new DataFrame({ t: [1] });
  for (const t of [
    [2, 5, 4],
    [1, null],
    [NaN],
    [Infinity],
    ["1"],
    [new Date(NaN)],
    [1, 2n],
    [1n],
    [new Date(1)],
  ]) {
    const b = new DataFrame({ t });
    assert.throws(() => a.mergeAsOf(b, { on: "t" }));
    assert.throws(() => b.mergeAsOf(a, { on: "t" }));
  }
});

test("large integer distances preserve nearest order and inclusive date tolerance", () => {
  const events = new DataFrame({ t: [-1, 0, 1] });
  const samples = new DataFrame({ t: [-1e16, 1e16], v: [7, 8] });
  assert.deepEqual(
    events.mergeAsOf(samples, { on: "t", direction: "nearest" }).raw("v"),
    [7, 7, 8],
  );

  const dates = new DataFrame({ t: [new Date(5e15), new Date(5e15 + 1)] });
  const past = new DataFrame({ t: [new Date(-5e15)], v: [7] });
  assert.deepEqual(
    dates.mergeAsOf(past, { on: "t", tolerance: 1e16 }).raw("v"),
    [7, null],
  );
});
