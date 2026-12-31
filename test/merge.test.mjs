import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, merge } from "pandas-typescript";

test("unknown validation modes never silently allow duplicate prices", () => {
  const orders = new DataFrame({ sku: ["a", "b", "b"], units: [5, 10, 20] });
  const prices = new DataFrame({ sku: ["a", "b", "b"], price: [5, 10, 20] });
  for (const validate of ["many-to-one", "m:2", "", false, 1, ["m:1"]]) {
    assert.throws(
      () => orders.merge(prices, { on: "sku", validate }),
      /validate/,
    );
    assert.throws(
      () => merge(orders.head(0), prices, { how: "cross", validate }),
      /validate/,
    );
  }
  for (const validate of [undefined, "m:m", "many_to_many"]) {
    assert.equal(orders.merge(prices, { on: "sku", validate }).length, 5);
  }
});

test("merge validates both complete inputs before matching rows", () => {
  const unique = new DataFrame({ k: [null, 1, 1n, "1", new Date(1)] });
  const duplicate = new DataFrame({ k: [new Date(2), new Date(2)] });
  const missing = new DataFrame({ k: [null, NaN] });
  for (const validate of ["1:1", "one_to_one", "1:m", "one_to_many"]) {
    const opts = { on: "k", validate };
    assert.throws(() => duplicate.merge(unique, opts), /Left keys/);
    assert.throws(() => missing.merge(unique.head(0), opts), /Left keys/);
    assert.deepEqual(unique.merge(unique, opts).values, unique.values);
  }
  for (const validate of ["1:1", "one_to_one", "m:1", "many_to_one"]) {
    const opts = { on: "k", validate };
    assert.throws(() => unique.merge(duplicate, opts), /Right keys/);
    assert.throws(() => unique.head(0).merge(missing, opts), /Right keys/);
    assert.deepEqual(unique.merge(unique, opts).values, unique.values);
  }
});

test("a unique lookup keeps row zero, repeated probes and unmatched rows", () => {
  const orders = new DataFrame({ k: ["x", "z", "x", "y"], n: [1, 2, 3, 4] });
  const prices = new DataFrame({ k: ["x", "y"], p: [10, 20] });
  const forward = orders.merge(prices, {
    how: "left",
    on: "k",
    validate: "m:1",
    indicator: true,
  });
  assert.deepEqual(forward.raw("p"), [10, null, 10, 20]);
  assert.deepEqual(forward.raw("_merge"), [
    "both",
    "left_only",
    "both",
    "both",
  ]);
  const reverse = prices.merge(orders, {
    how: "right",
    on: "k",
    validate: "1:m",
  });
  assert.deepEqual(reverse.raw("p"), forward.raw("p"));
  assert.deepEqual(reverse.raw("n"), orders.raw("n"));
});

test("sorted anti joins retain positions from the sorted, expanded join", () => {
  const a = new DataFrame({ k: ["c", "a", "b", "b", "z"] });
  const b = new DataFrame({ k: ["d", "b", "b"] });
  const opts = { on: "k", sort: true };
  const left = a.merge(b, { ...opts, how: "left_anti" });
  const right = a.merge(b, { ...opts, how: "right_anti" });
  assert.deepEqual(left.raw("k"), ["a", "c", "z"]);
  assert.deepEqual(left.index, [0, 5, 6]);
  assert.deepEqual(right.raw("k"), ["d"]);
  assert.deepEqual(right.index, [4]);
  assert.deepEqual(a.merge(b, { on: "k", how: "left_anti" }).index, [0, 1, 6]);
});

test("unique composite keys match by value in outer and anti joins", () => {
  const left = new DataFrame({
    day: [new Date(2), new Date(1), new Date(1)],
    sku: [null, 1, 1n],
  });
  const right = new DataFrame({
    day: [new Date(1), new Date(2), new Date(1)],
    sku: [1n, null, "1"],
    price: [10, 20, 30],
  });
  const opts = { on: ["day", "sku"], validate: "1:1", sort: true };
  const outer = left.merge(right, { ...opts, how: "outer" });
  assert.deepEqual(outer.raw("sku"), [1n, 1, "1", null]);
  assert.deepEqual(outer.raw("price"), [10, null, 30, 20]);
  assert.deepEqual(left.merge(right, { ...opts, how: "left_anti" }).index, [1]);
  assert.deepEqual(
    left.merge(right, { ...opts, how: "right_anti" }).index,
    [1],
  );
  assert.throws(() => left.merge(right.take([0, 0]), opts), /Right keys/);
});

test("cross joins preserve the row count even when neither frame has columns", () => {
  const left = new DataFrame([{}, {}]);
  const right = new DataFrame([{}, {}, {}]);
  const opts = { how: "cross", sort: true };
  assert.deepEqual(left.merge(right, opts).shape, [6, 0]);
  assert.deepEqual(left.merge(right.head(0), opts).shape, [0, 0]);
  assert.throws(
    () => left.merge(right, { ...opts, validate: "m:1" }),
    /Right keys/,
  );
});
