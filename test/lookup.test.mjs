import assert from "node:assert/strict";
import test from "node:test";
import { DataFrame, Series } from "pandas-typescript";

test("default row labels require an in-range number even after repeated reads", () => {
  const frame = new DataFrame({ x: [4, null, 6] });
  const series = frame.get("x");
  assert.equal(frame.at(-0, "x"), 4);
  assert.equal(frame.at(1, "x"), null);
  assert.equal(series.at(2), 6);
  assert.deepEqual(frame.loc([2, 0, 2]).raw("x"), [6, 4, 6]);
  assert.deepEqual(series.loc([]).values, []);
  for (const label of [-1, 0.1, 3, NaN, "1", 1n, true, null, [1]]) {
    assert.throws(() => frame.at(label, "x"), /Unknown label/);
    assert.throws(() => series.loc([0, label]), /Unknown label/);
  }
  assert.throws(() => frame.at(0, "missing"), /Unknown column/);
  assert.throws(() => new Series().at(0), /Unknown label/);
});

test("primitive label lookups preserve types and normalize missing keys", () => {
  const index = [0, "0", 0n, false, null, "0", "0"];
  const series = new Series(index.map((_, i) => i), { index });
  assert.equal(series.at(-0), 0);
  assert.equal(series.at(0n), 2);
  assert.equal(series.at(false), 3);
  assert.equal(series.at(NaN), 4);
  assert.equal(series.at(new Date(NaN)), 4);
  assert.throws(() => series.at("0"), /Ambiguous label/);
  assert.throws(() => series.at(new Date(0)), /Unknown label/);
  assert.deepEqual(series.loc(["0", 0, null]).values, [1, 5, 6, 0, 4]);
});

test("at and loc share typed keys and preserve every occurrence in request order", () => {
  const index = [1, "1", 1n, 1, ["a", 1], 1, ["a", 1], null];
  const frame = new DataFrame({ x: index.map((_, i) => i) }, { index });
  const series = frame.get("x");
  const labels = [["a", 1], 1, "1", 1n, 1, null];
  const expected = [4, 6, 0, 3, 5, 1, 2, 0, 3, 5, 7];
  assert.equal(frame.at("1", "x"), 1);
  assert.equal(frame.at(1n, "x"), 2);
  assert.deepEqual(series.loc(labels).values, expected);
  assert.throws(() => frame.at(1, "x"), /Ambiguous label/);
  assert.throws(() => series.at(["a", 1]), /Ambiguous label/);
  assert.deepEqual(frame.loc(labels).raw("x"), expected);
  assert.equal(series.at(NaN), 7);
  assert.equal(frame.take([2, 1]).at("1", "x"), 1);
});

test("mutating a date can create or remove duplicate labels, including in tuples", () => {
  for (const wrap of [(d) => d, (d) => ["quote", d]]) {
    const date = new Date(1);
    const frame = new DataFrame(
      { x: [10, 20] },
      { index: [wrap(date), wrap(new Date(2))] },
    );
    const series = frame.get("x");
    const first = wrap(new Date(1));
    const second = wrap(new Date(2));
    assert.equal(frame.at(first, "x"), 10);
    assert.deepEqual(series.loc([second]).values, [20]);
    date.setTime(2);
    assert.throws(() => series.at(first), /Unknown label/);
    assert.throws(() => frame.at(second, "x"), /Ambiguous label/);
    assert.deepEqual(frame.loc([second]).raw("x"), [10, 20]);
    date.setTime(3);
    assert.equal(series.at(second), 20);
    assert.equal(frame.at(wrap(new Date(3)), "x"), 10);
  }
});

test("direct cell reads normalize dates that have become invalid", () => {
  const date = new Date(1);
  const frame = new DataFrame({ t: [date] });
  assert.equal(frame.at(0, "t"), date);
  date.setTime(NaN);
  assert.equal(frame.at(0, "t"), null);
});
