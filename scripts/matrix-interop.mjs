import assert from "node:assert/strict";
import { DataFrame } from "pandas-typescript";
import np from "../../numpy-typescript/dist/index.js";
import { tensor } from "../../pytorch-typescript/dist/index.js";

const frame = new DataFrame({
  id: [9007199254740993n, 9007199254740995n, 9007199254740997n],
  p: [1, 2, 3],
  q: [4, 5, 6],
});
const view = frame.toMatrixView(["q", "p"], { dtype: "float32" });
const array = np.fromView(view);
assert.equal(view.data, array.data);
const reversed = np.flip(array.T, 1);
const names = ["a", "b", "c"];
const result = DataFrame.fromMatrixView(reversed, names, { index: ["q", "p"] });
assert.deepEqual(result.values, [
  [6, 5, 4],
  [3, 2, 1],
]);
assert.deepEqual(
  DataFrame.fromMatrixView(np.packView(reversed), names).values,
  result.values,
);
const scores = tensor(view.data).reshape([3, 2]).mul(2);
const predictions = DataFrame.fromMatrixView(scores, ["a", "b"], {
  index: frame.raw("id"),
});
assert.equal(predictions.at(9007199254740997n, "b"), 6);
assert.deepEqual(predictions.toMatrix(), [
  [8, 2],
  [10, 4],
  [12, 6],
]);
console.log(
  "Verified Float32 storage, reversed NumPy strides and PyTorch predictions by ID.",
);
