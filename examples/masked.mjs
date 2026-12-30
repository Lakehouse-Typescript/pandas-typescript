import assert from "node:assert/strict";
import {
  fixedSizeList,
  vectorFromArray,
  vectorFromBuffers,
} from "arrow-typescript";
import np from "numpy-typescript";
import { DataFrame } from "pandas-typescript";

const readings = vectorFromArray(
  [[99, 99], [0, 4], null, [2, null], [4, 8]],
  fixedSizeList("float32", 2),
).slice(1);
const ids = [
  9007199254740993n,
  9007199254740995n,
  9007199254740997n,
  9007199254740999n,
];
const matrix = np.ma.fromArrow(readings);
const frame = DataFrame.fromMatrixView(matrix, ["east", "north"], {
  index: ids,
});
const packet = frame.toMaskedMatrix(["north", "east"], { dtype: "float32" });
const features = np.ma.fromView(packet);
assert.equal(frame.at(ids[0], "east"), 0);
assert.equal(frame.at(ids[1], "east"), null);
assert.deepEqual(features.count(0).tolist(), [2, 3]);
assert.deepEqual(features.mean(0).filled(NaN).tolist(), [6, 2]);

const column = np.ma.toArrowBuffers(features.slice(":", 0));
const north = vectorFromBuffers(column.type, column);
assert.deepEqual(north.toArray(), [4, null, null, 8]);
console.log("North readings", north.toArray());
console.log("North and east means", features.mean(0).filled(NaN).tolist());
