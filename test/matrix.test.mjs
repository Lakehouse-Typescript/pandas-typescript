import test from "node:test";
import assert from "node:assert/strict";
import { DataFrame } from "pandas-typescript";

test("typed projection preserves order, size, nulls, and independent storage", () => {
  const frame = new DataFrame({
    id: [9007199254740993n, 9007199254740995n],
    x: [1 / 3, -0],
    y: [null, 5],
  });
  const packed = frame.toMatrixView(["y", "x"], {
    dtype: "float32",
    naValue: NaN,
  });
  assert.deepEqual(packed.shape, [2, 2]);
  assert.deepEqual(packed.data, Float32Array.of(NaN, 1 / 3, 5, -0));
  assert.equal(packed.data.byteLength, packed.data.buffer.byteLength);
  const restored = DataFrame.fromMatrixView(packed, ["y", "x"], {
    index: frame.raw("id"),
    indexName: "id",
  });
  assert.deepEqual(restored.index, frame.raw("id"));
  assert.equal(restored.indexName, "id");
  assert.deepEqual(restored.values, [
    [null, Math.fround(1 / 3)],
    [5, -0],
  ]);
  packed.data.fill(10);
  assert.equal(restored.at(9007199254740993n, "y"), null);
  assert.equal(frame.at(0, "x"), 1 / 3);
  assert.deepEqual(frame.toMatrixView(["x"]).data, Float64Array.of(1 / 3, -0));
  assert.deepEqual(
    frame.toMatrixView(["y"], { naValue: 0 }).data,
    Float64Array.of(0, 5),
  );
});

test("matrix import visits logical coordinates once and preserves special names", () => {
  const seen = [];
  const view = {
    shape: [2, 3],
    get data() {
      throw new Error("Backing data must stay private");
    },
    get(i, j) {
      assert.equal(this, view);
      seen.push([i, j]);
      return 3 * i + 2 - j;
    },
  };
  const columns = ["__proto__", "2", "0"];
  const frame = DataFrame.fromMatrixView(view, columns);
  assert.deepEqual(frame.columns, columns);
  assert.deepEqual(frame.values, [
    [2, 1, 0],
    [5, 4, 3],
  ]);
  assert.equal(seen.length, 6);
  assert.equal(new Set(seen.map((pair) => JSON.stringify(pair))).size, 6);
});

test("zero-width and zero-row matrices preserve both axes and index", () => {
  const empty = new DataFrame({ a: [], b: [] }).toMatrixView();
  assert.deepEqual(empty.shape, [0, 2]);
  assert.deepEqual(DataFrame.fromMatrixView(empty, ["a", "b"]).shape, [0, 2]);
  const rows = new DataFrame({ a: [1, 2] }).toMatrixView([]);
  assert.deepEqual(rows.shape, [2, 0]);
  assert.deepEqual(DataFrame.fromMatrixView(rows, []).shape, [2, 0]);
  assert.throws(
    () => DataFrame.fromMatrixView(rows, [], { index: [1] }),
    /Length/,
  );
});

test("projection reports bad values before they silently change dtype", () => {
  const f = new DataFrame({ a: [0, 1e40], b: [0, null] });
  assert.throws(
    () => f.toMatrixView(["a"], { dtype: "float32" }),
    /a at row 1.*float32/,
  );
  assert.equal(f.toMatrixView(["a"]).data[1], 1e40);
  assert.throws(() => f.toMatrixView(["b"]), /b at row 1/);
  assert.throws(
    () => f.toMatrixView(["b"], { dtype: "float32", naValue: 1e40 }),
    /naValue/,
  );
  for (const naValue of ["missing", Infinity, null, 1n])
    assert.throws(() => f.toMatrixView(["a"], { naValue }), /naValue/);
  assert.throws(() => f.toMatrixView(["a"], { dtype: "int32" }), /dtype/);
  assert.throws(() => f.toMatrixView(["a", "a"]), /unique/);
  assert.throws(() => f.toMatrixView(["missing"]), /Unknown/);
  for (const v of [9007199254740993n, "5", true, Infinity, -Infinity])
    assert.throws(
      () => new DataFrame({ z: [1, v] }).toMatrixView(["z"], { naValue: 0 }),
      /z at row 1/,
    );
});

test("import validates the descriptor, labels and values", () => {
  const get = () => {
    throw new Error("unexpected read");
  };
  for (const shape of [[], [1], [1, 1, 1], [-1, 1], [0.5, 1], [2 ** 32, 1]])
    assert.throws(
      () => DataFrame.fromMatrixView({ shape, get }, ["a"]),
      /rank|integer|rows/,
    );
  const shape = [1, 2];
  assert.throws(
    () => DataFrame.fromMatrixView({ shape, get }, ["a"]),
    /Length/,
  );
  assert.throws(
    () => DataFrame.fromMatrixView({ shape, get }, ["a", "a"]),
    /unique/,
  );
  assert.throws(
    () =>
      DataFrame.fromMatrixView({ shape, data: Float32Array.of(1) }, ["a", "b"]),
    /Length/,
  );
  assert.throws(
    () =>
      DataFrame.fromMatrixView(
        { shape, data: Float32Array.of(1, 2), strides: [1, 1] },
        ["a", "b"],
      ),
    /packed/,
  );
  for (const value of [Infinity, -Infinity, 9n, false, null, undefined, "1"])
    assert.throws(
      () => DataFrame.fromMatrixView({ shape, get: () => value }, ["x", "y"]),
      /x at row 0/,
    );
  assert.throws(
    () =>
      new DataFrame({
        x: {
          length: 2,
          *[Symbol.iterator]() {
            yield 1;
          },
        },
      }),
    /Length/,
  );
});

test("masked matrices keep missing measurements separate from valid zeros", () => {
  const ids = [9007199254740993n, 9007199254740995n, 9007199254740997n];
  const df = new DataFrame(
    { a: [0, 1 / 3, null], b: [null, -0, null] },
    { index: ids },
  );
  const packed = df.toMaskedMatrix(["b", "a"], { dtype: "float32" });
  assert.deepEqual(packed.shape, [3, 2]);
  assert.deepEqual(packed.data, Float32Array.of(0, 0, -0, 1 / 3, 0, 0));
  assert.deepEqual(packed.mask, Uint8Array.of(1, 0, 0, 0, 1, 1));
  packed.data[0] = Infinity;
  const restored = DataFrame.fromMatrixView(packed, ["b", "a"], { index: ids });
  packed.mask.fill(0);
  packed.data.fill(9);
  assert.deepEqual(restored.values, [
    [null, 0],
    [-0, Math.fround(1 / 3)],
    [null, null],
  ]);
  assert.equal(restored.at(ids[0], "b"), null);
  assert.deepEqual(
    df.toMaskedMatrix().data,
    Float64Array.of(0, 0, 1 / 3, -0, 0, 0),
  );
  assert.deepEqual(
    DataFrame.fromMatrixView(df.toMaskedMatrix([]), []).shape,
    [3, 0],
  );
  const empty = new DataFrame({ col: [] }).toMaskedMatrix();
  assert.deepEqual(DataFrame.fromMatrixView(empty, ["col"]).shape, [0, 1]);
  assert.throws(
    () => new DataFrame({ id: ids }).toMaskedMatrix(),
    /id at row 0/,
  );
});

test("masked views read only observed coordinates and validate both layouts", () => {
  const shape = [2, 2];
  const calls = [];
  const reader = {
    shape,
    data: {
      shape,
      get(i, j) {
        calls.push([i, j]);
        return i * 10 + j;
      },
    },
    mask: { shape, get: (i, j) => Number(i === j) },
  };
  assert.deepEqual(DataFrame.fromMatrixView(reader, ["x", "y"]).values, [
    [null, 1],
    [10, null],
  ]);
  assert.deepEqual(calls, [
    [1, 0],
    [0, 1],
  ]);
  assert.throws(
    () =>
      DataFrame.fromMatrixView(
        {
          ...reader,
          mask: { ...reader.mask, shape: [1, 4] },
        },
        ["x", "y"],
      ),
    /matching shapes/,
  );
  const data = new Float32Array(4);
  for (const mask of [
    Uint8Array.of(2, 1, 0, 1),
    new Uint8Array(5),
    [1, 0, 1, 0],
  ]) {
    assert.throws(
      () => DataFrame.fromMatrixView({ shape, data, mask }, ["x", "y"]),
      /mask|Length/,
    );
  }
});
