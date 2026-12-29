import { assertLength, distinct, integer } from "./core.js";

export interface MatrixView<
  T extends Float32Array | Float64Array = Float32Array | Float64Array,
> {
  readonly data: T;
  readonly shape: readonly [number, number];
}

/** NumPy arrays and tensors expose logical coordinates, including strided views. */
export interface MatrixReader {
  readonly shape: readonly number[];
  get(row: number, column: number): number;
}

export type MatrixViewOptions = {
  dtype?: "float32" | "float64";
  naValue?: number;
};

export function validateFill(naValue: number | undefined) {
  if (
    naValue !== undefined &&
    !Number.isFinite(naValue) &&
    !Number.isNaN(naValue)
  )
    throw new TypeError("Expected a finite number or NaN for naValue");
}

export function matrixValue(
  v: unknown,
  column: string,
  row: number,
  naValue?: number,
): number {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (v === null && naValue !== undefined) return naValue;
  throw new TypeError(`Expected a finite number in ${column} at row ${row}`);
}

export function packColumns(
  rows: number,
  columns: readonly string[],
  source: readonly (readonly unknown[])[],
  { dtype = "float64", naValue }: MatrixViewOptions,
): MatrixView {
  validateFill(naValue);
  if (dtype !== "float32" && dtype !== "float64")
    throw new TypeError("Expected float32 or float64 for dtype");
  const single = dtype === "float32";
  if (
    single &&
    naValue !== undefined &&
    Math.abs(Math.fround(naValue)) === Infinity
  )
    throw new RangeError("naValue exceeds float32 range");
  const width = columns.length;
  const count = integer(rows * width, 0);
  const data = single ? new Float32Array(count) : new Float64Array(count);
  for (let j = 0; j < width; j++) {
    const values = source[j],
      name = columns[j];
    for (let i = 0, k = j; i < rows; i++, k += width) {
      const value = matrixValue(values[i], name, i, naValue);
      data[k] = value;
      if (single && Math.abs(data[k]) === Infinity)
        throw new RangeError(
          `Value in ${name} at row ${i} exceeds float32 range`,
        );
    }
  }
  return { data, shape: [rows, width] };
}

export function matrixColumns(
  view: MatrixReader | MatrixView,
  names: readonly string[],
  indexLength?: number,
) {
  if (!Array.isArray(view?.shape) || view.shape.length !== 2)
    throw new TypeError("Expected a rank-2 matrix");
  const rows = integer(view.shape[0], 0);
  const width = integer(view.shape[1], 0);
  const size = integer(rows * width, 0);
  if (rows > 0xffff_ffff) throw new RangeError("Too many DataFrame rows");
  const columns = distinct([...names]);
  assertLength(columns.length, width);
  if (indexLength !== undefined) assertLength(indexLength, rows);
  let read: (i: number, j: number) => number;
  if ("get" in view && typeof view.get === "function") {
    read = (i, j) => view.get(i, j);
  } else {
    if (
      !("data" in view) ||
      !(
        view.data instanceof Float32Array || view.data instanceof Float64Array
      ) ||
      "strides" in view ||
      "offset" in view
    )
      throw new TypeError(
        "Expected a packed float matrix or logical get(row, column)",
      );
    const { data } = view;
    assertLength(data.length, size);
    read = (i, j) => data[i * width + j];
  }
  // The frame constructor collects these directly into its owned columns.
  const data = Object.fromEntries(
    columns.map(
      (name, j) =>
        [
          name,
          {
            length: rows,
            *[Symbol.iterator]() {
              for (let i = 0; i < rows; i++) {
                const value = read(i, j);
                if (typeof value !== "number" || Math.abs(value) === Infinity)
                  throw new TypeError(
                    `Expected a number or NaN in ${name} at row ${i}`,
                  );
                yield value;
              }
            },
          },
        ] as const,
    ),
  );
  return { data, columns, rows };
}
