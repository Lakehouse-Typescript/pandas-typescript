export type Scalar = string | number | boolean | bigint | Date | null;
export type Label = Scalar | readonly Scalar[];
export type Row = Record<string, unknown>;
export type Names = string | readonly string[];
export type Keep = "first" | "last" | false;
export type DType =
  "number" | "string" | "boolean" | "bigint" | "datetime" | "object" | "null";
export type SortOptions = {
  ascending?: boolean;
  naPosition?: "first" | "last";
};
export const isna = (x: unknown): boolean =>
  x == null ||
  (typeof x === "number" && Number.isNaN(x)) ||
  (x instanceof Date && Number.isNaN(x.getTime()));
export const notna = (x: unknown) => !isna(x);
export const clean = <T>(x: T): NonNullable<T> | null =>
  isna(x) ? null : (x as NonNullable<T>);
export function dtype(values: Iterable<unknown>): DType {
  let kind: DType = "null";
  for (const v of values) {
    if (isna(v)) continue;
    const t = v instanceof Date ? "datetime" : typeof v;
    const next =
      t === "number" ||
      t === "string" ||
      t === "boolean" ||
      t === "bigint" ||
      t === "datetime"
        ? t
        : "object";
    if (kind !== "null" && kind !== next) return "object";
    kind = next;
  }
  return kind;
}
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
export function integer(n: number, min = Number.MIN_SAFE_INTEGER) {
  if (!Number.isSafeInteger(n) || n < min)
    throw new RangeError(`Expected an integer >= ${min}, got ${n}`);
  return n;
}
export function position(i: number, n: number) {
  integer(i);
  const p = i < 0 ? n + i : i;
  if (p < 0 || p >= n)
    throw new RangeError(`Position ${i} outside length ${n}`);
  return p;
}
export function names(x: Names): string[] {
  return typeof x === "string" ? [x] : [...x];
}
export function distinct(columns: readonly string[]) {
  if (
    columns.some((c) => typeof c !== "string") ||
    new Set(columns).size !== columns.length
  )
    throw new Error("Column names must be unique strings");
  return columns;
}
export function assertLength(actual: number, expected: number) {
  if (actual !== expected)
    throw new RangeError(
      `Length mismatch: expected ${expected}, got ${actual}`,
    );
}
export function label(x: unknown): Label {
  if (isna(x)) return null;
  if (
    typeof x === "string" ||
    typeof x === "number" ||
    typeof x === "boolean" ||
    typeof x === "bigint" ||
    x instanceof Date
  )
    return x;
  if (Array.isArray(x))
    return Object.freeze(
      x.map((v) => {
        if (Array.isArray(v)) throw new TypeError("Nested index tuple");
        return label(v) as Scalar;
      }),
    );
  throw new TypeError("Index keys must be scalars or tuples of scalars");
}
type RowLookup = (v: Label) => number | number[] | undefined;
const indexPositions = new WeakMap<readonly Label[], "range" | RowLookup>();

export function makeIndex(
  n: number,
  index?: readonly Label[],
): readonly Label[] {
  if (!index) {
    const labels = Object.freeze(range(n));
    indexPositions.set(labels, "range");
    return labels;
  }
  assertLength(index.length, n);
  if (indexPositions.get(index) === "range") {
    return index;
  }
  return Object.freeze(index.map(label));
}
// Length prefixes keep arbitrary strings and tuple boundaries distinct.
function keyPart(value: unknown): string {
  const k = key(value);
  return k.length + ":" + k;
}

export function key(v: unknown): string {
  if (isna(v)) return "n";
  if (v instanceof Date) return "d" + v.getTime();
  if (Array.isArray(v)) return "a" + v.map(keyPart).join("");
  switch (typeof v) {
    case "string":
      return "s" + v;
    case "boolean":
      return "b" + v;
    case "bigint":
      return "i" + v;
    case "number":
      return "f" + v;
    default:
      throw new TypeError("Expected a scalar or tuple key");
  }
}
export function equal(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (isna(a) || isna(b)) return isna(a) && isna(b);
  if (a instanceof Date && b instanceof Date) return +a === +b;
  return (
    Array.isArray(a) &&
    Array.isArray(b) &&
    a.length === b.length &&
    a.every((v, i) => equal(v, b[i]))
  );
}
export function compare(
  a: unknown,
  b: unknown,
  opts: SortOptions = {},
): number {
  if (equal(a, b)) return 0;
  if (isna(a) || isna(b))
    return (isna(a) ? 1 : -1) * (opts.naPosition === "first" ? -1 : 1);
  if (Array.isArray(a) && Array.isArray(b)) {
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      const c = compare(a[i], b[i], opts);
      if (c) return c;
    }
    return compare(a.length, b.length, opts);
  }
  const sign = opts.ascending === false ? -1 : 1;
  if (typeof a !== typeof b) return (typeof a < typeof b ? -1 : 1) * sign;
  return (a! < b! ? -1 : 1) * sign;
}

// Values share a numeric order. Labels, joins and group keys retain their
// type-specific order, including when groups spill to SQLite.
export function compareValues(a: unknown, b: unknown, opts: SortOptions = {}) {
  if (typeof a === typeof b || isna(a) || isna(b)) return compare(a, b, opts);
  const left = typeof a === "bigint" ? "number" : typeof a;
  const right = typeof b === "bigint" ? "number" : typeof b;
  const sign = opts.ascending === false ? -1 : 1;
  if (left !== right) return (left < right ? -1 : 1) * sign;
  // Native relational comparisons retain every bigint bit, even above 2^53.
  return (a! < b! ? -1 : a! > b! ? 1 : 0) * sign;
}

export function equalValues(a: unknown, b: unknown) {
  if (typeof a === "bigint" && typeof b === "number")
    return Number.isInteger(b) && a === BigInt(b);
  if (typeof b === "bigint" && typeof a === "number")
    return Number.isInteger(a) && BigInt(a) === b;
  return equal(a, b);
}

function objectKey(value: unknown) {
  return (
    typeof value === "function" ||
    (value !== null && typeof value === "object" && !(value instanceof Date))
  );
}

/** The first n positions of a stable sort, without moving any column data. */
export function orderedPositions(
  length: number,
  n: number,
  columns: readonly (readonly unknown[])[],
  options: readonly SortOptions[],
) {
  integer(n, 0);
  if (n === 0) {
    return [];
  }
  let needsSort = false;
  function compareRows(i: number, j: number) {
    for (let k = 0; k < columns.length; k++) {
      const col = columns[k];
      const a = col[i];
      const b = col[j];
      if (a === b) {
        continue;
      }
      // Series and DataFrame normalize NaN to null on input. Equal
      // infinities and signed zeros were handled above.
      if (typeof a === "number" && typeof b === "number") {
        return options[k].ascending === false ? b - a : a - b;
      }
      // Objects may coerce to the same primitive without comparing equal.
      // Detect these during selection so scalar columns need no extra scan.
      if (objectKey(a) || objectKey(b)) {
        needsSort = true;
      }
      const diff = compareValues(a, b, options[k]);
      if (diff) {
        return diff;
      }
    }
    return 0;
  }
  function sorted() {
    const rows = range(length).sort(compareRows);
    rows.length = Math.min(n, length);
    return rows;
  }
  if (n >= length / 4) {
    return sorted();
  }

  // Seed from the better end so a sorted input in either direction doesn't
  // replace the root on every row. The other rows are still all examined.
  const fromEnd = compareRows(0, length - 1) > 0;
  if (needsSort) {
    return sorted();
  }
  const start = fromEnd ? length - n : 0;
  const rows = Array.from({ length: n }, (_, i) => start + i);
  // Keep the worst retained row at the root. A tie goes to the earlier row,
  // even when a later row entered the heap first.
  const order = (i: number, j: number) => compareRows(i, j) || i - j;
  function siftDown(i: number, row: number) {
    while (2 * i + 1 < n) {
      let child = 2 * i + 1;
      if (child + 1 < n && order(rows[child + 1], rows[child]) > 0) {
        child++;
      }
      if (order(row, rows[child]) >= 0) {
        break;
      }
      rows[i] = rows[child];
      i = child;
    }
    rows[i] = row;
  }
  for (let i = Math.floor(n / 2) - 1; i >= 0; i--) {
    siftDown(i, rows[i]);
  }
  const stop = fromEnd ? start : length;
  for (let i = fromEnd ? 0 : n; i < stop; i++) {
    if (order(i, rows[0]) < 0) {
      siftDown(0, i);
    }
  }
  // A secondary key may first be compared when ordering the finalists.
  if (!needsSort) {
    rows.sort(order);
  }
  return needsSort ? sorted() : rows;
}

export function buckets(values: readonly unknown[]) {
  const map = new Map<string, number[]>();
  // A gap in a sparse record column is a row with a missing key.
  for (let i = 0; i < values.length; i++) {
    const k = key(values[i]);
    const indices = map.get(k);
    if (indices) indices.push(i);
    else map.set(k, [i]);
  }
  return map;
}
function duplicateMask(
  length: number,
  keyAt: (i: number) => unknown,
  keep: Keep,
) {
  // Scanning backwards for "last" lets us retain just one position per key.
  // With keep=false the second hit also marks the original row.
  const seen = new Map<unknown, number>();
  const out = new Array<boolean>(length);
  for (let j = 0; j < length; j++) {
    const i = keep === "last" ? length - 1 - j : j;
    const k = keyAt(i);
    const first = seen.get(k);
    out[i] = first !== undefined;
    if (first === undefined) {
      seen.set(k, i);
    } else if (keep === false) {
      out[first] = true;
    }
  }
  return out;
}

export function duplicates(values: readonly unknown[], keep: Keep = "first") {
  // Use native Map keys for primitive columns. When dates or tuples occur,
  // encode the entire column so literal strings cannot collide with them.
  const encode = values.some(
    (v) =>
      (v !== null && typeof v === "object") ||
      typeof v === "function" ||
      typeof v === "symbol",
  )
    ? key
    : clean;
  return duplicateMask(values.length, (i) => encode(values[i]), keep);
}

export function duplicatedRows(
  length: number,
  columns: readonly (readonly unknown[])[],
  keep: Keep,
) {
  if (columns.length === 1) {
    return duplicates(columns[0], keep);
  }
  // Build each composite key directly from the columns, without a row tuple.
  return duplicateMask(
    length,
    (i) => {
      let k = "";
      for (const column of columns) {
        k += keyPart(column[i]);
      }
      return k;
    },
    keep,
  );
}

export function keptPositions(duplicates: readonly boolean[]) {
  const positions: number[] = [];
  for (let i = 0; i < duplicates.length; i++) {
    if (!duplicates[i]) {
      positions.push(i);
    }
  }
  return positions;
}
export function sameIndex(a: readonly Label[], b: readonly Label[]) {
  return a.length === b.length && a.every((v, i) => equal(v, b[i]));
}
function positions(index: readonly Label[]) {
  const cached = indexPositions.get(index);
  if (cached) {
    return cached;
  }
  // Map already distinguishes primitive types. Only dates and tuples need
  // value-based encoding, so ordinary indexes can reuse their original keys.
  const encode: (v: Label) => Label = index.some(
    (v) => v !== null && typeof v === "object",
  )
    ? key
    : clean;
  const map = new Map<Label, number | number[]>();
  let cacheable = true;
  for (let i = 0; i < index.length; i++) {
    const v = index[i];
    // Frozen indexes can still contain shared, mutable dates.
    if (
      v instanceof Date ||
      (Array.isArray(v) && v.some((x) => x instanceof Date))
    ) {
      cacheable = false;
    }
    const k = encode(v);
    const hit = map.get(k);
    if (hit === undefined) {
      map.set(k, i);
    } else if (typeof hit === "number") {
      map.set(k, [hit, i]);
    } else {
      hit.push(i);
    }
  }
  const find = (v: Label) => map.get(encode(v));
  if (cacheable) {
    indexPositions.set(index, find);
  }
  return find;
}

function findLabel(find: "range" | RowLookup, length: number, v: Label) {
  if (find === "range") {
    if (typeof v === "number" && Number.isInteger(v) && v >= 0 && v < length) {
      return v;
    }
  } else {
    const hits = find(v);
    if (hits !== undefined) {
      return hits;
    }
  }
  throw new Error("Unknown label: " + String(v));
}

export function uniquePosition(index: readonly Label[], v: Label) {
  const hit = findLabel(positions(index), index.length, v);
  if (typeof hit !== "number") {
    throw new Error("Ambiguous label");
  }
  return hit;
}

export function lookup(index: readonly Label[], labels: readonly Label[]) {
  if (!labels.length) {
    return [];
  }
  const find = positions(index);
  return labels.flatMap((v) => findLabel(find, index.length, v));
}
export function reindexer(index: readonly Label[], target: readonly Label[]) {
  if (sameIndex(index, target)) return range(index.length);
  const map = buckets(index);
  if (map.size !== index.length)
    throw new Error("Cannot reindex from duplicate labels");
  return target.map((v) => map.get(key(v))?.[0] ?? -1);
}
export function align(
  left: readonly Label[],
  right: readonly Label[],
  how: "inner" | "outer" = "outer",
) {
  if (sameIndex(left, right))
    return { index: left, l: range(left.length), r: range(right.length) };
  const a = buckets(left),
    b = buckets(right);
  const labels = [...a.values()]
    .map((g) => left[g[0]])
    .filter((v) => how === "outer" || b.has(key(v)));
  if (how === "outer") {
    for (const [k, g] of b) if (!a.has(k)) labels.push(right[g[0]]);
    labels.sort((x, y) => compare(x, y));
  }
  const index: Label[] = [],
    l: number[] = [],
    r: number[] = [];
  for (const v of labels) {
    const k = key(v);
    for (const i of a.get(k) ?? [-1])
      for (const j of b.get(k) ?? [-1]) {
        index.push(v);
        l.push(i);
        r.push(j);
      }
  }
  return { index, l, r };
}
export function maskPositions(n: number, mask: readonly (boolean | null)[]) {
  assertLength(mask.length, n);
  return range(n).filter((i) => {
    const v = mask[i];
    if (v !== null && typeof v !== "boolean")
      throw new TypeError("Expected boolean mask");
    return v;
  });
}
export function numeric(x: unknown): number {
  if (typeof x === "boolean") return Number(x);
  if (typeof x !== "number") throw new TypeError("Expected numeric data");
  return x;
}
export function numericOrBigint(x: unknown) {
  return typeof x === "bigint" ? x : numeric(x);
}
