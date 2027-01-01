import { addFloat, floatResult, type FloatSum } from "./float-sum.js";
import {
  compareValues,
  isna,
  notna,
  numeric,
  key,
  clean,
  integer,
} from "./core.js";
export type Reduction =
  | "size"
  | "count"
  | "nunique"
  | "sum"
  | "prod"
  | "mean"
  | "median"
  | "min"
  | "max"
  | "std"
  | "var"
  | "first"
  | "last"
  | "any"
  | "all";
export type ReduceOptions = {
  skipna?: boolean;
  minCount?: number;
  ddof?: number;
};
export type Interpolation =
  "linear" | "lower" | "higher" | "midpoint" | "nearest";
export function quantile(
  values: readonly unknown[],
  q = 0.5,
  interpolation: Interpolation = "linear",
) {
  if (!(q >= 0 && q <= 1))
    throw new RangeError("Quantile must be between 0 and 1");
  return sortedQuantile(orderedNumbers(values.filter(notna)), q, interpolation);
}
export function orderedNumbers(values: readonly unknown[]) {
  return values.map(numeric).sort((a, b) => a - b);
}
export function sortedQuantile(
  sorted: readonly number[],
  q: number,
  interpolation: Interpolation = "linear",
) {
  if (!sorted.length) return null;
  const p = (sorted.length - 1) * q,
    i = Math.floor(p),
    a = sorted[i],
    b = sorted[Math.ceil(p)];
  if (a === b || interpolation === "lower") return a;
  if (interpolation === "higher") return b;
  if (interpolation === "midpoint") return midpoint(a, b);
  if (interpolation === "nearest")
    return p - i === 0.5 ? (i % 2 ? b : a) : sorted[Math.round(p)];
  return linearQuantile(a, b, p - i);
}
function midpoint(a: number, b: number) {
  // Add first to retain cancellation and round subnormals only once.
  const sum = a + b;
  return Number.isFinite(sum) ? sum / 2 : a / 2 + b / 2;
}
export function linearQuantile(a: number, b: number, fraction: number) {
  if (a === b) {
    return a;
  }
  if (Number.isFinite(a) && Number.isFinite(b)) {
    if (fraction === 0.5) {
      return midpoint(a, b);
    }
    if (!Number.isFinite(b - a)) {
      return a * (1 - fraction) + b * fraction;
    }
    // Interpolate from the nearer endpoint to limit cancellation.
    if (fraction > 0.5) return b - (b - a) * (1 - fraction);
  }
  return a + (b - a) * fraction;
}
function magnitude(values: readonly unknown[]) {
  let max = 0;
  for (const v of values) max = Math.max(max, Math.abs(numeric(v)));
  return max;
}
export function powerOfTwo(x: number) {
  return 2 ** Math.min(1023, Math.floor(Math.log2(x)));
}
export type IntegerResult<T> =
  NonNullable<T> extends number | boolean
    ? number
    : NonNullable<T> extends bigint
      ? bigint
      : number | bigint;

export function exactInteger(value: unknown): bigint {
  if (typeof value === "bigint") return value;
  if (typeof value === "number" && Number.isSafeInteger(value))
    return BigInt(value);
  throw new TypeError("Combine bigint values with safe integer numbers only");
}

export function combineIntegers(op: "sum" | "prod", a: bigint, b: unknown) {
  const x = exactInteger(b);
  return op === "sum" ? a + x : a * x;
}

export function reduce(
  values: readonly unknown[],
  op: Reduction,
  opts: ReduceOptions = {},
): unknown {
  if (op === "size") return values.length;
  if (op === "count") {
    let count = 0;
    for (const value of values) if (notna(value)) count++;
    return count;
  }
  const valid = values.filter(notna),
    n = valid.length;
  if (op === "nunique") return new Set(valid.map(key)).size;
  if (
    (opts.skipna === false && n !== values.length) ||
    n < integer(opts.minCount ?? 0, 0)
  )
    return null;
  if (op === "first") return valid[0] ?? null;
  if (op === "last") return valid.at(-1) ?? null;
  if (op === "any") return valid.some(Boolean);
  if (op === "all") return valid.every(Boolean);
  if (op === "median") return sortedQuantile(orderedNumbers(valid), 0.5);
  if (op === "min" || op === "max")
    return n
      ? valid.reduce((a, b) =>
          compareValues(a, b) * (op === "min" ? 1 : -1) <= 0 ? a : b,
        )
      : null;
  if (op === "sum" && n && valid.every((v) => typeof v === "string"))
    return valid.join("");
  if (
    (op === "sum" || op === "prod") &&
    valid.some((v) => typeof v === "bigint")
  )
    return valid.reduce<bigint>(
      (a, b) => combineIntegers(op, a, b),
      op === "sum" ? 0n : 1n,
    );
  if (op === "prod") return valid.reduce<number>((a, b) => a * numeric(b), 1);
  if (op === "mean" || op === "sum") {
    if (op === "mean" && !n) return null;
    const state: FloatSum = {};
    for (const v of valid) addFloat(state, numeric(v));
    return clean(floatResult(state, op === "mean" ? n : 1));
  }
  if (op !== "std" && op !== "var")
    throw new TypeError("Unknown reduction: " + op);
  const ddof = integer(opts.ddof ?? 1, 0);
  if (n <= ddof) return null;
  const max = magnitude(valid);
  if (!Number.isFinite(max)) return null;
  if (!max) return 0;
  const scale = powerOfTwo(max),
    origin = numeric(valid[0]) / scale;
  let mean = 0,
    s = 0,
    i = 0;
  for (const v of valid) {
    const x = numeric(v) / scale - origin,
      delta = x - mean;
    mean += delta / ++i;
    s += delta * (x - mean);
  }
  const variance = s / (n - ddof);
  return clean(
    op === "std" ? Math.sqrt(variance) * scale : variance * scale * scale,
  );
}
export function covariance(
  a: readonly unknown[],
  b: readonly unknown[],
  corr: boolean,
  ddof = 1,
  minPeriods = 1,
) {
  integer(ddof, 0);
  integer(minPeriods, 0);
  // Powers of two rescale extreme units without rounding nearby values together.
  let scaleX = 0,
    scaleY = 0,
    originX = 0,
    originY = 0;
  for (let i = 0; i < a.length; i++) {
    if (isna(a[i]) || isna(b[i])) continue;
    scaleX = Math.max(scaleX, Math.abs(numeric(a[i])));
    scaleY = Math.max(scaleY, Math.abs(numeric(b[i])));
  }
  if (!Number.isFinite(scaleX) || !Number.isFinite(scaleY)) return null;
  scaleX = powerOfTwo(scaleX) || 1;
  scaleY = powerOfTwo(scaleY) || 1;
  let n = 0,
    mx = 0,
    my = 0,
    c = 0,
    vx = 0,
    vy = 0;
  for (let i = 0; i < a.length; i++) {
    if (isna(a[i]) || isna(b[i])) continue;
    if (!n) {
      originX = numeric(a[i]) / scaleX;
      originY = numeric(b[i]) / scaleY;
    }
    const x = numeric(a[i]) / scaleX - originX,
      y = numeric(b[i]) / scaleY - originY,
      dx = x - mx,
      dy = y - my;
    mx += dx / ++n;
    my += dy / n;
    // Average the two equivalent Welford updates so swapping columns gives
    // the same result and a column paired with itself follows var().
    c += (dx * (y - my) + dy * (x - mx)) / 2;
    if (corr) {
      vx += dx * (x - mx);
      vy += dy * (y - my);
    }
  }
  if (n < minPeriods || n <= ddof) return null;
  if (!corr) {
    const value = c / (n - ddof);
    // Combine opposite scales first. Two large or two small scales can
    // overflow or underflow on their own even when the covariance fits.
    const lo = Math.min(scaleX, scaleY),
      hi = Math.max(scaleX, scaleY);
    return lo < 1 && hi > 1 ? value * (lo * hi) : value * hi * lo;
  }
  if (!vx || !vy) return null;
  return Math.max(-1, Math.min(1, c / Math.sqrt(vx * vy)));
}
