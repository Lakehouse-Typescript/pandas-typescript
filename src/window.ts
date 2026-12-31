import { addFloat, floatResult, type FloatSum } from "./float-sum.js";
import { integer, isna, numeric, numericOrBigint } from "./core.js";
import type { DataFrame } from "./frame.js";
import type { Series } from "./series.js";
import { WindowQuantile } from "./window-quantile.js";
import { exactInteger, type IntegerResult, powerOfTwo } from "./stats.js";

export interface WindowOptions {
  minPeriods?: number;
  center?: boolean;
}
export class Rolling<T = unknown> {
  private readonly source: Series<T>;
  private readonly width: number;
  private readonly minimum: number;
  private readonly offset: number;
  constructor(source: Series<T>, window: number, opts: WindowOptions = {}) {
    this.source = source;
    this.width = integer(window, 1);
    this.minimum = integer(opts.minPeriods ?? window, 0);
    if (this.minimum > window)
      throw new RangeError("minPeriods exceeds window");
    this.offset = opts.center ? Math.floor((window - 1) / 2) : 0;
  }
  private compute(op: "sum" | "count" | "mean" | "std" | "var", ddof = 1) {
    integer(ddof, 0);
    const values =
      op === "count"
        ? this.source.values
        : this.source.values.map((v) =>
            typeof v === "number" && !Number.isFinite(v) ? null : v,
          );
    let start = 0,
      end = 0,
      n = 0;
    let last = NaN,
      run = 0;
    let sum: FloatSum = {};
    const totals = op === "sum" || op === "mean",
      spread = op === "std" || op === "var";
    let unit = 0,
      origin = 0,
      mean = 0,
      m2 = 0,
      peak = 0;
    function resetSpread(x: number) {
      unit = x === 0 ? 0 : powerOfTwo(Math.abs(x));
      origin = x / (unit || 1);
      mean = m2 = peak = 0;
    }
    function addSpread(x: number, count: number) {
      if (count === 1) return resetSpread(x);
      // Keep deviations near one as the window grows into a larger range.
      const size = Math.abs(x);
      if (size && size >= 2 * unit) {
        const next = powerOfTwo(size),
          ratio = unit / next;
        origin *= ratio;
        mean *= ratio;
        m2 *= ratio * ratio;
        peak *= ratio * ratio;
        unit = next;
      }
      const v = x / (unit || 1) - origin,
        delta = v - mean;
      mean += delta / count;
      m2 += delta * (v - mean);
      peak = Math.max(peak, m2);
    }
    const out = this.source.map((_, i) => {
      const stop = Math.min(i + 1 + this.offset, values.length);
      const begin = Math.max(0, i + 1 + this.offset - this.width);
      while (start < begin) {
        const v = values[start++];
        if (isna(v)) continue;
        const x = op === "count" ? 0 : numeric(v);
        if (--n === 0) {
          if (totals) sum = {};
          continue;
        }
        if (totals) addFloat(sum, -x);
        if (spread) {
          if (run >= n) {
            resetSpread(last);
            continue;
          }
          const v = x / (unit || 1) - origin,
            delta = v - mean;
          mean -= delta / n;
          m2 -= delta * (v - mean);
          if (m2 <= peak * 1e-5) {
            // Recenter after losing five orders of magnitude, even across successive removals.
            let count = 0;
            for (let j = start; j < end; j++) {
              if (isna(values[j])) continue;
              addSpread(numeric(values[j]), ++count);
            }
          }
        }
      }
      while (end < stop) {
        const v = values[end++];
        if (isna(v)) continue;
        const x = op === "count" ? 0 : numeric(v);
        n++;
        if (spread) addSpread(x, n);
        if (totals) addFloat(sum, x);
        run = x === last ? run + 1 : 1;
        last = x;
      }
      if (op === "count") return end - start < this.minimum ? null : n;
      if (n < this.minimum) return null;
      if (op === "sum") return floatResult(sum);
      if (n === 0) return null;
      if (op === "mean") return run >= n ? last : floatResult(sum, n);
      if (n <= ddof) return null;
      const variance = Math.max(0, m2) / (n - ddof);
      return op === "std" ? Math.sqrt(variance) * unit : variance * unit * unit;
    });
    return out;
  }
  private integerSum() {
    const values = this.source.values;
    let start = 0,
      end = 0,
      count = 0,
      total = 0n;
    return this.source.map((_, i) => {
      const stop = i + 1 + this.offset;
      while (start < stop - this.width) {
        const value = values[start++];
        if (value === null) continue;
        total -= exactInteger(value);
        count--;
      }
      while (end < stop && end < values.length) {
        const value = values[end++];
        if (value === null) continue;
        total += exactInteger(value);
        count++;
      }
      return count < this.minimum ? null : total;
    });
  }
  sum() {
    const result = this.source.values.some((v) => typeof v === "bigint")
      ? this.integerSum()
      : this.compute("sum");
    return result as Series<IntegerResult<T> | 0 | null>;
  }
  mean() {
    return this.compute("mean");
  }
  private extreme(op: "min" | "max") {
    const values = this.source.values;
    const read = (i: number) => {
      const v = values[i];
      return v === null || (typeof v === "number" && !Number.isFinite(v))
        ? null
        : numericOrBigint(v);
    };
    // The circular queue stores candidate positions in value order. Keep the
    // first equal observation so a tie between 5 and 5n retains its input type.
    const queue: number[] = [];
    let front = 0,
      size = 0,
      count = 0,
      start = 0,
      end = 0;
    return this.source.map((_, i) => {
      const stop = i + 1 + this.offset;
      const begin = Math.max(0, stop - this.width);
      while (start < begin) if (read(start++) !== null) count--;
      while (size && queue[front] < begin) {
        front = (front + 1) % this.width;
        size--;
      }
      while (end < stop && end < values.length) {
        const j = end++,
          x = read(j);
        if (x === null) continue;
        count++;
        while (size) {
          const last = read(queue[(front + size - 1) % this.width])!;
          if (op === "min" ? last <= x : last >= x) break;
          size--;
        }
        queue[(front + size) % this.width] = j;
        size++;
      }
      return count < this.minimum || !size ? null : read(queue[front]);
    }) as Series<IntegerResult<T> | null>;
  }
  min() {
    return this.extreme("min");
  }
  max() {
    return this.extreme("max");
  }
  count() {
    return this.compute("count");
  }
  std(ddof = 1) {
    return this.compute("std", ddof);
  }
  var(ddof = 1) {
    return this.compute("var", ddof);
  }
  median() {
    return this.quantile(0.5);
  }
  quantile(q: number) {
    const values = this.source.values;
    // The generic path validates types and q only in windows meeting minPeriods.
    if (
      !(q >= 0 && q <= 1) ||
      values.some(
        (v) => v != null && typeof v !== "number" && typeof v !== "boolean",
      )
    )
      return this.apply((s) => s.quantile(q));

    const window = new WindowQuantile(values.length, this.width, this.offset);
    let start = 0,
      end = 0;
    return this.source.map((_, i) => {
      const stop = i + 1 + this.offset;
      const begin = Math.max(0, stop - this.width);
      while (start < begin) {
        const row = start++;
        const v = values[row];
        if (v != null && Number.isFinite(+v)) {
          window.remove(row);
        }
      }
      while (end < stop && end < values.length) {
        const row = end++;
        const v = values[row];
        if (v != null && Number.isFinite(+v)) {
          window.add(row, +v);
        }
      }
      return window.result(q, this.minimum);
    });
  }
  apply(fn: (window: Series) => number | null) {
    return this.source.map((_, i) => {
      const stop = i + 1 + this.offset;
      const s = this.source
        .slice(Math.max(0, stop - this.width), stop)
        .map((v) => (typeof v === "number" && !Number.isFinite(v) ? null : v));
      return s.count() >= this.minimum ? fn(s) : null;
    });
  }
}

export function frameWindow<R extends object>(
  frame: DataFrame<R>,
  create: (column: Series) => Rolling,
) {
  type Numbers = { [K in keyof R]: number };
  type Extrema = { [K in keyof R]: IntegerResult<R[K]> };
  type Totals = { [K in keyof R]: IntegerResult<R[K]> | 0 };
  const run = <Result extends object = Numbers>(fn: (w: Rolling) => Series) =>
    frame.transform((s) => fn(create(s))) as DataFrame<Result>;
  return {
    sum: () => run<Totals>((w) => w.sum()),
    mean: () => run((w) => w.mean()),
    min: () => run<Extrema>((w) => w.min()),
    max: () => run<Extrema>((w) => w.max()),
    std: (ddof?: number) => run((w) => w.std(ddof)),
    var: (ddof?: number) => run((w) => w.var(ddof)),
    count: () => run((w) => w.count()),
    median: () => run((w) => w.median()),
    quantile: (q: number) => run((w) => w.quantile(q)),
  };
}

function weightedMean(a: number, wa: number, b: number, wb: number) {
  if (wa === 0 || a === b) {
    return b;
  }
  const total = wa + wb;
  let mean = (wa * a + wb * b) / total;
  const size = Math.max(Math.abs(a), Math.abs(b));
  if (!Number.isFinite(mean) || size < 2 ** -1022) {
    // The numerator can overflow, or subnormal inputs can round to zero
    // before division. Scale by a power of two to keep the weights intact.
    const scale = powerOfTwo(size);
    mean = ((wa * (a / scale) + wb * (b / scale)) / total) * scale;
  }
  // Rounding the products and the denominator can overshoot an endpoint.
  return Math.min(Math.max(a, b), Math.max(Math.min(a, b), mean));
}

export type EWMOptions = {
  alpha?: number;
  span?: number;
  com?: number;
  halflife?: number;
  minPeriods?: number;
  adjust?: boolean;
  ignoreNA?: boolean;
};
export class ExponentialWindow {
  private readonly source: Series;
  private readonly alpha: number;
  private readonly options: EWMOptions;
  constructor(source: Series, options: EWMOptions) {
    const { alpha, span, com, halflife } = options;
    if (
      [alpha, span, com, halflife].filter((v) => v !== undefined).length !== 1
    )
      throw new Error("Specify one decay parameter");
    const a =
      alpha ??
      (span !== undefined
        ? 2 / (span + 1)
        : com !== undefined
          ? 1 / (1 + com)
          : -Math.expm1(-Math.LN2 / halflife!));
    if (!(a > 0 && a <= 1) || (halflife !== undefined && halflife <= 0))
      throw new RangeError("Invalid decay parameter");
    integer(options.minPeriods ?? 0, 0);
    this.source = source;
    this.alpha = a;
    this.options = { ...options };
  }
  mean() {
    let value = 0,
      weight = 1,
      count = 0;
    const { adjust = true, ignoreNA = false, minPeriods = 0 } = this.options;
    const next = adjust ? 1 : this.alpha;
    return this.source.map((v) => {
      const valid = !isna(v) && Number.isFinite(numeric(v));
      if (count && (valid || !ignoreNA)) weight *= 1 - this.alpha;
      if (valid) {
        const x = numeric(v);
        value = count === 0 ? x : weightedMean(value, weight, x, next);
        weight = adjust && count ? weight + next : 1;
        count++;
      }
      return count >= Math.max(1, minPeriods) ? value : null;
    });
  }
}
