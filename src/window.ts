import { integer, isna, numeric } from "./core.js";
import { Series } from "./series.js";
import {
  exactInteger,
  type IntegerResult,
  powerOfTwo,
  sortedQuantile,
} from "./stats.js";

// Remove the oldest equal value and insert after existing ties, as in a stable sort.
function bound(sorted: number[], x: number, after: boolean) {
  let lo = 0,
    hi = sorted.length;
  while (lo < hi) {
    const mid = lo + Math.floor((hi - lo) / 2);
    if (sorted[mid] < x || (after && sorted[mid] === x)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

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
  private compute(
    op: "sum" | "count" | "mean" | "std" | "var" | "min" | "max",
    ddof = 1,
  ) {
    integer(ddof, 0);
    const values =
      op === "count"
        ? this.source.values
        : this.source.values.map((v) =>
            typeof v === "number" && !Number.isFinite(v) ? null : v,
          );
    let start = 0,
      end = 0,
      n = 0,
      sum = 0;
    const queue: number[] = [];
    let front = 0,
      last = NaN,
      run = 0,
      scale = 1,
      correction = 0;
    function add(x: number) {
      x /= scale;
      let t = sum + x;
      // Keep the sliding accumulator finite so outgoing terms can cancel.
      // Powers of two preserve the significand as the window changes scale.
      if (!Number.isFinite(t)) {
        scale *= 2;
        sum /= 2;
        correction /= 2;
        x /= 2;
        t = sum + x;
      }
      correction += Math.abs(sum) >= Math.abs(x) ? sum - t + x : x - t + sum;
      sum = t;
      if (scale > 1 && Math.abs(sum) < Number.MAX_VALUE / scale / 2) {
        sum *= scale;
        correction *= scale;
        scale = 1;
      }
    }
    const extreme = op === "min" || op === "max",
      totals = op === "sum" || op === "mean",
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
          sum = correction = 0;
          scale = 1;
          continue;
        }
        if (totals) add(-x);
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
      while (front < queue.length && queue[front] < begin) front++;
      while (end < stop) {
        const j = end++,
          v = values[j];
        if (isna(v)) continue;
        const x = op === "count" ? 0 : numeric(v);
        n++;
        if (spread) addSpread(x, n);
        if (totals) add(x);
        run = x === last ? run + 1 : 1;
        last = x;
        if (extreme) {
          while (
            front < queue.length &&
            (op === "min" ? 1 : -1) * (numeric(values[queue.at(-1)!]) - x) >= 0
          )
            queue.pop();
          queue.push(j);
        }
      }
      if (op === "count") return end - start < this.minimum ? null : n;
      if (n < this.minimum) return null;
      if (op === "sum") return (sum + correction) * scale;
      if (n === 0) return null;
      if (op === "mean")
        return run >= n ? last : ((sum + correction) / n) * scale;
      if (extreme) return numeric(values[queue[front]]);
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
  min() {
    return this.compute("min");
  }
  max() {
    return this.compute("max");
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

    const sorted: number[] = [];
    let start = 0,
      end = 0,
      ready = false;
    return this.source.map((_, i) => {
      const stop = i + 1 + this.offset;
      const begin = Math.max(0, stop - this.width);
      while (start < begin) {
        const v = values[start++];
        if (v == null || !Number.isFinite(+v)) continue;
        sorted.splice(bound(sorted, +v, false), 1);
      }
      while (end < stop && end < values.length) {
        const v = values[end++];
        if (v == null || !Number.isFinite(+v)) continue;
        if (ready) sorted.splice(bound(sorted, +v, true), 0, +v);
        else sorted.push(+v);
      }
      // Sort the initial window once, before the first lookup or removal.
      if (!ready && (sorted.length >= this.minimum || stop >= this.width)) {
        sorted.sort((a, b) => a - b);
        ready = true;
      }
      return sorted.length < this.minimum ? null : sortedQuantile(sorted, q);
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
        value = count === 0 ? x : (weight * value + next * x) / (weight + next);
        weight = adjust && count ? weight + next : 1;
        count++;
      }
      return count >= Math.max(1, minPeriods) ? value : null;
    });
  }
}
