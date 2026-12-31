import { addFloat, floatResult, type FloatSum } from "./float-sum.js";
import {
  align,
  buckets,
  clean,
  compare,
  compareValues,
  duplicates,
  dtype,
  equal,
  equalValues,
  integer,
  isna,
  key,
  lookup,
  makeIndex,
  maskPositions,
  notna,
  numeric,
  numericOrBigint,
  orderedPositions,
  position,
  range,
  reindexer,
  sameIndex,
  type Keep,
  type Label,
  type SortOptions,
} from "./core.js";
import {
  combineIntegers,
  covariance,
  exactInteger,
  quantile,
  reduce,
  type IntegerResult,
  type Interpolation,
  type ReduceOptions,
  type Reduction,
} from "./stats.js";
import { DateMethods, StringMethods, convert } from "./accessors.js";
import {
  ExponentialWindow,
  type EWMOptions,
  Rolling,
  type WindowOptions,
} from "./window.js";
import { DataFrame } from "./frame.js";

export interface SeriesOptions {
  index?: readonly Label[];
  name?: string;
  indexName?: string;
}
export type RankOptions = {
  method?: "average" | "min" | "max" | "first" | "dense";
  ascending?: boolean;
  pct?: boolean;
};
export type Mask = readonly (boolean | null)[] | Series<boolean>;
type ArithmeticResult<L, R> =
  NonNullable<L> extends bigint
    ? bigint
    : NonNullable<R> extends bigint
      ? bigint
      : IntegerResult<L | R>;
type AddResult<L, R> =
  NonNullable<R> extends string
    ? string
    : NonNullable<R> extends number | boolean | bigint
      ? ArithmeticResult<L, R>
      : number | string | bigint;

function hasBigInt(values: readonly unknown[]) {
  return values.some((v) => typeof v === "bigint");
}

export function maskValues(index: readonly Label[], mask: Mask) {
  if (!(mask instanceof Series)) return mask;
  const ix = reindexer(mask.index, index);
  if (ix.includes(-1)) throw new Error("Unalignable boolean mask");
  return ix.map((i) => mask.values[i]);
}
export class Series<T = unknown> implements Iterable<T | null> {
  readonly values: readonly (T | null)[];
  readonly index: readonly Label[];
  readonly name?: string;
  readonly indexName?: string;
  constructor(data: Iterable<T> = [], options: SeriesOptions = {}) {
    this.values = Object.freeze(Array.from(data, clean));
    this.index = makeIndex(this.values.length, options.index);
    this.name = options.name;
    this.indexName = options.indexName;
  }
  get length() {
    return this.values.length;
  }
  get size() {
    return this.length;
  }
  get shape(): [number] {
    return [this.length];
  }
  get empty() {
    return this.length === 0;
  }
  get dtype() {
    return dtype(this.values);
  }
  get str() {
    return new StringMethods(this);
  }
  get dt() {
    return new DateMethods(this);
  }
  [Symbol.iterator]() {
    return this.values[Symbol.iterator]();
  }
  toArray() {
    return [...this.values];
  }
  toList() {
    return this.toArray();
  }
  toJSON() {
    return this.toArray();
  }
  toFrame(name = this.name ?? "0"): DataFrame {
    return new DataFrame<Record<string, unknown>>(
      { [name]: this.values },
      { index: this.index, indexName: this.indexName },
    );
  }
  equals(other: Series) {
    return (
      sameIndex(this.index, other.index) && equal(this.values, other.values)
    );
  }
  rename(name: string) {
    return new Series<T>(this.values as readonly T[], {
      ...this.options(),
      name,
    });
  }
  private options(index = this.index): SeriesOptions {
    return { index, name: this.name, indexName: this.indexName };
  }
  iat(i: number) {
    return this.values[position(i, this.length)];
  }
  at(v: Label) {
    const hits = lookup(this.index, [v]);
    if (hits.length !== 1) throw new Error("Ambiguous label");
    return this.values[hits[0]];
  }
  take(indices: readonly number[]): Series<T> {
    const p = indices.map((i) => position(i, this.length));
    return new Series<T>(
      p.map((i) => this.values[i] as T),
      this.options(p.map((i) => this.index[i])),
    );
  }
  iloc(i: number): T | null;
  iloc(i: readonly number[]): Series<T>;
  iloc(i: number | readonly number[]) {
    return typeof i === "number" ? this.iat(i) : this.take(i);
  }
  loc(labels: readonly Label[]) {
    return this.take(lookup(this.index, labels));
  }
  slice(start?: number, end?: number) {
    return new Series<T>(
      this.values.slice(start, end) as T[],
      this.options(this.index.slice(start, end)),
    );
  }
  head(n = 5) {
    return this.slice(0, integer(n));
  }
  tail(n = 5) {
    return this.slice(n === 0 ? this.length : -integer(n));
  }
  reindex(index: readonly Label[], fillValue: T | null = null): Series<T> {
    const p = reindexer(this.index, index);
    return new Series<T>(
      p.map((i) => (i < 0 ? fillValue : this.values[i]) as T),
      this.options(index),
    );
  }
  filter(fn: Mask | ((v: T | null, i: number) => boolean)) {
    const mask =
      typeof fn === "function"
        ? this.values.map(fn)
        : maskValues(this.index, fn);
    return this.take(maskPositions(this.length, mask));
  }
  map<U>(fn: (value: T | null, i: number) => U): Series<U> {
    return new Series(this.values.map(fn), this.options());
  }
  apply<U>(fn: (value: T | null, i: number) => U) {
    return this.map(fn);
  }
  pipe<U>(fn: (s: this) => U) {
    return fn(this);
  }
  isna() {
    return this.map(isna);
  }
  notna() {
    return this.map(notna);
  }
  dropna() {
    return this.filter(notna);
  }
  fillna<U>(value: U) {
    return this.map((v) => v ?? value);
  }
  private propagate(reverse: boolean, limit = Infinity) {
    if (limit !== Infinity) integer(limit, 1);
    const vals = this.toArray();
    let last: T | null = null,
      n = 0;
    for (let j = 0; j < this.length; j++) {
      const i = reverse ? this.length - 1 - j : j;
      if (vals[i] !== null) {
        last = vals[i];
        n = 0;
      } else if (++n <= limit) vals[i] = last;
    }
    return new Series(vals, this.options());
  }
  ffill(limit?: number) {
    return this.propagate(false, limit);
  }
  bfill(limit?: number) {
    return this.propagate(true, limit);
  }
  interpolate() {
    const out = this.values.map((v) => (isna(v) ? null : numeric(v)));
    let prev = -1;
    for (let i = 0; i <= out.length; i++) {
      if (i < out.length && out[i] === null) continue;
      if (prev >= 0 && i > prev + 1) {
        const a = out[prev]!,
          b = i === out.length ? a : out[i]!,
          delta = b - a;
        for (let j = prev + 1; j < i; j++) {
          const t = (j - prev) / (i - prev);
          out[j] = Number.isFinite(delta) ? a + delta * t : a * (1 - t) + b * t;
        }
      }
      prev = i;
    }
    return new Series(out, this.options());
  }
  where<U>(mask: Mask, other: U | null = null) {
    const m = maskValues(this.index, mask);
    maskPositions(this.length, m);
    return this.map((v, i) => (m[i] ? v : other));
  }
  replace<U>(from: unknown, to: U) {
    return this.map((v) => (equal(v, from) ? to : v));
  }
  astype(
    type: Parameters<typeof convert>[1],
    errors: "raise" | "coerce" = "raise",
  ) {
    return this.map((v) => convert(v, type, errors));
  }
  unique() {
    return [...buckets(this.values).values()].map((g) => this.values[g[0]]);
  }
  nunique(dropna = true) {
    const seen = new Set<string>();
    for (const v of this.values) if (!dropna || v !== null) seen.add(key(v));
    return seen.size;
  }
  duplicated(keep: Keep = "first") {
    return new Series(duplicates(this.values, keep), this.options());
  }
  dropDuplicates(keep: Keep = "first") {
    const d = duplicates(this.values, keep);
    return this.filter((_, i) => !d[i]);
  }
  drop_duplicates(keep?: Keep) {
    return this.dropDuplicates(keep);
  }
  valueCounts(
    opts: {
      normalize?: boolean;
      dropna?: boolean;
      sort?: boolean;
      ascending?: boolean;
    } = {},
  ) {
    const groups = [...buckets(this.values).values()].filter(
      (g) => opts.dropna === false || notna(this.values[g[0]]),
    );
    if (opts.sort !== false)
      groups.sort((a, b) => (a.length - b.length) * (opts.ascending ? 1 : -1));
    const n = groups.reduce((s, g) => s + g.length, 0);
    return new Series(
      groups.map((g) => g.length / (opts.normalize ? n : 1)),
      {
        index: groups.map((g) => this.values[g[0]] as Label),
        name: opts.normalize ? "proportion" : "count",
        indexName: this.name,
      },
    );
  }
  value_counts(opts?: Parameters<Series<T>["valueCounts"]>[0]) {
    return this.valueCounts(opts);
  }
  isin(items: Iterable<unknown>) {
    const membershipKey = (v: unknown) =>
      key(typeof v === "number" && Number.isInteger(v) ? BigInt(v) : v);
    const set = new Set(Array.from(items, membershipKey));
    return this.map((v) => set.has(membershipKey(v)));
  }
  between(lo: unknown, hi: unknown) {
    if (isna(lo) || isna(hi)) return this.map(() => false);
    return this.map(
      (v) => notna(v) && compareValues(v, lo) >= 0 && compareValues(v, hi) <= 0,
    );
  }
  private binary(
    other: unknown,
    op: (a: unknown, b: unknown) => unknown,
    missing = false,
  ): Series<unknown> {
    const run = (a: unknown, b: unknown) =>
      !missing && (isna(a) || isna(b)) ? null : op(a, b);
    if (!(other instanceof Series)) return this.map((x) => run(x, other));
    const { index, l, r } = align(this.index, other.index);
    return new Series(
      l.map((i, k) => run(this.values[i], other.values[r[k]])),
      {
        index,
        name: this.name === other.name ? this.name : undefined,
        indexName:
          this.indexName === other.indexName ? this.indexName : undefined,
      },
    );
  }
  private arithmetic(
    other: unknown,
    ordinary: (a: unknown, b: unknown) => number | string,
    exact: (a: bigint, b: bigint) => bigint,
  ) {
    // Choose precision for the column before a number-only pair can round.
    const wide =
      typeof other === "bigint" ||
      hasBigInt(this.values) ||
      (other instanceof Series && hasBigInt(other.values));
    return this.binary(
      other,
      wide ? (a, b) => exact(exactInteger(a), exactInteger(b)) : ordinary,
    );
  }
  add<U>(other: U | Series<U>) {
    return this.arithmetic(
      other,
      (a, b) =>
        typeof a === "string" && typeof b === "string"
          ? a + b
          : numeric(a) + numeric(b),
      (a, b) => a + b,
    ) as Series<AddResult<T, U>>;
  }
  sub<U>(other: U | Series<U>) {
    return this.arithmetic(
      other,
      (a, b) => numeric(a) - numeric(b),
      (a, b) => a - b,
    ) as Series<ArithmeticResult<T, U>>;
  }
  mul<U>(other: U | Series<U>) {
    return this.arithmetic(
      other,
      (a, b) => numeric(a) * numeric(b),
      (a, b) => a * b,
    ) as Series<ArithmeticResult<T, U>>;
  }
  div(other: unknown) {
    return this.binary(
      other,
      (a, b) => numeric(a) / numeric(b),
    ) as Series<number>;
  }
  pow(other: unknown) {
    return this.binary(
      other,
      (a, b) => numeric(a) ** numeric(b),
    ) as Series<number>;
  }
  mod(other: unknown) {
    return this.binary(other, (a, b) => {
      const divisor = numeric(b);
      const remainder = numeric(a) % divisor;
      if (remainder === 0) return 0;
      // Adding a much larger divisor can erase an already correct remainder.
      return remainder < 0 === divisor < 0 ? remainder : remainder + divisor;
    }) as Series<number>;
  }
  eq(other: unknown) {
    return this.binary(
      other,
      (a, b) => notna(a) && notna(b) && equalValues(a, b),
      true,
    ) as Series<boolean>;
  }
  ne(other: unknown) {
    return this.eq(other).map((v) => !v);
  }
  private relation(other: unknown, fn: (c: number) => boolean) {
    return this.binary(
      other,
      (a, b) => notna(a) && notna(b) && fn(compareValues(a, b)),
      true,
    ) as Series<boolean>;
  }
  gt(other: unknown) {
    return this.relation(other, (c) => c > 0);
  }
  ge(other: unknown) {
    return this.relation(other, (c) => c >= 0);
  }
  lt(other: unknown) {
    return this.relation(other, (c) => c < 0);
  }
  le(other: unknown) {
    return this.relation(other, (c) => c <= 0);
  }
  and(other: unknown) {
    return this.binary(other, (a, b) => Boolean(a && b)) as Series<boolean>;
  }
  or(other: unknown) {
    return this.binary(other, (a, b) => Boolean(a || b)) as Series<boolean>;
  }
  abs() {
    return this.map((v) => {
      if (v === null) return null;
      if (typeof v === "bigint") return v < 0n ? -v : v;
      return Math.abs(numeric(v));
    }) as Series<IntegerResult<T> | null>;
  }
  clip(lower = -Infinity, upper = Infinity) {
    return this.map((v) =>
      v === null ? null : Math.max(lower, Math.min(upper, numeric(v))),
    );
  }
  round(decimals = 0) {
    const scale = 10 ** integer(decimals);
    return this.map((v) => {
      if (v === null) return null;
      const x = numeric(v) * scale,
        f = Math.floor(x);
      return (x - f === 0.5 && f % 2 === 0 ? f : Math.round(x)) / scale;
    });
  }
  agg(op: Reduction, opts?: ReduceOptions) {
    return reduce(this.values, op, opts);
  }
  count() {
    return this.agg("count") as number;
  }
  sum(opts?: ReduceOptions) {
    return this.agg("sum", opts) as
      | (NonNullable<T> extends number | boolean
          ? number
          : NonNullable<T> extends string
            ? string | 0
            : NonNullable<T> extends bigint
              ? bigint | 0
              : NonNullable<T> extends number | bigint
                ? number | bigint
                : number | string | bigint)
      | null;
  }
  prod(opts?: ReduceOptions) {
    return this.agg("prod", opts) as number | bigint | null;
  }
  mean(opts?: ReduceOptions) {
    return this.agg("mean", opts) as number | null;
  }
  median(opts?: ReduceOptions) {
    return this.agg("median", opts) as number | null;
  }
  min(opts?: ReduceOptions) {
    return this.agg("min", opts) as T | null;
  }
  max(opts?: ReduceOptions) {
    return this.agg("max", opts) as T | null;
  }
  std(ddof = 1) {
    return this.agg("std", { ddof }) as number | null;
  }
  var(ddof = 1) {
    return this.agg("var", { ddof }) as number | null;
  }
  any() {
    return this.values.some(Boolean);
  }
  all() {
    return this.values.filter(notna).every(Boolean);
  }
  quantile(q = 0.5, interpolation?: Interpolation) {
    return quantile(this.values, q, interpolation);
  }
  private paired(
    other: Series,
    corr: boolean,
    ddof: number,
    minPeriods: number,
  ) {
    const { l, r } = align(this.index, other.index, "inner");
    return covariance(
      l.map((i) => this.values[i]),
      r.map((i) => other.values[i]),
      corr,
      ddof,
      minPeriods,
    );
  }
  corr(other: Series, minPeriods = 1) {
    return this.paired(other, true, 1, minPeriods);
  }
  cov(other: Series, ddof = 1, minPeriods = 1) {
    return this.paired(other, false, ddof, minPeriods);
  }
  describe() {
    return new Series(
      [
        this.count(),
        this.mean(),
        this.std(),
        this.min(),
        this.quantile(0.25),
        this.median(),
        this.quantile(0.75),
        this.max(),
      ],
      {
        index: ["count", "mean", "std", "min", "25%", "50%", "75%", "max"],
        name: this.name,
      },
    );
  }
  private ordered(opts: SortOptions, n: number) {
    return this.take(
      orderedPositions(this.length, n, (a, b) =>
        compareValues(this.values[a], this.values[b], opts),
      ),
    );
  }
  sortValues(opts: SortOptions = {}) {
    return this.ordered(opts, this.length);
  }
  sort_values(opts?: SortOptions) {
    return this.sortValues(opts);
  }
  sortIndex(opts: SortOptions = {}) {
    return this.take(
      range(this.length).sort((a, b) =>
        compare(this.index[a], this.index[b], opts),
      ),
    );
  }
  nlargest(n = 5) {
    return this.ordered({ ascending: false }, n);
  }
  nsmallest(n = 5) {
    return this.ordered({}, n);
  }
  rank(opts: RankOptions = {}) {
    const pos = range(this.length)
      .filter((i) => notna(this.values[i]))
      .sort((i, j) => compareValues(this.values[i], this.values[j], opts));
    const ranks = Array<number | null>(this.length).fill(null);
    let dense = 0;
    for (let i = 0; i < pos.length;) {
      let j = i + 1;
      while (
        j < pos.length &&
        equalValues(this.values[pos[i]], this.values[pos[j]])
      )
        j++;
      dense++;
      for (let k = i; k < j; k++)
        ranks[pos[k]] =
          opts.method === "first"
            ? k + 1
            : opts.method === "min"
              ? i + 1
              : opts.method === "max"
                ? j
                : opts.method === "dense"
                  ? dense
                  : (i + 1 + j) / 2;
      i = j;
    }
    return new Series(
      ranks.map((v) =>
        v === null
          ? null
          : v / (opts.pct ? (opts.method === "dense" ? dense : pos.length) : 1),
      ),
      this.options(),
    );
  }
  shift(periods = 1, fillValue: T | null = null) {
    integer(periods);
    return this.map((_, i) =>
      i - periods < 0 || i - periods >= this.length
        ? fillValue
        : this.values[i - periods],
    );
  }
  diff(periods = 1) {
    return this.sub(this.shift(periods));
  }
  pctChange(periods = 1) {
    return this.div(this.shift(periods)).sub(1);
  }
  pct_change(periods = 1) {
    return this.pctChange(periods);
  }
  private cumulative<N extends number | bigint>(
    read: (value: unknown) => N,
    fn: (a: N, b: N) => N,
  ) {
    let acc: N | undefined;
    return this.map((v) => {
      if (isna(v)) return null;
      const x = read(v);
      acc = acc === undefined ? x : fn(acc, x);
      return acc;
    });
  }
  private runningTotal(op: "sum" | "prod") {
    // Choose the unit before accumulating so a late bigint keeps the full prefix.
    if (hasBigInt(this.values)) {
      let total = op === "sum" ? 0n : 1n;
      return this.map((v) => {
        if (v === null) return null;
        total = combineIntegers(op, total, v);
        return total;
      });
    }
    if (op === "prod") return this.cumulative(numeric, (a, b) => a * b);
    const state: FloatSum = {};
    return this.map((v) => {
      if (v === null) return null;
      addFloat(state, numeric(v));
      return floatResult(state);
    });
  }
  cumsum() {
    return this.runningTotal("sum") as Series<IntegerResult<T> | null>;
  }
  cumprod() {
    return this.runningTotal("prod") as Series<IntegerResult<T> | null>;
  }
  cummax() {
    return this.cumulative(numericOrBigint, (a, b) =>
      typeof a === "number" && typeof b === "number"
        ? Math.max(a, b)
        : a >= b
          ? a
          : b,
    ) as Series<IntegerResult<T> | null>;
  }
  cummin() {
    return this.cumulative(numericOrBigint, (a, b) =>
      typeof a === "number" && typeof b === "number"
        ? Math.min(a, b)
        : a <= b
          ? a
          : b,
    ) as Series<IntegerResult<T> | null>;
  }
  ewm(options: EWMOptions): ExponentialWindow {
    return new ExponentialWindow(this, options);
  }
  rolling(window: number, opts?: WindowOptions): Rolling<T> {
    return new Rolling(this, window, opts);
  }
  expanding(minPeriods = 1): Rolling<T> {
    return new Rolling(this, Math.max(1, this.length, minPeriods), {
      minPeriods,
    });
  }
}
