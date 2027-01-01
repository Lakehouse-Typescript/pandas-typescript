import { Resampler, type Frequency, type ResampleOptions } from "./resample.js";
import {
  assertLength,
  clean,
  compare,
  distinct,
  duplicatedRows,
  duplicates,
  equal,
  integer,
  isna,
  keptPositions,
  label,
  lookup,
  makeIndex,
  maskPositions,
  names,
  notna,
  orderedPositions,
  position,
  range,
  reindexer,
  sameIndex,
  uniquePosition,
  type DType,
  type Keep,
  type Label,
  type Names,
  type Row,
  type SortOptions,
} from "./core.js";
import { Series, maskValues, type Mask } from "./series.js";
import {
  binaryFrame,
  join,
  type JoinOptions,
  type Operand,
} from "./operations.js";
import { GroupBy, type GroupOptions } from "./group.js";
import { merge, type MergeOptions } from "./merge.js";
import { mergeAsOf, type MergeAsOfOptions } from "./asof.js";
import {
  melt,
  pivot,
  pivotTable,
  type MeltOptions,
  type PivotOptions,
  type PivotTableOptions,
} from "./reshape.js";
import { writeCSV, type CSVWriteOptions } from "./io.js";
import { covariance, type Reduction, type ReduceOptions } from "./stats.js";
import { frameWindow, type WindowOptions } from "./window.js";
import {
  matrixColumns,
  matrixValue,
  packColumns,
  validateFill,
  type MaskedMatrixReader,
  type MaskedMatrixView,
  type MatrixReader,
  type MatrixView,
  type MatrixViewOptions,
} from "./matrix.js";

type ColumnInput<T> =
  | ArrayLike<T>
  | (Iterable<T> & { readonly length: number })
  | Series<T>;
export type Columns<R extends object> = {
  [K in keyof R]: ColumnInput<R[K]>;
};
// An index signature describes possible column names, including absent keys.
export type RecordOf<R> = {
  [K in keyof R]: Record<never, never> extends Record<K, unknown>
    ? R[K] | null | undefined
    : NonNullable<R[K]> | null;
};
export type FrameOptions = {
  index?: readonly Label[];
  columns?: readonly string[];
  indexName?: string;
  indexNames?: readonly string[];
};
export type QueryColumns = readonly (string | { readonly name: string })[];
/** The collected rows and ordered column names of a SQL query. */
export interface QueryResult<
  R extends object = object,
  C extends QueryColumns = QueryColumns,
> {
  readonly columns: C;
  readonly rows: readonly R[];
}
type ColumnLabel<C> = C extends { readonly name: infer N extends string }
  ? N
  : C & string;
type Slots<C> = keyof C & `${number}`;

// A choice in one slot supplies just one name. Keep fixed siblings required.
type FixedLabel<N extends string, All = N> = N extends unknown
  ? [All] extends [N]
    ? Record<never, never> extends Record<N, unknown>
      ? never
      : N
    : never
  : never;
type CellAt<R extends readonly unknown[], I> = [R] extends [never]
  ? unknown
  : I extends keyof R
    ? R[I]
    : R[number];
type PositionalRow<
  C extends QueryColumns,
  R extends readonly unknown[],
> = C extends QueryColumns
  ? {
      [I in Slots<C> as FixedLabel<ColumnLabel<C[I]>>]: CellAt<R, I>;
    } & (number extends C["length"]
      ? Partial<Record<ColumnLabel<C[number]>, CellAt<R, number>>>
      : string extends ColumnLabel<C[number]>
        ? Partial<Record<string, CellAt<R, number>>>
        : { [I in Slots<C> as ColumnLabel<C[I]>]?: CellAt<R, I> })
  : never;

// A variadic tuple exposes indexed keys for its prefix only.
type FixedSuffix<
  C extends readonly string[],
  Found extends string = never,
> = C extends readonly [
  ...infer Rest extends string[],
  infer Last extends string,
]
  ? FixedSuffix<Rest, Found | FixedLabel<Last>>
  : Found;
type FixedKeys<C extends readonly string[]> =
  | {
      [I in Slots<C>]: FixedLabel<C[I]>;
    }[Slots<C>]
  | (number extends C["length"] ? FixedSuffix<C> : never);
type Selected<R, C extends readonly string[]> = C extends readonly string[]
  ? Required<Pick<R, keyof R & FixedKeys<C>>> &
      Partial<Pick<R, keyof R & C[number]>>
  : never;
type QueryRecord<Q extends QueryResult> =
  Q extends QueryResult<infer R>
    ? [R] extends [readonly unknown[]]
      ? PositionalRow<Q["columns"], R>
      : R
    : never;
export type DropNAOptions = {
  subset?: Names;
  how?: "any" | "all";
  thresh?: number;
};
export type SortByOptions = Omit<SortOptions, "ascending"> & {
  ascending?: boolean | readonly boolean[];
};
type Input =
  | Series
  | readonly unknown[]
  | string
  | number
  | boolean
  | bigint
  | Date
  | null;
type Unwrap<T> = T extends (...args: never[]) => infer U
  ? Unwrap<U>
  : T extends Series<infer V> | readonly (infer V)[]
    ? V
    : T;

function recordColumns(rows: readonly object[]) {
  const names = new Set<string>();
  rows.forEach((row) => {
    for (const name of Object.keys(row)) {
      names.add(name);
    }
  });
  return [...names];
}

function recordValues(rows: readonly object[], name: string) {
  // Column discovery skips gaps, but each gap still needs a cell at its position.
  const values = new Array<unknown>(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    values[i] =
      row !== undefined && Object.hasOwn(row, name)
        ? clean((row as Row)[name])
        : null;
  }
  return values;
}

export class DataFrame<R extends object = Row> {
  readonly columns: readonly string[];
  readonly index: readonly Label[];
  readonly indexNames: readonly string[];
  readonly #data = new Map<string, readonly unknown[]>();
  constructor(data?: readonly R[], options?: FrameOptions);
  constructor(data: Columns<R>, options?: FrameOptions);
  constructor(
    data: readonly R[] | Columns<R> = [],
    options: FrameOptions = {},
  ) {
    const rows = Array.isArray(data) ? (data as readonly R[]) : undefined;
    const source = data as Record<string, ColumnInput<unknown>>;
    if (rows && rows.some((r) => !r || typeof r !== "object"))
      throw new TypeError("Expected row records");
    const keys = rows
      ? (options.columns ?? recordColumns(rows))
      : Object.keys(data);
    if (!rows)
      for (const c of keys) {
        const col = source[c];
        if (
          col === null ||
          typeof col !== "object" ||
          !Number.isSafeInteger(col.length) ||
          col.length < 0
        )
          throw new TypeError("Expected an array or Series for column " + c);
      }
    this.columns = Object.freeze([...distinct(options.columns ?? keys)]);
    this.indexNames = Object.freeze([
      ...(options.indexNames ??
        (options.indexName !== undefined ? [options.indexName] : [])),
    ]);
    let index = options.index;
    if (!rows && !index) {
      const series = this.columns
        .map((c) => source[c])
        .filter((v) => v instanceof Series);
      if (series.length) {
        index = series[0].index;
        if (series.some((s) => !sameIndex(s.index, index!))) {
          const all = series.flatMap((s) => s.index);
          const dupe = duplicates(all);
          index = all.filter((_, i) => !dupe[i]).sort((a, b) => compare(a, b));
        }
      }
    }
    const first = this.columns.find((c) => Object.hasOwn(source, c)) ?? keys[0];
    const n =
      rows?.length ??
      index?.length ??
      (first === undefined ? 0 : source[first].length);
    this.index = makeIndex(n, index);
    if (
      this.indexNames.length > 1 &&
      this.index.some(
        (x) => !Array.isArray(x) || x.length !== this.indexNames.length,
      )
    )
      throw new Error("Index level count mismatch");
    for (const c of this.columns) {
      let values: readonly unknown[];
      if (rows) {
        values = recordValues(rows, c);
      } else if (!Object.hasOwn(source, c)) {
        values = Array(n).fill(null);
      } else {
        const col = source[c];
        assertLength(col instanceof Series ? n : col.length, n);
        values =
          col instanceof Series
            ? col.reindex(this.index).values
            : Array.from(col, clean);
        assertLength(values.length, n);
      }
      this.#data.set(c, Object.freeze(values));
    }
  }
  static fromRecords<T extends object>(
    rows: readonly T[],
    options?: FrameOptions,
  ) {
    return new DataFrame<T>(rows, options);
  }
  static fromQueryResult<const Q extends QueryResult>(
    result: Q,
  ): DataFrame<QueryRecord<Q>>;
  static fromQueryResult({ columns, rows }: QueryResult) {
    if (!Array.isArray(columns) || !Array.isArray(rows))
      throw new TypeError("Expected query columns and rows as arrays");
    const names = distinct(
      Array.from(columns, (c) => (typeof c === "string" ? c : c?.name)),
    );
    if (names.includes(""))
      throw new TypeError("Expected nonempty column names");
    const positional = Array.isArray(rows[0]);
    for (const [i, row] of rows.entries()) {
      if (!row || typeof row !== "object" || Array.isArray(row) !== positional)
        throw new TypeError(
          "Expected consistently named or positional query rows",
        );
      if (
        (positional ? row.length : Object.keys(row).length) !== names.length ||
        names.some((name, j) => {
          const key = positional ? j : name;
          return !Object.hasOwn(row, key) || row[key] === undefined;
        })
      )
        throw new RangeError(`Expected one value per column in query row ${i}`);
    }
    return positional
      ? DataFrame.fromRows(rows, names)
      : new DataFrame(rows, { columns: names });
  }
  static fromColumns<T extends object>(
    cols: Columns<T>,
    options?: FrameOptions,
  ) {
    return new DataFrame<T>(cols, options);
  }
  /** Read a rank-2 logical view or a packed row-major matrix into owned columns. */
  static fromMatrixView<K extends string>(
    view: MatrixReader | MatrixView | MaskedMatrixView | MaskedMatrixReader,
    names: readonly K[],
    options: Omit<FrameOptions, "columns"> = {},
  ): DataFrame<Record<K, number>> {
    const { data, columns, rows } = matrixColumns(
      view,
      names,
      options.index?.length,
    );
    return new DataFrame<Record<K, number>>(data as Columns<Record<K, number>>, {
      ...options,
      columns,
      index: options.index ?? (columns.length ? undefined : range(rows)),
    });
  }
  static fromRows(
    rows: readonly (readonly unknown[])[],
    columns: readonly string[],
    options: FrameOptions = {},
  ): DataFrame {
    rows.forEach((r) => assertLength(r.length, columns.length));
    return new DataFrame<Row>(
      Object.fromEntries(columns.map((c, i) => [c, rows.map((r) => r[i])])),
      { ...options, columns, index: options.index ?? range(rows.length) },
    );
  }
  get length() {
    return this.index.length;
  }
  get shape(): [number, number] {
    return [this.length, this.columns.length];
  }
  get size() {
    return this.length * this.columns.length;
  }
  get empty() {
    return this.size === 0;
  }
  get indexName() {
    return this.indexNames[0];
  }
  get dtypes(): Record<string, DType> {
    return Object.fromEntries(
      this.columns.map((c) => [c, this.column(c).dtype]),
    );
  }
  get values() {
    const data = this.columns.map((c) => this.raw(c));
    return Array.from({ length: this.length }, (_, i) => data.map((col) => col[i]));
  }
  /** Copy numeric features in column order. Supply naValue to carry missing cells into an imputer. */
  toMatrix(
    columns: readonly string[] = this.columns,
    { naValue }: { naValue?: number } = {},
  ): number[][] {
    validateFill(naValue);
    const data = distinct(columns).map((c) => this.raw(c));
    const rows = new Array<number[]>(this.length);
    for (let i = 0; i < this.length; i++) {
      const row = new Array<number>(data.length);
      for (let j = 0; j < data.length; j++) {
        row[j] = matrixValue(data[j][i], columns[j], i, naValue);
      }
      rows[i] = row;
    }
    return rows;
  }
  /** Copy numeric features into one independent, row-major floating-point buffer. */
  toMatrixView(
    columns: readonly string[] | undefined,
    options: MatrixViewOptions & { dtype: "float32" },
  ): MatrixView<Float32Array>;
  toMatrixView(
    columns?: readonly string[],
    options?: MatrixViewOptions & { dtype?: "float64" },
  ): MatrixView<Float64Array>;
  toMatrixView(
    columns?: readonly string[],
    options?: MatrixViewOptions,
  ): MatrixView;
  toMatrixView(
    columns: readonly string[] = this.columns,
    options: MatrixViewOptions = {},
  ): MatrixView {
    const selected = distinct([...columns]);
    return packColumns(
      this.length,
      selected,
      selected.map((name) => this.raw(name)),
      options,
    );
  }
  /** Pack numeric features and a separate byte mask for NumPy masked arrays. */
  toMaskedMatrix(
    columns: readonly string[] | undefined,
    options: { dtype: "float32" },
  ): MaskedMatrixView<Float32Array>;
  toMaskedMatrix(
    columns?: readonly string[],
    options?: { dtype?: "float64" },
  ): MaskedMatrixView<Float64Array>;
  toMaskedMatrix(
    columns?: readonly string[],
    options?: Pick<MatrixViewOptions, "dtype">,
  ): MaskedMatrixView;
  toMaskedMatrix(
    columns: readonly string[] = this.columns,
    { dtype }: Pick<MatrixViewOptions, "dtype"> = {},
  ): MaskedMatrixView {
    const selected = distinct([...columns]);
    const source = selected.map((name) => this.raw(name));
    const mask = new Uint8Array(integer(this.length * selected.length, 0));
    const values = packColumns(this.length, selected, source, { dtype }, mask);
    return { ...values, mask };
  }
  raw(c: string) {
    const data = this.#data.get(c);
    if (!data) throw new Error("Unknown column: " + c);
    return data;
  }
  private options(index = this.index): FrameOptions {
    return { index, columns: this.columns, indexNames: this.indexNames };
  }
  column(c: string): Series {
    return new Series(this.raw(c), {
      index: this.index,
      name: c,
      indexName: this.indexName,
    });
  }
  get<K extends keyof R & string>(c: K) {
    return this.column(c) as Series<NonNullable<R[K]>>;
  }
  row(i: number): RecordOf<R> {
    const p = position(i, this.length);
    return Object.fromEntries(
      this.columns.map((c) => [c, this.raw(c)[p]]),
    ) as RecordOf<R>;
  }
  toRecords() {
    return range(this.length).map((i) => this.row(i));
  }
  toJSON() {
    return this.toRecords();
  }
  toDict() {
    return Object.fromEntries(this.columns.map((c) => [c, [...this.raw(c)]]));
  }
  toCSV(options?: CSVWriteOptions) {
    return writeCSV(this, options);
  }
  to_csv(options?: CSVWriteOptions) {
    return this.toCSV(options);
  }
  equals(other: DataFrame<object>) {
    return (
      equal(this.columns, other.columns) &&
      sameIndex(this.index, other.index) &&
      this.columns.every((c) => equal(this.raw(c), other.raw(c)))
    );
  }
  *iterrows(): IterableIterator<[Label, RecordOf<R>]> {
    for (let i = 0; i < this.length; i++) yield [this.index[i], this.row(i)];
  }
  at<K extends keyof R & string>(v: Label, c: K) {
    const value = this.raw(c)[uniquePosition(this.index, v)] as R[K];
    return clean(value);
  }
  iat(i: number, j: number) {
    return this.raw(this.columns[position(j, this.columns.length)])[
      position(i, this.length)
    ];
  }
  take(indices: readonly number[]): DataFrame<R> {
    const p = indices.map((i) => position(i, this.length));
    return new DataFrame<R>(
      Object.fromEntries(
        this.columns.map((c) => {
          const col = this.raw(c);
          return [c, p.map((i) => col[i])];
        }),
      ) as unknown as Columns<R>,
      this.options(p.map((i) => this.index[i])),
    );
  }
  iloc(i: number): RecordOf<R>;
  iloc(i: readonly number[]): DataFrame<R>;
  iloc(i: number | readonly number[]) {
    return typeof i === "number" ? this.row(i) : this.take(i);
  }
  loc(labels: readonly Label[]) {
    return this.take(lookup(this.index, labels));
  }
  slice(start?: number, end?: number) {
    return new DataFrame<R>(
      Object.fromEntries(
        this.columns.map((c) => [c, this.raw(c).slice(start, end)]),
      ) as unknown as Columns<R>,
      this.options(this.index.slice(start, end)),
    );
  }
  head(n = 5) {
    return this.slice(0, integer(n));
  }
  tail(n = 5) {
    return this.slice(n === 0 ? this.length : -integer(n));
  }
  select<const C extends readonly (keyof R & string)[]>(
    cols: C,
  ): DataFrame<Selected<R, C>> {
    return new DataFrame<Selected<R, C>>(
      Object.fromEntries(
        cols.map((c) => [c, this.raw(c)]),
      ) as unknown as Columns<Selected<R, C>>,
      { ...this.options(), columns: cols },
    );
  }
  drop(cols: Names): DataFrame {
    const remove = new Set(names(cols));
    for (const c of remove) this.raw(c);
    const columns = this.columns.filter((c) => !remove.has(c));
    return new DataFrame<Row>(this.toDict(), { ...this.options(), columns });
  }
  rename(mapping: Record<string, string>): DataFrame {
    const cols = this.columns.map((c) =>
      Object.hasOwn(mapping, c) ? mapping[c] : c,
    );
    return new DataFrame<Row>(
      Object.fromEntries(this.columns.map((c, i) => [cols[i], this.raw(c)])),
      { ...this.options(), columns: cols },
    );
  }
  setIndex(
    by: Names,
    opts: { drop?: boolean; verifyIntegrity?: boolean } = {},
  ): DataFrame {
    const cols = names(by);
    distinct(cols);
    if (!cols.length) throw new Error("Expected index column");
    const data = cols.map((c) => this.raw(c));
    const index = range(this.length).map((i) =>
      label(data.length === 1 ? data[0][i] : data.map((v) => v[i])),
    );
    if (opts.verifyIntegrity && duplicates(index).some(Boolean))
      throw new Error("Duplicate index");
    return new DataFrame<Row>(this.toDict(), {
      index,
      indexNames: cols,
      columns: this.columns.filter(
        (c) => opts.drop === false || !cols.includes(c),
      ),
    });
  }
  set_index(by: Names, opts?: { drop?: boolean; verifyIntegrity?: boolean }) {
    return this.setIndex(by, opts);
  }
  resetIndex(opts: { drop?: boolean; name?: string } = {}): DataFrame {
    const idx = opts.drop
      ? []
      : this.indexNames.length
        ? [...this.indexNames]
        : [this.columns.includes("index") ? "level_0" : "index"];
    if (opts.name && idx.length === 1) idx[0] = opts.name;
    const columns = [...idx, ...this.columns];
    const data = Object.fromEntries(
      idx.map((c, j) => [
        c,
        this.index.map((v) =>
          idx.length === 1 ? v : (v as readonly unknown[])[j],
        ),
      ]),
    );
    return new DataFrame<Row>(
      { ...data, ...this.toDict() },
      { columns, index: range(this.length) },
    );
  }
  reset_index(opts?: { drop?: boolean; name?: string }) {
    return this.resetIndex(opts);
  }
  reindex(index: readonly Label[], fillValue: unknown = null): DataFrame {
    const ix = reindexer(this.index, index);
    return new DataFrame<Row>(
      Object.fromEntries(
        this.columns.map((c) => [
          c,
          ix.map((i) => (i < 0 ? fillValue : this.raw(c)[i])),
        ]),
      ),
      this.options(index),
    );
  }
  filter(predicate: Mask | ((row: RecordOf<R>, i: number) => boolean)) {
    const mask =
      typeof predicate === "function"
        ? range(this.length).map((i) => predicate(this.row(i), i))
        : maskValues(this.index, predicate);
    return this.take(maskPositions(this.length, mask));
  }
  query(fn: (row: RecordOf<R>, i: number) => boolean) {
    return this.filter(fn);
  }
  assign<A extends Record<string, Input | ((frame: DataFrame<R>) => Input)>>(
    items: A,
  ): DataFrame<Omit<R, keyof A> & { [K in keyof A]: Unwrap<A[K]> }> {
    let result: DataFrame<R> = this;
    for (const [c, item] of Object.entries(items)) {
      const x = typeof item === "function" ? item(result) : item;
      const values =
        x instanceof Series
          ? x.reindex(this.index).values
          : Array.isArray(x)
            ? x
            : Array(this.length).fill(x);
      const columns = result.columns.includes(c)
        ? result.columns
        : [...result.columns, c];
      result = new DataFrame<R>(
        { ...result.toDict(), [c]: values } as unknown as Columns<R>,
        { ...this.options(), columns },
      );
    }
    return result as unknown as DataFrame<
      Omit<R, keyof A> & { [K in keyof A]: Unwrap<A[K]> }
    >;
  }
  pipe<U>(fn: (df: this) => U) {
    return fn(this);
  }
  apply<U>(fn: (s: Series, name: string) => U) {
    return new Series(
      this.columns.map((c) => fn(this.column(c), c)),
      { index: this.columns },
    );
  }
  applyRows<U>(fn: (row: RecordOf<R>, i: number) => U) {
    return new Series(
      range(this.length).map((i) => fn(this.row(i), i)),
      { index: this.index, indexName: this.indexName },
    );
  }
  transform(fn: (s: Series, c: string) => Series): DataFrame {
    return new DataFrame<Row>(
      Object.fromEntries(this.columns.map((c) => [c, fn(this.column(c), c)])),
      this.options(),
    );
  }
  map(fn: (value: unknown, column: string) => unknown) {
    return this.transform((s, c) => s.map((x) => fn(x, c)));
  }
  isna() {
    return this.map(isna);
  }
  notna() {
    return this.map(notna);
  }
  fillna(value: unknown) {
    const mapping =
      value !== null &&
      typeof value === "object" &&
      !(value instanceof Date) &&
      !Array.isArray(value);
    return this.map(
      (x, c) =>
        x ??
        (mapping
          ? Object.hasOwn(value as object, c)
            ? (value as Row)[c]
            : null
          : value),
    );
  }
  ffill(limit?: number) {
    return this.transform((s) => s.ffill(limit));
  }
  bfill(limit?: number) {
    return this.transform((s) => s.bfill(limit));
  }
  dropna(opts: DropNAOptions = {}) {
    const cols = (
      opts.subset === undefined ? this.columns : names(opts.subset)
    ).map((c) => this.raw(c));
    const thresh = integer(
      opts.thresh ?? (opts.how === "all" ? 1 : cols.length),
      0,
    );
    return this.take(
      range(this.length).filter(
        (i) => cols.reduce((n, c) => n + Number(notna(c[i])), 0) >= thresh,
      ),
    );
  }
  private duplicateMask(subset: Names, keep: Keep) {
    const cols = names(subset).map((c) => this.raw(c));
    return duplicatedRows(this.length, cols, keep);
  }
  duplicated(subset: Names = this.columns, keep: Keep = "first") {
    return new Series(this.duplicateMask(subset, keep), {
      index: this.index,
      indexName: this.indexName,
    });
  }
  dropDuplicates(subset: Names = this.columns, keep: Keep = "first") {
    return this.take(keptPositions(this.duplicateMask(subset, keep)));
  }
  drop_duplicates(subset?: Names, keep?: Keep) {
    return this.dropDuplicates(subset, keep);
  }
  private ordered(by: Names, opts: SortByOptions, n: number) {
    const cols = names(by).map((c) => this.raw(c));
    const asc = Array.isArray(opts.ascending)
      ? opts.ascending
      : cols.map(() => opts.ascending ?? true);
    assertLength(asc.length, cols.length);
    const options = cols.map((_, k) => ({
      ascending: asc[k],
      naPosition: opts.naPosition,
    }));
    return this.take(orderedPositions(this.length, n, cols, options));
  }
  sortValues(by: Names, opts: SortByOptions = {}) {
    return this.ordered(by, opts, this.length);
  }
  sort_values(by: Names, opts?: SortByOptions) {
    return this.sortValues(by, opts);
  }
  sortIndex(opts?: SortOptions) {
    return this.take(
      range(this.length).sort((i, j) =>
        compare(this.index[i], this.index[j], opts),
      ),
    );
  }
  nlargest(n: number, by: Names) {
    return this.ordered(by, { ascending: false }, n);
  }
  nsmallest(n: number, by: Names) {
    return this.ordered(by, {}, n);
  }
  agg(op: Reduction, opts?: ReduceOptions) {
    return this.apply((s) => s.agg(op, opts));
  }
  count() {
    return this.agg("count");
  }
  sum(opts?: ReduceOptions) {
    return this.agg("sum", opts);
  }
  mean() {
    return this.agg("mean");
  }
  median() {
    return this.agg("median");
  }
  min() {
    return this.agg("min");
  }
  max() {
    return this.agg("max");
  }
  std(ddof = 1) {
    return this.agg("std", { ddof });
  }
  var(ddof = 1) {
    return this.agg("var", { ddof });
  }
  nunique() {
    return this.agg("nunique");
  }
  quantile(q = 0.5) {
    return this.apply((s) => s.quantile(q));
  }
  private numericColumns() {
    const types = this.dtypes;
    return this.columns.filter(
      (c) => types[c] === "number" || types[c] === "boolean",
    );
  }
  describe(): DataFrame {
    const cols = this.numericColumns();
    return new DataFrame<Row>(
      Object.fromEntries(cols.map((c) => [c, this.column(c).describe()])),
      { columns: cols },
    );
  }
  private pairwise(op: "corr" | "cov", minPeriods: number): DataFrame {
    const cols = this.numericColumns(),
      data = cols.map((c) => this.raw(c)),
      rows = cols.map(() => new Array<number | null>(cols.length));
    // Frame columns already share an index. Compute each aligned pair once.
    for (let i = 0; i < cols.length; i++) {
      for (let j = 0; j <= i; j++) {
        const value = covariance(data[i], data[j], op === "corr", 1, minPeriods);
        rows[i][j] = rows[j][i] = value;
      }
    }
    return DataFrame.fromRows(rows, cols, { index: cols });
  }
  corr(minPeriods = 1) {
    return this.pairwise("corr", minPeriods);
  }
  cov(minPeriods = 1) {
    return this.pairwise("cov", minPeriods);
  }
  shift(periods = 1) {
    return this.transform((s) => s.shift(periods));
  }
  diff(periods = 1) {
    return this.transform((s) => s.diff(periods));
  }
  pctChange(periods = 1) {
    return this.transform((s) => s.pctChange(periods));
  }
  cumsum() {
    return this.transform((s) => s.cumsum());
  }
  rolling(window: number, opts?: WindowOptions) {
    return frameWindow(this, (s) => s.rolling(window, opts));
  }
  expanding(minPeriods = 1) {
    return frameWindow(this, (s) => s.expanding(minPeriods));
  }
  add(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "add");
  }
  sub(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "sub");
  }
  mul(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "mul");
  }
  div(other: Operand): DataFrame {
    return binaryFrame(this, other, "div");
  }
  eq(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "eq");
  }
  ne(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "ne");
  }
  gt(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "gt");
  }
  ge(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "ge");
  }
  lt(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "lt");
  }
  le(other: Operand | bigint): DataFrame {
    return binaryFrame(this, other, "le");
  }
  join(other: DataFrame<object>, opts?: JoinOptions): DataFrame {
    return join(this, other, opts);
  }
  replace(from: unknown, to: unknown) {
    return this.transform((s) => s.replace(from, to));
  }
  abs() {
    return this.transform((s) => s.abs());
  }
  round(decimals = 0) {
    return this.transform((s) =>
      s.dtype === "number" ? s.round(decimals) : s,
    );
  }
  rank(opts?: Parameters<Series["rank"]>[0]) {
    return this.transform((s) => s.rank(opts));
  }
  selectDtypes(include: DType | readonly DType[]) {
    const types = this.dtypes,
      allowed = new Set(typeof include === "string" ? [include] : include);
    return new DataFrame<Row>(this.toDict(), {
      ...this.options(),
      columns: this.columns.filter((c) => allowed.has(types[c])),
    });
  }
  transpose(): DataFrame {
    return DataFrame.fromRows(
      this.columns.map((c) => this.raw(c)),
      this.index.map(String),
      { index: this.columns },
    );
  }
  get T() {
    return this.transpose();
  }
  explode(column: string, opts: { ignoreIndex?: boolean } = {}): DataFrame {
    const data = this.raw(column),
      positions: number[] = [],
      expanded: unknown[] = [];
    data.forEach((val, i) => {
      const items = Array.isArray(val) ? (val.length ? val : [null]) : [val];
      for (const item of items) {
        positions.push(i);
        expanded.push(item);
      }
    });
    const result = this.take(positions);
    return new DataFrame<Row>(
      { ...result.toDict(), [column]: expanded },
      {
        columns: this.columns,
        index: opts.ignoreIndex ? undefined : result.index,
        indexNames: opts.ignoreIndex ? undefined : this.indexNames,
      },
    );
  }
  resample(rule: Frequency, opts?: ResampleOptions): Resampler {
    return new Resampler(this, rule, opts);
  }
  groupBy(by: Names, opts?: GroupOptions): GroupBy<R> {
    return new GroupBy<R>(this, by, opts);
  }
  groupby(by: Names, opts?: GroupOptions) {
    return this.groupBy(by, opts);
  }
  merge(other: DataFrame<object>, options?: MergeOptions): DataFrame {
    return merge(this, other, options);
  }
  mergeAsOf(other: DataFrame<object>, options: MergeAsOfOptions): DataFrame {
    return mergeAsOf(this, other, options);
  }
  melt(options?: MeltOptions): DataFrame {
    return melt(this, options);
  }
  pivot(options: PivotOptions): DataFrame {
    return pivot(this, options);
  }
  pivotTable(options: PivotTableOptions): DataFrame {
    return pivotTable(this, options);
  }
  pivot_table(options: PivotTableOptions) {
    return this.pivotTable(options);
  }
}
export const fromQueryResult = DataFrame.fromQueryResult;
