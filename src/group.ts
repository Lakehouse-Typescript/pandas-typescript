import {
  buckets,
  compare,
  distinct,
  equal,
  integer,
  isna,
  key,
  label,
  names,
  range,
  type Label,
  type Names,
  type Row,
} from "./core.js";
import { DataFrame } from "./frame.js";
import { Series } from "./series.js";
import { reduce, type Reduction } from "./stats.js";
export type GroupOptions = {
  sort?: boolean;
  dropna?: boolean;
  asIndex?: boolean;
};
export type Aggregate = Reduction | ((s: Series) => unknown);
export type Aggregations = Record<
  string,
  Aggregate | readonly Aggregate[] | { column: string; agg: Aggregate }
>;
export function aggregationPlan(
  spec: Aggregations | Reduction,
  by: string[],
  columns: readonly string[],
) {
  const plan: { out: string; col: string; op: Aggregate }[] = [];
  const entries =
    typeof spec === "string"
      ? columns.filter((c) => !by.includes(c)).map((c) => [c, spec] as const)
      : Object.entries(spec);
  for (const [name, item] of entries) {
    if (typeof item === "object" && "column" in item)
      plan.push({ out: name, col: item.column, op: item.agg });
    else if (typeof item === "object")
      item.forEach((op, i) =>
        plan.push({
          out: name + "_" + (typeof op === "string" ? op : op.name || i),
          col: name,
          op,
        }),
      );
    else plan.push({ out: name, col: name, op: item });
  }
  return plan;
}

export class GroupBy<R extends object = Row> {
  private readonly frame: DataFrame<R>;
  private readonly by: string[];
  private readonly groups: { values: unknown[]; positions: number[] }[];
  private readonly asIndex: boolean;
  constructor(frame: DataFrame<R>, by: Names, opts: GroupOptions = {}) {
    this.frame = frame;
    this.by = names(by);
    distinct(this.by);
    if (!this.by.length) throw new Error("Expected grouping columns");
    this.asIndex = opts.asIndex ?? true;
    const cols = this.by.map((c) => frame.raw(c));
    const tuples =
      cols.length === 1
        ? undefined
        : range(frame.length).map((i) => cols.map((c) => c[i]));
    this.groups = [...buckets(tuples ?? cols[0]).values()]
      .map((positions) => ({
        values: tuples ? tuples[positions[0]] : [cols[0][positions[0]]],
        positions,
      }))
      .filter((g) => opts.dropna === false || !g.values.some(isna));
    if (opts.sort !== false)
      this.groups.sort((a, b) => compare(a.values, b.values));
  }
  get ngroups() {
    return this.groups.length;
  }
  private index(values: unknown[]) {
    return label(values.length === 1 ? values[0] : values);
  }
  *[Symbol.iterator](): IterableIterator<[Label, DataFrame<R>]> {
    for (const g of this.groups)
      yield [this.index(g.values), this.frame.take(g.positions)];
  }
  getGroup(value: Label) {
    const g = this.groups.find((g) => key(this.index(g.values)) === key(value));
    if (!g) throw new Error("Unknown group");
    return this.frame.take(g.positions);
  }
  private output(columns: string[], rows: unknown[][]) {
    if (this.asIndex)
      return DataFrame.fromRows(rows, columns, {
        index: this.groups.map((g) => this.index(g.values)),
        indexNames: this.by,
      });
    return DataFrame.fromRows(
      rows.map((r, i) => [...this.groups[i].values, ...r]),
      [...this.by, ...columns],
    );
  }
  private run(col: string, op: Aggregate, positions: number[]) {
    const source = this.frame.raw(col);
    const values = positions.map((i) => source[i]);
    return typeof op === "function"
      ? op(
          new Series(values, {
            index: positions.map((i) => this.frame.index[i]),
            name: col,
          }),
        )
      : reduce(values, op);
  }
  agg(spec: Aggregations | Reduction) {
    const plan = aggregationPlan(spec, this.by, this.frame.columns);
    for (const p of plan) this.frame.raw(p.col);
    return this.output(
      plan.map((p) => p.out),
      this.groups.map((g) =>
        plan.map((p) => this.run(p.col, p.op, g.positions)),
      ),
    );
  }
  aggregate(spec: Aggregations | Reduction) {
    return this.agg(spec);
  }
  sum() {
    return this.agg("sum");
  }
  mean() {
    return this.agg("mean");
  }
  min() {
    return this.agg("min");
  }
  max() {
    return this.agg("max");
  }
  count() {
    return this.agg("count");
  }
  nunique() {
    return this.agg("nunique");
  }
  first() {
    return this.agg("first");
  }
  last() {
    return this.agg("last");
  }
  median() {
    return this.agg("median");
  }
  std() {
    return this.agg("std");
  }
  var() {
    return this.agg("var");
  }
  size() {
    return this.output(
      ["size"],
      this.groups.map((g) => [g.positions.length]),
    );
  }
  transform(column: string, op: Aggregate) {
    this.frame.raw(column);
    const out = Array<unknown>(this.frame.length).fill(null);
    for (const g of this.groups) {
      const v = this.run(column, op, g.positions);
      if (!(v instanceof Series)) {
        for (const p of g.positions) {
          out[p] = v;
        }
        continue;
      }
      if (v.length !== g.positions.length) {
        throw new RangeError("Transform length mismatch");
      }
      // Only build a new index when the callback changed the group's labels or order.
      const aligned = g.positions.every((p, j) =>
        equal(this.frame.index[p], v.index[j]),
      );
      const values = aligned
        ? v.values
        : v.reindex(g.positions.map((p) => this.frame.index[p])).values;
      g.positions.forEach((p, j) => {
        out[p] = values[j];
      });
    }
    return new Series(out, {
      index: this.frame.index,
      name: column,
      indexName: this.frame.indexName,
    });
  }
  cumcount(ascending = true) {
    const out = Array<number | null>(this.frame.length).fill(null);
    for (const g of this.groups)
      g.positions.forEach(
        (p, i) => (out[p] = ascending ? i : g.positions.length - 1 - i),
      );
    return new Series(out, { index: this.frame.index });
  }
  head(n = 5) {
    integer(n);
    return this.frame.take(
      this.groups.flatMap((g) => g.positions.slice(0, n)).sort((a, b) => a - b),
    );
  }
  tail(n = 5) {
    integer(n);
    return this.frame.take(
      this.groups
        .flatMap((g) => (n === 0 ? [] : g.positions.slice(-n)))
        .sort((a, b) => a - b),
    );
  }
  filter(fn: (group: DataFrame<R>) => boolean) {
    return this.frame.take(
      this.groups
        .filter((g) => fn(this.frame.take(g.positions)))
        .flatMap((g) => g.positions)
        .sort((a, b) => a - b),
    );
  }
  apply(fn: (group: DataFrame<R>) => Row) {
    return new DataFrame<Row>(
      this.groups.map((g) => fn(this.frame.take(g.positions))),
      {
        index: this.groups.map((g) => this.index(g.values)),
        indexNames: this.by,
      },
    );
  }
}
