import {
  compare,
  distinct,
  isna,
  key,
  label,
  names,
  range,
  type Names,
  type Row,
} from "./core.js";
import { DataFrame } from "./frame.js";
import { reduce, type Reduction } from "./stats.js";
export type MeltOptions = {
  idVars?: Names;
  valueVars?: Names;
  varName?: string;
  valueName?: string;
  ignoreIndex?: boolean;
};
export function melt(df: DataFrame<object>, opts: MeltOptions = {}) {
  const id = names(opts.idVars ?? []),
    vars = names(opts.valueVars ?? df.columns.filter((c) => !id.includes(c)));
  distinct([...id, ...vars]);
  const variable = opts.varName ?? "variable",
    value = opts.valueName ?? "value";
  const columns = [...id, variable, value];
  distinct(columns);
  const repeat = (col: readonly unknown[]) => vars.flatMap(() => col);
  const data = Object.fromEntries(id.map((c) => [c, repeat(df.raw(c))]));
  return new DataFrame<Row>(
    {
      ...data,
      [variable]: vars.flatMap((c) => Array(df.length).fill(c)),
      [value]: vars.flatMap((c) => df.raw(c)),
    },
    {
      columns,
      index:
        opts.ignoreIndex === false ? vars.flatMap(() => df.index) : undefined,
      indexNames: opts.ignoreIndex === false ? df.indexNames : undefined,
    },
  );
}
export type PivotOptions = { index: Names; columns: string; values: string };
export type PivotTableOptions = PivotOptions & {
  aggfunc?: Reduction;
  fillValue?: unknown;
  sort?: boolean;
  dropna?: boolean;
};
function reshape(
  df: DataFrame<object>,
  opts: PivotTableOptions,
  aggregate: boolean,
) {
  const by = names(opts.index);
  if (!by.length) throw new Error("Expected pivot index");
  const ix = by.map((c) => df.raw(c)),
    cols = df.raw(opts.columns),
    vals = df.raw(opts.values);
  const rows = new Map<
    string,
    { tuple: unknown[]; cells: Map<string, unknown[]> }
  >();
  const headings = new Map<string, unknown>();
  for (let i = 0; i < df.length; i++) {
    const tuple = ix.map((c) => c[i]),
      col = cols[i];
    if (aggregate && opts.dropna !== false && (tuple.some(isna) || isna(col)))
      continue;
    const r = key(tuple),
      c = key(col);
    headings.set(c, col);
    let row = rows.get(r);
    if (!row) {
      row = { tuple, cells: new Map() };
      rows.set(r, row);
    }
    const cell = row.cells.get(c);
    if (cell && !aggregate) throw new Error("Duplicate pivot entry");
    if (cell) cell.push(vals[i]);
    else row.cells.set(c, [vals[i]]);
  }
  const groups = [...rows.values()],
    headers = [...headings.values()];
  if (opts.sort !== false) {
    groups.sort((a, b) => compare(a.tuple, b.tuple));
    headers.sort((a, b) => compare(a, b));
  }
  const matrix = groups.map((g) =>
    headers.map((h) => {
      const cell = g.cells.get(key(h));
      if (!cell) return null;
      return aggregate ? reduce(cell, opts.aggfunc ?? "mean") : cell[0];
    }),
  );
  const drop = aggregate && opts.dropna !== false;
  const visible = range(headers.length).filter(
    (j) => !drop || matrix.some((row) => !isna(row[j])),
  );
  const selected = range(groups.length).filter(
    (i) => !drop || matrix[i].some((x) => !isna(x)),
  );
  const index = selected.map((i) =>
    label(by.length === 1 ? groups[i].tuple[0] : groups[i].tuple),
  );
  return DataFrame.fromRows(
    selected.map((i) =>
      visible.map((j) => matrix[i][j] ?? opts.fillValue ?? null),
    ),
    visible.map((j) => String(headers[j])),
    { index, indexNames: by },
  );
}
export function pivot(df: DataFrame<object>, opts: PivotOptions) {
  return reshape(df, opts, false);
}
export function pivotTable(df: DataFrame<object>, opts: PivotTableOptions) {
  return reshape(df, opts, true);
}
