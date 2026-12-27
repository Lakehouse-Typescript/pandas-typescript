import { DataFrame } from "./frame.js";
import { Series } from "./series.js";
import {
  clean,
  compare,
  distinct,
  isna,
  key,
  names,
  range,
  type Names,
  type Row,
} from "./core.js";
export function factorize<T>(
  values: Iterable<T>,
  opts: { sort?: boolean; useNASentinel?: boolean } = {},
) {
  const data = Array.from(values, clean);
  const unique = new Map<string, NonNullable<T> | null>();
  for (const x of data)
    if (x !== null || opts.useNASentinel === false) unique.set(key(x), x);
  const uniques = [...unique.values()];
  if (opts.sort) uniques.sort((a, b) => compare(a, b));
  const indices = new Map(uniques.map((v, i) => [key(v), i]));
  return { codes: data.map((v) => indices.get(key(v)) ?? -1), uniques };
}
export type DummyOptions = {
  columns?: Names;
  prefix?: string;
  prefixSep?: string;
  dummyNA?: boolean;
  dropFirst?: boolean;
};
export function getDummies(
  input: DataFrame<object> | Series,
  opts: DummyOptions = {},
) {
  const single = input instanceof Series,
    frame = single ? input.toFrame() : input;
  const types = frame.dtypes;
  const by = single
    ? frame.columns
    : names(
        opts.columns ??
          frame.columns.filter(
            (c) => types[c] === "string" || types[c] === "object",
          ),
      );
  distinct(by);
  const entries: [string, readonly unknown[]][] = frame.columns
    .filter((c) => !by.includes(c))
    .map((c) => [c, frame.raw(c)]);
  for (const c of by) {
    const { codes, uniques } = factorize(frame.raw(c), { sort: true });
    if (opts.dummyNA) uniques.push(null);
    const prefix = opts.prefix ?? (single ? undefined : c);
    uniques.forEach((v, i) => {
      if (opts.dropFirst && i === 0) return;
      const col =
        (prefix === undefined ? "" : prefix + (opts.prefixSep ?? "_")) +
        (isna(v) ? "nan" : String(v));
      entries.push([col, codes.map((code) => code === (isna(v) ? -1 : i))]);
    });
  }
  return new DataFrame<Row>(Object.fromEntries(entries), {
    columns: entries.map(([c]) => c),
    index: frame.index,
    indexNames: frame.indexNames,
  });
}
export function crosstab(
  rows: Series,
  columns: Series,
  opts: { normalize?: boolean | "index" | "columns"; dropna?: boolean } = {},
) {
  const aligned = columns.reindex(rows.index);
  const keep = range(rows.length).filter(
    (i) =>
      opts.dropna === false ||
      (!isna(rows.values[i]) && !isna(aligned.values[i])),
  );
  const row = rows.take(keep),
    col = aligned.take(keep);
  const frame = new DataFrame({
    r: row.values,
    c: col.values,
    n: keep.map(() => 1),
  });
  const counts = frame.pivotTable({
    index: "r",
    columns: "c",
    values: "n",
    aggfunc: "sum",
    dropna: opts.dropna,
    fillValue: 0,
  });
  const matrix = counts.values as number[][];
  const totals = counts.columns.map((_, j) =>
    matrix.reduce((sum, r) => sum + r[j], 0),
  );
  const data = matrix.map((r) => {
    const sum = r.reduce((a, b) => a + b, 0);
    return r.map(
      (x, j) =>
        x /
        (opts.normalize === "index"
          ? sum
          : opts.normalize === "columns"
            ? totals[j]
            : opts.normalize
              ? keep.length
              : 1),
    );
  });
  return DataFrame.fromRows(data, counts.columns, {
    index: counts.index,
    indexName: rows.name ?? "row_0",
  });
}
