import { DataFrame } from "./frame.js";
import { distinct, integer, isna, range, type Row } from "./core.js";
import { convert } from "./accessors.js";
type CSVOptions = { sep?: string; quote?: string };
export type CSVWriteOptions = CSVOptions & {
  index?: boolean;
  header?: boolean;
  naRep?: string;
  lineTerminator?: string;
};
export type CSVReadOptions = CSVOptions & {
  header?: boolean;
  names?: readonly string[];
  skipBlankLines?: boolean;
  naValues?: readonly string[];
  keepDefaultNA?: boolean;
  inferTypes?: boolean;
  dtype?: Record<string, Parameters<typeof convert>[1]>;
  indexCol?: string;
  usecols?: readonly string[];
  nrows?: number;
  skiprows?: number;
};
function dialect(opts: CSVOptions) {
  const sep = opts.sep ?? ",",
    quote = opts.quote ?? '"';
  if (
    sep.length !== 1 ||
    quote.length !== 1 ||
    sep === quote ||
    /[\r\n]/.test(sep + quote)
  )
    throw new Error("Expected distinct single-character separator and quote");
  return { sep, quote };
}
export function writeCSV(frame: DataFrame<object>, opts: CSVWriteOptions = {}) {
  const { sep, quote } = dialect(opts),
    line = opts.lineTerminator ?? "\n";
  const rows: string[] = [];
  function emit(fields: readonly unknown[]) {
    rows.push(
      fields
        .map((v) => {
          const text = isna(v)
            ? (opts.naRep ?? "")
            : v instanceof Date
              ? v.toISOString()
              : String(v);
          return text.includes(sep) ||
            text.includes(quote) ||
            /[\r\n]/.test(text) ||
            (!text && fields.length === 1)
            ? quote + text.split(quote).join(quote + quote) + quote
            : text;
        })
        .join(sep),
    );
  }
  const indexNames = opts.index
    ? frame.indexNames.length
      ? frame.indexNames
      : [""]
    : [];
  if (opts.header !== false) emit([...indexNames, ...frame.columns]);
  const data = frame.columns.map((c) => frame.raw(c));
  for (let i = 0; i < frame.length; i++) {
    const index = frame.index[i];
    const prefix = opts.index
      ? indexNames.length > 1
        ? (index as readonly unknown[])
        : [index]
      : [];
    emit([...prefix, ...data.map((c) => c[i])]);
  }
  return rows.length ? rows.join(line) + line : "";
}
function* records(input: string, opts: CSVReadOptions) {
  const { sep, quote } = dialect(opts);
  let fields: string[] = [],
    field = "",
    quoted = false,
    closed = false,
    started = false;
  for (let i = input.charCodeAt(0) === 0xfeff ? 1 : 0; i < input.length; i++) {
    const ch = input[i];
    if (quoted) {
      if (ch !== quote) field += ch;
      else if (input[i + 1] === quote) {
        field += quote;
        i++;
      } else {
        quoted = false;
        closed = true;
      }
      continue;
    }
    if (ch === sep) {
      fields.push(field);
      field = "";
      closed = false;
      started = true;
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && input[i + 1] === "\n") i++;
      if (started || opts.skipBlankLines === false) yield [...fields, field];
      fields = [];
      field = "";
      closed = false;
      started = false;
    } else if (closed)
      throw new Error(
        "Unexpected character after closing quote at offset " + i,
      );
    else if (ch === quote && !field.length) {
      quoted = true;
      started = true;
    } else {
      field += ch;
      started = true;
    }
  }
  if (quoted) throw new Error("Unterminated quoted field");
  if (started) yield [...fields, field];
}
const defaultNA = [
  "",
  "NA",
  "N/A",
  "NULL",
  "null",
  "NaN",
  "nan",
  "<NA>",
  "None",
  "n/a",
  "#N/A",
  "#NA",
  "-NaN",
  "-nan",
  "#N/A N/A",
  "-1.#IND",
  "-1.#QNAN",
  "1.#IND",
  "1.#QNAN",
];
function infer(values: (string | null)[]): unknown[] {
  const defined = values.filter((v) => v !== null);
  if (!defined.length) return values;
  if (defined.every((x) => /^(true|false)$/i.test(x)))
    return values.map((v) => (v === null ? null : v.toLowerCase() === "true"));
  if (
    defined.every(
      (x) =>
        /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(x.trim()) &&
        Number.isFinite(+x) &&
        (!/^[+-]?\d+$/.test(x.trim()) || Number.isSafeInteger(+x)),
    )
  )
    return values.map((v) => (v === null ? null : Number(v)));
  return values;
}
export function readCSV(text: string, opts: CSVReadOptions = {}): DataFrame {
  const na = new Set([
    ...(opts.keepDefaultNA === false ? [] : defaultNA),
    ...(opts.naValues ?? []),
  ]);
  const limit = opts.nrows === undefined ? Infinity : integer(opts.nrows, 0);
  let skip = integer(opts.skiprows ?? 0, 0),
    columns = opts.names ? [...opts.names] : undefined;
  let header = opts.header ?? !columns;
  const rows: string[][] = [];
  for (const row of records(text, opts)) {
    if (skip-- > 0) continue;
    if (header) {
      columns ??= row.map((v, i) => v || "Unnamed: " + i);
      header = false;
      if (!limit) break;
      continue;
    }
    columns ??= range(row.length).map(String);
    if (rows.length === limit) break;
    if (row.length > columns.length)
      throw new Error("Too many fields at record " + (rows.length + 1));
    rows.push(row);
    if (rows.length === limit) break;
  }
  const all = distinct(columns ?? []);
  const selected = opts.usecols ?? all;
  const positions = opts.usecols && new Map(all.map((c, i) => [c, i]));
  const entries = selected.map((c, i) => {
    const j = positions ? positions.get(c) : i;
    if (j === undefined) throw new Error("Unknown column: " + c);
    const values = rows.map((row) =>
      row[j] === undefined || na.has(row[j]) ? null : row[j],
    );
    const type =
      opts.dtype && Object.hasOwn(opts.dtype, c) ? opts.dtype[c] : undefined;
    if (type === "boolean")
      return [
        c,
        values.map((v) => {
          if (v === null) return null;
          if (/^(?:true|1)$/i.test(v)) return true;
          if (/^(?:false|0)$/i.test(v)) return false;
          throw new TypeError("Expected a boolean in column " + c);
        }),
      ] as const;
    return [
      c,
      type
        ? values.map((v) => convert(v, type))
        : opts.inferTypes === false
          ? values
          : infer(values),
    ] as const;
  });
  const df = new DataFrame<Row>(Object.fromEntries(entries), {
    columns: selected,
    index: range(rows.length),
  });
  return opts.indexCol !== undefined ? df.setIndex(opts.indexCol) : df;
}
export function readJSON(
  text: string,
  opts: { lines?: boolean; orient?: "records" | "columns" | "split" } = {},
): DataFrame {
  const data = opts.lines
    ? text
        .split(/\r?\n/)
        .filter((x) => x.trim())
        .map((x) => JSON.parse(x))
    : JSON.parse(text);
  if (opts.orient === "split")
    return DataFrame.fromRows(data.data, data.columns, { index: data.index });
  if (opts.orient === "columns") {
    if (
      !data ||
      typeof data !== "object" ||
      Array.isArray(data) ||
      !Object.values(data).every(Array.isArray)
    )
      throw new Error("Expected column arrays");
    return new DataFrame<Row>(data);
  }
  if (
    !Array.isArray(data) ||
    data.some((v) => !v || typeof v !== "object" || Array.isArray(v))
  )
    throw new Error("Expected JSON records");
  return new DataFrame<Row>(data);
}
export function writeJSON(
  frame: DataFrame<object>,
  opts: { lines?: boolean; orient?: "records" | "columns" | "split" } = {},
) {
  if (opts.lines)
    return frame
      .toRecords()
      .map((r) => JSON.stringify(r) + "\n")
      .join("");
  return JSON.stringify(
    opts.orient === "split"
      ? { index: frame.index, columns: frame.columns, data: frame.values }
      : opts.orient === "columns"
        ? frame.toDict()
        : frame.toRecords(),
  );
}
