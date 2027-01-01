import { DataFrame } from "./frame.js";
import { distinct, integer, isna, range, type Row } from "./core.js";
import { convert } from "./accessors.js";
export type CSVOptions = { sep?: string; quote?: string };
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
  const separator = sep.charCodeAt(0);
  let i = input.charCodeAt(0) === 0xfeff ? 1 : 0;
  while (i < input.length) {
    const line = i;
    const fields: string[] = [];
    while (true) {
      if (input[i] === quote) {
        let start = ++i;
        let value = "";
        while (true) {
          const end = input.indexOf(quote, start);
          if (end === -1) throw new Error("Unterminated quoted field");
          i = end + 1;
          if (input[i] !== quote) {
            fields.push(value + input.slice(start, end));
            break;
          }
          value += input.slice(start, i);
          start = ++i;
        }
        if (
          i < input.length &&
          input[i] !== sep &&
          input[i] !== "\r" &&
          input[i] !== "\n"
        )
          throw new Error(
            "Unexpected character after closing quote at offset " + i,
          );
      } else {
        const start = i;
        while (i < input.length) {
          const ch = input.charCodeAt(i);
          if (ch === separator || ch === 13 || ch === 10) break;
          i++;
        }
        fields.push(input.slice(start, i));
      }
      if (input[i] !== sep) break;
      i++;
    }
    if (i !== line || opts.skipBlankLines === false) yield fields;
    if (input[i] === "\r" && input[i + 1] === "\n") i++;
    i++;
  }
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
  const first = values.find((v) => v !== null);
  if (first === undefined) return values;
  if (/^(true|false)$/i.test(first)) {
    if (!values.every((v) => v === null || /^(true|false)$/i.test(v)))
      return values;
    return values.map((v) => (v === null ? null : v.toLowerCase() === "true"));
  }
  const numbers = new Array<number | null>(values.length);
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (value === null) {
      numbers[i] = null;
      continue;
    }
    const text = value.trim();
    const number = Number(text);
    if (
      !Number.isFinite(number) ||
      !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text) ||
      (!Number.isSafeInteger(number) && /^[+-]?\d+$/.test(text))
    )
      return values;
    numbers[i] = number;
  }
  return numbers;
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
  let count = 0;
  const wanted = opts.usecols && new Set(opts.usecols);
  let data: ((string | null)[] | undefined)[] | undefined;
  for (const row of records(text, opts)) {
    if (skip-- > 0) continue;
    if (header) {
      columns ??= row.map((v, i) => v || "Unnamed: " + i);
      header = false;
      if (!limit) break;
      continue;
    }
    columns ??= range(row.length).map(String);
    if (count === limit) break;
    if (row.length > columns.length)
      throw new Error("Too many fields at record " + (count + 1));
    // Retain only projected columns. Each record can be released immediately.
    data ??= columns.map((c) => (!wanted || wanted.has(c) ? [] : undefined));
    for (let j = 0; j < data.length; j++) {
      const column = data[j];
      if (!column) continue;
      const value = row[j];
      column.push(value === undefined || na.has(value) ? null : value);
    }
    count++;
    if (count === limit) break;
  }
  const all = distinct(columns ?? []);
  const selected = opts.usecols ?? all;
  const positions = opts.usecols && new Map(all.map((c, i) => [c, i]));
  const entries = selected.map((c, i) => {
    const j = positions ? positions.get(c) : i;
    if (j === undefined) throw new Error("Unknown column: " + c);
    const values = data?.[j] ?? [];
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
    index: selected.length ? undefined : range(count),
  });
  return opts.indexCol !== undefined ? df.setIndex(opts.indexCol) : df;
}
export type JSONWriteOptions = {
  lines?: boolean;
  orient?: "records" | "columns" | "split";
};
export type JSONReadOptions = JSONWriteOptions & {
  /** Plain integer tokens outside the safe number range. Defaults to bigint. */
  largeIntegers?: "bigint" | "string" | "number";
};

type ParseContext = { source?: string };
const hasSource = JSON.parse(
  "0",
  (_key, _value, context?: ParseContext) => context?.source === "0",
) as boolean;

function parseJSON(text: string, mode: JSONReadOptions["largeIntegers"]) {
  if (mode === "number" || !/\d{16}/.test(text)) return JSON.parse(text);
  const exact = (value: number, token: string) =>
    Number.isSafeInteger(value) || /[.eE]/.test(token)
      ? value
      : mode === "string"
        ? token
        : BigInt(token);
  if (hasSource)
    return JSON.parse(text, (_key, value, context?: ParseContext) =>
      typeof value === "number" ? exact(value, context!.source!) : value,
    );

  // Node 20 and older browsers lack reviver source text. Validate the input
  // first, then replace numeric tokens with indexes into their exact values.
  // Indexes also work with repeated keys and out-of-order numeric field names.
  JSON.parse(text);
  const numbers: (number | bigint | string)[] = [];
  let quoted = false;
  const indexed = text.replace(
    /"|\\.|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g,
    (token) => {
      if (token === '"') quoted = !quoted;
      if (quoted || token === '"') return token;
      return String(numbers.push(exact(Number(token), token)) - 1);
    },
  );
  return JSON.parse(indexed, (_key, value) =>
    typeof value === "number" ? numbers[value] : value,
  );
}

export function readJSON(text: string, opts: JSONReadOptions = {}): DataFrame {
  const { largeIntegers = "bigint" } = opts;
  if (!["bigint", "string", "number"].includes(largeIntegers))
    throw new TypeError(
      "Expected largeIntegers to be bigint, string or number",
    );
  const data = opts.lines
    ? text
        .split(/\r?\n/)
        .filter((x) => x.trim())
        .map((x) => parseJSON(x, largeIntegers))
    : parseJSON(text, largeIntegers);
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
function jsonValue(_key: string, value: unknown) {
  return typeof value === "bigint" ? String(value) : value;
}

export function writeJSON(
  frame: DataFrame<object>,
  opts: JSONWriteOptions = {},
) {
  if (opts.lines)
    return frame
      .toRecords()
      .map((r) => JSON.stringify(r, jsonValue) + "\n")
      .join("");
  return JSON.stringify(
    opts.orient === "split"
      ? { index: frame.index, columns: frame.columns, data: frame.values }
      : opts.orient === "columns"
        ? frame.toDict()
        : frame.toRecords(),
    jsonValue,
  );
}
