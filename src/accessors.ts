import { isna, integer, type DType } from "./core.js";
import { Series } from "./series.js";
type Target = Exclude<DType, "object" | "null">;
export function convert(
  v: unknown,
  type: Target,
  errors: "raise" | "coerce" = "raise",
): number | string | boolean | Date | bigint | null {
  if (isna(v)) return null;
  try {
    switch (type) {
      case "number": {
        const n = Number(v);
        if ((typeof v === "string" && !v.trim()) || Number.isNaN(n)) break;
        return n;
      }
      case "string":
        return String(v);
      case "boolean":
        return Boolean(v);
      case "bigint":
        return BigInt(String(v));
      case "datetime": {
        let raw =
          typeof v === "number"
            ? v
            : v instanceof Date
              ? v.getTime()
              : String(v).trim();
        if (typeof raw === "string") {
          const iso = /^(\d{4}-\d\d-\d\d)(?:$|[T ])/.exec(raw);
          if (iso) {
            const day = new Date(iso[1]);
            if (isna(day) || day.toISOString().slice(0, 10) !== iso[1]) break;
            if (/^\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?$/.test(raw))
              raw = raw.replace(" ", "T") + "Z";
          }
        }
        const date = new Date(raw);
        if (!isna(date)) return date;
        break;
      }
    }
  } catch {}
  if (errors === "coerce") return null;
  throw new TypeError(`Cannot convert ${String(v)} to ${type}`);
}
export function toNumeric(
  data: Series | Iterable<unknown>,
  opts: { errors?: "raise" | "coerce" } = {},
) {
  return (data instanceof Series ? data : new Series(data)).astype(
    "number",
    opts.errors,
  ) as Series<number>;
}
export function toDatetime(
  data: Series | Iterable<unknown>,
  opts: { errors?: "raise" | "coerce" } = {},
) {
  return (data instanceof Series ? data : new Series(data)).astype(
    "datetime",
    opts.errors,
  ) as Series<Date>;
}
export function dateRange(
  start: string | Date | number,
  periods: number,
  freq: "D" | "h" | "min" | "s" | "ms" | "W" = "D",
) {
  const first = convert(start, "datetime") as Date;
  if (!first) throw new RangeError("Invalid start date");
  const step = {
    D: 86400000,
    h: 3600000,
    min: 60000,
    s: 1000,
    ms: 1,
    W: 604800000,
  }[freq];
  integer(periods, 0);
  if (!step || (periods && isna(new Date(+first + (periods - 1) * step))))
    throw new RangeError("Invalid date range");
  return Array.from({ length: periods }, (_, i) => new Date(+first + i * step));
}
export class StringMethods {
  private readonly series: Series;
  constructor(series: Series) {
    this.series = series;
  }
  private run<U>(fn: (s: string) => U) {
    return this.series.map((x) => (typeof x === "string" ? fn(x) : null));
  }
  lower() {
    return this.run((x) => x.toLowerCase());
  }
  upper() {
    return this.run((x) => x.toUpperCase());
  }
  strip() {
    return this.run((x) => x.trim());
  }
  len() {
    return this.run((x) => [...x].length);
  }
  contains(pattern: string | RegExp) {
    return this.run((x) =>
      typeof pattern === "string"
        ? x.includes(pattern)
        : new RegExp(pattern).test(x),
    );
  }
  startswith(s: string) {
    return this.run((x) => x.startsWith(s));
  }
  endswith(s: string) {
    return this.run((x) => x.endsWith(s));
  }
  slice(start?: number, end?: number) {
    return this.run((x) => [...x].slice(start, end).join(""));
  }
  split(sep: string | RegExp) {
    return this.run((x) => x.split(sep));
  }
  replace(pattern: string | RegExp, to: string) {
    return this.run((x) =>
      typeof pattern === "string"
        ? x.split(pattern).join(to)
        : x.replace(
            new RegExp(
              pattern,
              pattern.global ? pattern.flags : pattern.flags + "g",
            ),
            to,
          ),
    );
  }
}
export class DateMethods {
  private readonly series: Series;
  constructor(series: Series) {
    this.series = series;
  }
  private run<U>(fn: (d: Date) => U) {
    return this.series.map((v) => {
      if (isna(v)) return null;
      if (!(v instanceof Date)) throw new TypeError("Expected Date values");
      return fn(v);
    });
  }
  get year() {
    return this.run((d) => d.getUTCFullYear());
  }
  get month() {
    return this.run((d) => d.getUTCMonth() + 1);
  }
  get day() {
    return this.run((d) => d.getUTCDate());
  }
  get dayofweek() {
    return this.run((d) => (d.getUTCDay() + 6) % 7);
  }
  get hour() {
    return this.run((d) => d.getUTCHours());
  }
  get minute() {
    return this.run((d) => d.getUTCMinutes());
  }
  get quarter() {
    return this.run((d) => Math.floor(d.getUTCMonth() / 3) + 1);
  }
  floor(freq: "D" | "h" | "min" | "s") {
    const span = { D: 86400000, h: 3600000, min: 60000, s: 1000 }[freq];
    return this.run((d) => new Date(Math.floor(+d / span) * span));
  }
}
