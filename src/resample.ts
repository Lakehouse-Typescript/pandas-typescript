import { DataFrame } from "./frame.js";
import { integer, isna, range, type Row } from "./core.js";
import { reduce, type Reduction } from "./stats.js";
export type Frequency =
  "ms" | "s" | "min" | "h" | "D" | `${number}${"ms" | "s" | "min" | "h" | "D"}`;
export type ResampleOptions = {
  on?: string;
  origin?: "epoch" | "start" | "start_day" | Date;
  label?: "left" | "right";
  closed?: "left" | "right";
  maxBins?: number;
};
function duration(rule: Frequency) {
  const match = /^(\d+)?(ms|s|min|h|D)$/.exec(rule);
  if (!match)
    throw new RangeError("Expected a fixed frequency such as 15min, 2h or D");
  const units: Record<string, number> = {
    ms: 1,
    s: 1000,
    min: 60000,
    h: 3600000,
    D: 86400000,
  };
  return integer(Number(match[1] ?? 1) * units[match[2]], 1);
}
export class Resampler {
  private readonly frame: DataFrame<object>;
  private readonly by?: string;
  private readonly name?: string;
  private readonly index: Date[];
  private readonly groups: number[][];
  constructor(
    frame: DataFrame<object>,
    rule: Frequency,
    opts: ResampleOptions = {},
  ) {
    const step = duration(rule),
      limit = integer(opts.maxBins ?? 1000000, 1);
    this.frame = frame;
    this.by = opts.on;
    this.name = opts.on ?? frame.indexName;
    const dates = opts.on === undefined ? frame.index : frame.raw(opts.on);
    const points = dates
      .flatMap((v, i) => {
        if (isna(v)) return [];
        if (!(v instanceof Date))
          throw new TypeError("Resampling expects Date values");
        return [{ t: +v, i }];
      })
      .sort((a, b) => a.t - b.t);
    const first = points[0]?.t ?? 0;
    const origin =
      opts.origin instanceof Date
        ? integer(+opts.origin)
        : opts.origin === "start"
          ? first
          : opts.origin === "epoch"
            ? 0
            : Math.floor(first / 86400000) * 86400000;
    const bin = (t: number) =>
      opts.closed === "right"
        ? Math.ceil((t - origin) / step) - 1
        : Math.floor((t - origin) / step);
    const from = bin(first),
      count = points.length ? bin(points.at(-1)!.t) - from + 1 : 0;
    if (count > limit) throw new RangeError("Resample exceeds maxBins");
    this.index = range(count).map(
      (j) =>
        new Date(origin + (from + j + Number(opts.label === "right")) * step),
    );
    this.groups = Array.from({ length: count }, () => []);
    for (const { t, i } of points) this.groups[bin(t) - from].push(i);
  }
  agg(spec: Reduction | Record<string, Reduction>): DataFrame {
    const columns =
      typeof spec === "string"
        ? this.frame.columns.filter((c) => c !== this.by)
        : Object.keys(spec);
    const entries = columns.map((c) => {
      const data = this.frame.raw(c),
        op = typeof spec === "string" ? spec : spec[c];
      return [
        c,
        this.groups.map((g) =>
          reduce(
            g.map((i) => data[i]),
            op,
          ),
        ),
      ];
    });
    return new DataFrame<Row>(Object.fromEntries(entries), {
      columns,
      index: this.index,
      indexName: this.name,
    });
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
  first() {
    return this.agg("first");
  }
  last() {
    return this.agg("last");
  }
  median() {
    return this.agg("median");
  }
}
