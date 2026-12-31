import {
  buckets,
  compare,
  distinct,
  duplicates,
  key,
  names,
  range,
  sameIndex,
  type Names,
  type Row,
} from "./core.js";
import { DataFrame } from "./frame.js";
import { Series } from "./series.js";
export type MergeOptions = {
  how?:
    "inner" | "left" | "right" | "outer" | "cross" | "left_anti" | "right_anti";
  on?: Names;
  leftOn?: Names;
  rightOn?: Names;
  sort?: boolean;
  suffixes?: readonly [string, string];
  indicator?: boolean | string;
  validate?:
    | "one_to_one"
    | "one_to_many"
    | "many_to_one"
    | "many_to_many"
    | "1:1"
    | "1:m"
    | "m:1"
    | "m:m";
};
export function mergeColumns(
  left: DataFrame<object>,
  right: DataFrame<object>,
  shared: readonly string[],
  suffixes: readonly [string, string] = ["_x", "_y"],
) {
  if (
    !Array.isArray(suffixes) ||
    suffixes.length !== 2 ||
    typeof suffixes[0] !== "string" ||
    typeof suffixes[1] !== "string"
  ) {
    throw new TypeError("Expected two column suffixes");
  }
  const [sx, sy] = suffixes;
  const rc = right.columns.filter((c) => !shared.includes(c));
  const overlap = new Set(left.columns.filter((c) => rc.includes(c)));
  const columns = [
    ...left.columns.map((c) => (overlap.has(c) ? c + sx : c)),
    ...rc.map((c) => (overlap.has(c) ? c + sy : c)),
  ];
  distinct(columns);
  return { columns, rc };
}

function cardinality(validate: MergeOptions["validate"]) {
  switch (validate) {
    case "1:1":
    case "one_to_one":
      return { uniqueLeft: true, uniqueRight: true };
    case "1:m":
    case "one_to_many":
      return { uniqueLeft: true, uniqueRight: false };
    case "m:1":
    case "many_to_one":
      return { uniqueLeft: false, uniqueRight: true };
    case "m:m":
    case "many_to_many":
    case undefined:
      return { uniqueLeft: false, uniqueRight: false };
    default:
      throw new TypeError(
        "Invalid merge validate option. Expected 1:1, 1:m, m:1, m:m, one_to_one, one_to_many, many_to_one or many_to_many",
      );
  }
}

function mergeKeys(
  left: DataFrame<object>,
  right: DataFrame<object>,
  opts: MergeOptions,
) {
  const how = opts.how ?? "inner";
  if (
    ![
      "inner",
      "left",
      "right",
      "outer",
      "cross",
      "left_anti",
      "right_anti",
    ].includes(how)
  ) {
    throw new Error("Invalid join type");
  }
  const cross = how === "cross";
  const common = left.columns.filter((c) => right.columns.includes(c));
  if (
    cross &&
    (opts.on !== undefined ||
      opts.leftOn !== undefined ||
      opts.rightOn !== undefined)
  ) {
    throw new Error("Cross join takes no keys");
  }
  if (
    (opts.on !== undefined &&
      (opts.leftOn !== undefined || opts.rightOn !== undefined)) ||
    (opts.leftOn === undefined) !== (opts.rightOn === undefined)
  ) {
    throw new Error("Specify on or both leftOn and rightOn");
  }
  const a = cross ? [] : names(opts.on ?? opts.leftOn ?? common),
    b = cross ? [] : names(opts.on ?? opts.rightOn ?? common);
  distinct(a);
  distinct(b);
  if (a.length !== b.length || (!cross && !a.length)) {
    throw new Error("Expected matching join keys");
  }
  return { how, a, b };
}

function keys(df: DataFrame<object>, cols: string[]) {
  if (cols.length === 1) {
    return df.raw(cols[0]);
  }
  if (!cols.length) {
    // All rows in a cross join share a single key.
    return new Array<null>(df.length).fill(null);
  }
  const data = cols.map((c) => df.raw(c));
  return Array.from({ length: df.length }, (_, i) => data.map((col) => col[i]));
}

function mergeIndex(values: readonly unknown[], unique: boolean, side: string) {
  if (!unique) {
    return buckets(values);
  }
  // A unique key needs only one row position. Reject duplicates as we read them.
  const positions = new Map<string, number>();
  for (let i = 0; i < values.length; i++) {
    const k = key(values[i]);
    if (positions.has(k)) {
      throw new Error(side + " keys are not unique");
    }
    positions.set(k, i);
  }
  return positions;
}

function matchRows(
  driver: readonly unknown[],
  other: ReturnType<typeof mergeIndex>,
  how: NonNullable<MergeOptions["how"]>,
  sort: boolean,
) {
  const anti = how === "left_anti" || how === "right_anti";
  const drivingRows: number[] = [];
  const matchedRows: number[] = [];
  const index: number[] | undefined = anti ? [] : undefined;
  // Anti joins keep the row numbers of the full join. Visit keys in sorted
  // order before counting discarded matches, without expanding those matches.
  const order =
    sort && anti
      ? range(driver.length).sort((i, j) => compare(driver[i], driver[j]))
      : undefined;
  let ordinal = 0;
  for (let row = 0; row < driver.length; row++) {
    const i = order ? order[row] : row;
    const match = other.get(key(driver[i]));
    if (match === undefined) {
      if (how !== "inner" && how !== "cross") {
        drivingRows.push(i);
        matchedRows.push(-1);
        if (index) {
          index.push(ordinal++);
        }
      }
    } else if (anti) {
      ordinal += typeof match === "number" ? 1 : match.length;
    } else if (typeof match === "number") {
      drivingRows.push(i);
      matchedRows.push(match);
    } else {
      for (const j of match) {
        drivingRows.push(i);
        matchedRows.push(j);
      }
    }
  }
  return { drivingRows, matchedRows, index };
}

function mergeRows(
  x: readonly unknown[],
  y: readonly unknown[],
  how: NonNullable<MergeOptions["how"]>,
  sort: boolean,
  { uniqueLeft, uniqueRight }: ReturnType<typeof cardinality>,
) {
  const reverse = how === "right" || how === "right_anti";
  // Only uniqueness checks and outer joins need an index on the driving side.
  const lx =
    reverse || how === "outer" || uniqueLeft
      ? mergeIndex(x, uniqueLeft, "Left")
      : undefined;
  const ry =
    !reverse || uniqueRight ? mergeIndex(y, uniqueRight, "Right") : undefined;
  const driver = reverse ? y : x;
  const other = reverse ? lx! : ry!;
  const { drivingRows, matchedRows, index } = matchRows(
    driver,
    other,
    how,
    sort,
  );
  if (how === "outer") {
    for (let j = 0; j < y.length; j++) {
      if (!lx!.has(key(y[j]))) {
        drivingRows.push(-1);
        matchedRows.push(j);
      }
    }
  }
  const left = reverse ? matchedRows : drivingRows;
  const right = reverse ? drivingRows : matchedRows;
  if (how === "outer" || (sort && !index && how !== "cross")) {
    const value = (i: number) => (left[i] < 0 ? y[right[i]] : x[left[i]]);
    const sorted = range(left.length).sort((a, b) =>
      compare(value(a), value(b)),
    );
    return {
      left: sorted.map((i) => left[i]),
      right: sorted.map((i) => right[i]),
    };
  }
  return { left, right, index };
}

export function merge(
  left: DataFrame<object>,
  right: DataFrame<object>,
  opts: MergeOptions = {},
): DataFrame {
  const validation = cardinality(opts.validate);
  const { how, a, b } = mergeKeys(left, right, opts);
  const shared = a.filter((c, i) => b[i] === c);
  const { columns, rc } = mergeColumns(left, right, shared, opts.suffixes);
  const indicator = opts.indicator;
  if (indicator) {
    columns.push(typeof indicator === "string" ? indicator : "_merge");
    distinct(columns);
  }
  const {
    left: l,
    right: r,
    index,
  } = mergeRows(
    keys(left, a),
    keys(right, b),
    how,
    opts.sort ?? false,
    validation,
  );
  const data = left.columns.map((c) => {
    const col = left.raw(c);
    const fallback = shared.includes(c) ? right.raw(c) : undefined;
    return l.map((i, row) => (i < 0 ? (fallback?.[r[row]] ?? null) : col[i]));
  });
  for (const c of rc) {
    const col = right.raw(c);
    data.push(r.map((j) => (j < 0 ? null : col[j])));
  }
  if (indicator) {
    data.push(
      l.map((i, row) => {
        if (i < 0) {
          return "right_only";
        }
        return r[row] < 0 ? "left_only" : "both";
      }),
    );
  }
  return new DataFrame<Row>(
    Object.fromEntries(columns.map((c, i) => [c, data[i]])),
    { columns, index: index ?? (columns.length ? undefined : range(l.length)) },
  );
}
export type ConcatOptions = {
  axis?: 0 | 1;
  join?: "inner" | "outer";
  ignoreIndex?: boolean;
  verifyIntegrity?: boolean;
  sort?: boolean;
};
export function concat(
  items: readonly Series[],
  opts?: ConcatOptions & { axis?: 0 },
): Series;
export function concat(
  items: readonly (DataFrame<object> | Series)[],
  opts?: ConcatOptions,
): DataFrame;
export function concat(
  items: readonly (DataFrame<object> | Series)[],
  opts: ConcatOptions = {},
): DataFrame | Series {
  if (!items.length) throw new Error("Expected objects to concatenate");
  if (opts.axis !== 1) {
    const index = opts.ignoreIndex
      ? range(items.reduce((n, it) => n + it.length, 0))
      : items.flatMap((it) => it.index);
    if (opts.verifyIntegrity && duplicates(index).some(Boolean))
      throw new Error("Overlapping index");
    if (items.every((it) => it instanceof Series)) {
      const name = items[0].name;
      return new Series(
        items.flatMap((it) => it.values),
        {
          index,
          name: items.every((it) => it.name === name) ? name : undefined,
          indexName:
            !opts.ignoreIndex &&
            items.every((it) => it.indexName === items[0].indexName)
              ? items[0].indexName
              : undefined,
        },
      );
    }
    const frames = items.map((it) =>
      it instanceof Series ? it.toFrame() : it,
    );
    const columns = [...new Set(frames.flatMap((f) => f.columns))].filter(
      (c) =>
        opts.join !== "inner" || frames.every((f) => f.columns.includes(c)),
    );
    if (opts.sort) columns.sort();
    const data = Object.fromEntries(
      columns.map((c) => [
        c,
        frames.flatMap((f) =>
          f.columns.includes(c) ? f.raw(c) : Array(f.length).fill(null),
        ),
      ]),
    );
    const indexNames =
      !opts.ignoreIndex &&
      frames.every((f) => sameIndex(f.indexNames, frames[0].indexNames))
        ? frames[0].indexNames
        : [];
    return new DataFrame<Row>(data, { columns, index, indexNames });
  }
  const frames = items.map((it, i) =>
    it instanceof Series ? it.toFrame(it.name ?? String(i)) : it,
  );
  let index = frames[0].index;
  if (!frames.every((f) => sameIndex(f.index, index))) {
    const labels = frames.flatMap((f) => f.index),
      dups = duplicates(labels);
    const sets = frames.map((f) => new Set(f.index.map(key)));
    index = labels.filter(
      (x, i) =>
        !dups[i] &&
        (opts.join !== "inner" || sets.every((set) => set.has(key(x)))),
    );
  }
  if (opts.sort) index = [...index].sort((a, b) => compare(a, b));
  const entries = frames.flatMap((f) => {
    const g = f.reindex(index);
    return g.columns.map((c) => [c, g.raw(c)] as const);
  });
  const columns = entries.map(([c], i) => (opts.ignoreIndex ? String(i) : c));
  return new DataFrame<Row>(
    Object.fromEntries(entries.map(([, v], i) => [columns[i], v])),
    {
      columns,
      index,
      indexNames: frames.every((f) =>
        sameIndex(f.indexNames, frames[0].indexNames),
      )
        ? frames[0].indexNames
        : [],
    },
  );
}
