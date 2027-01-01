import { distinct, key, names, type Names, type Row } from "./core.js";
import { DataFrame } from "./frame.js";
import { mergeColumns } from "./merge.js";

type TimeKeys =
  | {
      on: string;
      leftOn?: never;
      rightOn?: never;
      leftIndex?: false;
      rightIndex?: false;
    }
  | ({ on?: never } & (
      | { leftOn: string; leftIndex?: false }
      | { leftIndex: true; leftOn?: never }
    ) &
      (
        | { rightOn: string; rightIndex?: false }
        | { rightIndex: true; rightOn?: never }
      ));

type GroupKeys =
  | { by?: Names; leftBy?: never; rightBy?: never }
  | { by?: never; leftBy: Names; rightBy: Names };

export type MergeAsOfOptions = TimeKeys &
  GroupKeys & {
    direction?: "backward" | "forward" | "nearest";
    allowExactMatches?: boolean;
    /** Inclusive maximum distance, in milliseconds for Date keys. */
    tolerance?: number | bigint;
    suffixes?: readonly [string, string];
  };

type Time = number | bigint;
type Kind = "number" | "bigint" | "date";

function ordered(values: readonly unknown[], side: string, kind?: Kind) {
  const dates: number[] = [];
  let previous: Time | undefined;
  for (const value of values) {
    const time = value instanceof Date ? value.getTime() : value;
    if (
      typeof time !== "bigint" &&
      (typeof time !== "number" || !Number.isFinite(time))
    )
      throw new TypeError(
        side + " keys must be finite numbers, bigints or valid dates",
      );
    const current =
      value instanceof Date
        ? "date"
        : typeof time === "bigint"
          ? "bigint"
          : "number";
    kind ??= current;
    if (current !== kind)
      throw new TypeError("Expected one key type across both frames");
    if (previous !== undefined && time < previous)
      throw new RangeError(side + " keys must be sorted in ascending order");
    previous = time;
    if (value instanceof Date) dates.push(value.getTime());
  }
  // Reuse validated numeric columns. Only Date inputs need an epoch array.
  return { times: kind === "date" ? dates : (values as readonly Time[]), kind };
}

function groupAt(frame: DataFrame<object>, columns: readonly string[]) {
  const groups = columns.map((name) => frame.raw(name));
  if (!groups.length) return () => "";
  if (groups.length === 1) return (i: number) => key(groups[0][i]);
  return (i: number) => key(groups.map((col) => col[i]));
}

// Both operands have the same type. Subtract before comparing distances so
// adjacent microseconds above the safe number range remain distinct.
function difference(high: Time, low: Time): Time {
  if (typeof high === "bigint") return high - (low as bigint);
  const distance = high - (low as number);
  // Even two safe epoch values can be more than 2^53 milliseconds apart.
  if (
    distance > Number.MAX_SAFE_INTEGER &&
    Number.isInteger(high) &&
    Number.isInteger(low)
  )
    return BigInt(high) - BigInt(low);
  return distance;
}

/** Pair each sorted observation with at most one row from the same group. */
export function mergeAsOf(
  left: DataFrame<object>,
  right: DataFrame<object>,
  options: MergeAsOfOptions,
): DataFrame {
  const {
    on,
    leftOn,
    rightOn,
    leftIndex = false,
    rightIndex = false,
    by,
    leftBy,
    rightBy,
    direction = "backward",
    allowExactMatches = true,
    tolerance,
    suffixes,
  } = options;
  if (!["backward", "forward", "nearest"].includes(direction))
    throw new TypeError("Invalid as-of direction");
  if (
    [leftIndex, rightIndex, allowExactMatches].some(
      (x) => typeof x !== "boolean",
    )
  )
    throw new TypeError("Index and exact match options must be boolean");
  if (on !== undefined && (leftOn !== undefined || rightOn !== undefined))
    throw new Error("Specify on or separate time keys");
  const a = on ?? leftOn,
    b = on ?? rightOn;
  if (
    (leftIndex ? a !== undefined : typeof a !== "string") ||
    (rightIndex ? b !== undefined : typeof b !== "string")
  )
    throw new Error("Specify one time column or index on each side");
  if (
    (by !== undefined && (leftBy !== undefined || rightBy !== undefined)) ||
    (leftBy === undefined) !== (rightBy === undefined)
  )
    throw new Error("Specify by or both leftBy and rightBy");
  for (const group of [by, leftBy, rightBy]) {
    if (
      group !== undefined &&
      typeof group !== "string" &&
      (!Array.isArray(group) || !group.length)
    )
      throw new TypeError("Expected one or more group columns");
  }
  const la = names(by ?? leftBy ?? []),
    rb = names(by ?? rightBy ?? []);
  if (la.length !== rb.length) throw new Error("Expected matching group keys");
  distinct(a === undefined ? la : [...la, a]);
  distinct(b === undefined ? rb : [...rb, b]);
  const leftGroup = groupAt(left, la),
    rightGroup = groupAt(right, rb);
  const shared = la.filter((c, i) => c === rb[i]);
  if (a !== undefined && a === b) shared.push(a);
  const { columns, rc } = mergeColumns(left, right, shared, suffixes);
  const leftValues = a === undefined ? left.index : left.raw(a);
  const x = ordered(leftValues, "Left");
  const y = ordered(
    b === undefined ? right.index : right.raw(b),
    "Right",
    x.kind,
  );
  if (tolerance !== undefined) {
    const valid =
      typeof tolerance === "bigint"
        ? y.kind === "bigint" || !y.kind
        : Number.isFinite(tolerance) &&
          (y.kind !== "bigint" || Number.isSafeInteger(tolerance));
    if (!valid || tolerance < 0)
      throw new RangeError(
        "Expected a non-negative tolerance compatible with the time keys",
      );
  }

  // A forward sweep retains the latest eligible row for each group. Sweeping
  // in reverse gives the earliest future row, including the first of any ties.
  const matches = new Array<number>(left.length).fill(-1);
  function sweep(backward: boolean) {
    const candidates = la.length ? new Map<string, number>() : undefined;
    const step = backward ? 1 : -1;
    let j = backward ? 0 : right.length - 1;
    for (
      let i = backward ? 0 : left.length - 1;
      i >= 0 && i < left.length;
      i += step
    ) {
      const at = x.times[i];
      while (j >= 0 && j < right.length) {
        const other = y.times[j];
        if (other === at && !allowExactMatches) break;
        if (backward ? other > at : other < at) break;
        candidates?.set(rightGroup(j), j);
        j += step;
      }
      // Without groups the last eligible row is immediately behind the cursor.
      const match = candidates ? candidates.get(leftGroup(i)) : j - step;
      if (match === undefined || match < 0 || match >= right.length) continue;
      const prior = matches[i];
      if (tolerance !== undefined || prior !== -1) {
        const distance = backward
          ? difference(at, y.times[match])
          : difference(y.times[match], at);
        if (tolerance !== undefined && distance > tolerance) continue;
        if (prior !== -1 && difference(at, y.times[prior]) <= distance)
          continue;
      }
      matches[i] = match;
    }
  }
  if (direction !== "forward") sweep(true);
  if (direction !== "backward") sweep(false);

  const data = left.columns.map((c) => left.raw(c));
  const indexName = left.indexNames[0];
  // Pandas fills a shared time column from the left index only when a
  // match is missing. Otherwise each timestamp belongs to the matched row.
  const coalesceTime =
    leftIndex && (la.length === 0 || indexName === b) && matches.includes(-1);
  for (const c of rc) {
    if (coalesceTime && c === b && !left.columns.includes(c)) {
      data.push(leftValues);
      continue;
    }
    const values = right.raw(c);
    data.push(matches.map((j) => (j === -1 ? null : values[j])));
  }
  let timeName = rightIndex ? a : undefined;
  if (leftIndex && b !== undefined && indexName !== b) {
    if (la.length === 0) timeName = b;
    else if (indexName === undefined) timeName = "key_" + la.length;
  }
  if (timeName !== undefined && !columns.includes(timeName)) {
    columns.splice(la.length, 0, timeName);
    data.splice(la.length, 0, leftValues);
  }
  const index =
    leftIndex || rightIndex
      ? { index: left.index, indexNames: left.indexNames }
      : {};
  return new DataFrame<Row>(
    Object.fromEntries(columns.map((c, i) => [c, data[i]])),
    { columns, ...index },
  );
}
