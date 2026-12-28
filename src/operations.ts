import {
  align,
  buckets,
  compare,
  distinct,
  equal,
  key,
  range,
  type Label,
  type Row,
} from "./core.js";
import { DataFrame } from "./frame.js";
import { Series } from "./series.js";
export type Operand = DataFrame<object> | Series | number | string;
export type BinaryOp =
  "add" | "sub" | "mul" | "div" | "eq" | "ne" | "gt" | "ge" | "lt" | "le";
export function binaryFrame(
  left: DataFrame<object>,
  right: Operand | bigint,
  op: BinaryOp,
): DataFrame {
  if (!(right instanceof DataFrame) && !(right instanceof Series))
    return left.transform((s) => s[op](right));
  const other = right instanceof DataFrame ? right.columns : right.index;
  if (other.some((c) => typeof c !== "string"))
    throw new TypeError("Column alignment expects string labels");
  distinct(other as readonly string[]);
  const columns = equal(left.columns, other)
    ? left.columns
    : [...new Set([...left.columns, ...(other as string[])])].sort();
  const { index, l, r } =
    right instanceof DataFrame
      ? align(left.index, right.index)
      : { index: left.index, l: range(left.length), r: [] };
  const leftNames = new Set(left.columns);
  const rightPositions = new Map(other.map((c, i) => [c, i]));
  const entries = columns.map((c) => {
    const lv = leftNames.has(c) ? left.raw(c) : undefined;
    const j = rightPositions.get(c);
    const s = new Series(
      l.map((i) => lv?.[i]),
      { index },
    );
    if (right instanceof Series)
      return [c, s[op](j === undefined ? null : right.values[j]).values];
    const rv = j === undefined ? undefined : right.raw(c);
    return [
      c,
      s[op](
        new Series(
          r.map((i) => rv?.[i]),
          { index },
        ),
      ).values,
    ];
  });
  return new DataFrame<Row>(Object.fromEntries(entries), {
    columns,
    index,
    indexNames:
      right instanceof Series || equal(left.indexNames, right.indexNames)
        ? left.indexNames
        : [],
  });
}
export type JoinOptions = {
  how?: "inner" | "outer" | "left" | "right";
  sort?: boolean;
  lsuffix?: string;
  rsuffix?: string;
};
export function join(
  left: DataFrame<object>,
  right: DataFrame<object>,
  opts: JoinOptions = {},
) {
  const how = opts.how ?? "left";
  const rightNames = new Set(right.columns);
  const shared = new Set(left.columns.filter((c) => rightNames.has(c)));
  const columns = [
    ...left.columns.map((c) => (shared.has(c) ? c + (opts.lsuffix ?? "") : c)),
    ...right.columns.map((c) => (shared.has(c) ? c + (opts.rsuffix ?? "") : c)),
  ];
  distinct(columns);
  const a = buckets(left.index),
    b = buckets(right.index);
  const pairs: { i: number; j: number; label: Label }[] = [];
  if (how === "right") {
    right.index.forEach((label, j) => {
      for (const i of a.get(key(label)) ?? [-1]) pairs.push({ i, j, label });
    });
  } else {
    left.index.forEach((label, i) => {
      for (const j of b.get(key(label)) ?? (how === "inner" ? [] : [-1]))
        pairs.push({ i, j, label });
    });
    if (how === "outer")
      right.index.forEach((label, j) => {
        if (!a.has(key(label))) pairs.push({ i: -1, j, label });
      });
  }
  if (opts.sort || how === "outer")
    pairs.sort((u, v) => compare(u.label, v.label));
  const values = [
    ...left.columns.map((c) => {
      const col = left.raw(c);
      return pairs.map((p) => col[p.i] ?? null);
    }),
    ...right.columns.map((c) => {
      const col = right.raw(c);
      return pairs.map((p) => col[p.j] ?? null);
    }),
  ];
  return new DataFrame<Row>(
    Object.fromEntries(columns.map((c, i) => [c, values[i]])),
    {
      columns,
      index: pairs.map((p) => p.label),
      indexNames: equal(left.indexNames, right.indexNames)
        ? left.indexNames
        : [],
    },
  );
}
