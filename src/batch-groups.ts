import { fromBatches, type ArrowBatch, type ParquetBatch } from "./batches.js";
import {
  clean,
  compare,
  compareValues,
  distinct,
  integer,
  isna,
  key,
  label,
  names,
  numeric,
  type Names,
  type Scalar,
} from "./core.js";
import { DataFrame } from "./frame.js";
import { aggregationPlan, type GroupOptions } from "./group.js";
import { concat } from "./merge.js";
import { combineIntegers, exactInteger, powerOfTwo } from "./stats.js";

const reductions = [
  "sum",
  "prod",
  "count",
  "size",
  "mean",
  "min",
  "max",
  "first",
  "last",
  "any",
  "all",
  "std",
  "var",
] as const;
export type BatchReduction = (typeof reductions)[number];
export type BatchAggregations = Record<
  string,
  | BatchReduction
  | readonly BatchReduction[]
  | { column: string; agg: BatchReduction }
>;
type Source =
  | Iterable<ArrowBatch | ParquetBatch>
  | AsyncIterable<ArrowBatch | ParquetBatch>;
type Cell = {
  count: number;
  value?: Scalar;
  total?: number;
  // An overflowing integer prefix, or null if a prior input rules out promotion.
  exact?: bigint | null;
  correction?: number;
  scale?: number;
  center?: number;
  average?: number;
  squares?: number;
};
export type GroupState = { keys: Scalar[]; cells: Cell[] };
export interface GroupSpill {
  get(id: string): GroupState | undefined;
  save(groups: ReadonlyMap<string, GroupState>): void;
  results(sort: boolean): Iterable<GroupState>;
  close(): void;
}
export interface BatchGroupOptions extends GroupOptions {
  /** Maximum input frame and output page size. */
  batchRows?: number;
  /** Maximum groups buffered before spilling or raising a RangeError. */
  maxGroups?: number;
  spill?: () => GroupSpill;
  signal?: AbortSignal;
}

function scalar(value: unknown): Scalar {
  const v = label(value);
  if (Array.isArray(v))
    throw new TypeError("Batch groups require scalar keys and values");
  return v instanceof Date ? new Date(+v) : (v as Scalar);
}

// A later batch may introduce the first bigint. Save an exact prefix just
// before number arithmetic would round it, even if the group spills to disk.
function updateInteger(cell: Cell, op: "sum" | "prod", value: unknown) {
  const total = cell.total ?? (op === "sum" ? 0 : 1);
  if (typeof value === "bigint" || typeof cell.value === "bigint") {
    const prior = cell.value ?? (cell.exact === undefined ? total : cell.exact);
    cell.value = combineIntegers(op, exactInteger(prior), value);
    cell.exact = undefined;
    return true;
  }
  if (cell.exact === null) return false;
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    cell.exact = null;
    return false;
  }
  const next = op === "sum" ? total + value : total * value;
  if (cell.exact !== undefined || !Number.isSafeInteger(next))
    cell.exact = combineIntegers(op, cell.exact ?? BigInt(total), value);
  return false;
}

// Update the same accumulator in input order even after a spill. Combining
// previously rounded batch totals would make results depend on page size.
function update(cell: Cell, op: BatchReduction, value: unknown) {
  if (op === "size") {
    cell.count++;
    return;
  }
  if (isna(value)) return;
  cell.count++;
  const n = cell.count;
  switch (op) {
    case "count":
      return;
    case "any":
      cell.value = Boolean(cell.value || value);
      return;
    case "all":
      cell.value = Boolean((cell.value ?? true) && value);
      return;
    case "first":
    case "last":
    case "min":
    case "max":
      if (
        n === 1 ||
        op === "last" ||
        (op === "min" && compareValues(value, cell.value) < 0) ||
        (op === "max" && compareValues(value, cell.value) > 0)
      )
        cell.value = scalar(value);
      return;
  }
  if ((op === "sum" || op === "prod") && updateInteger(cell, op, value)) return;
  let x = numeric(value);
  if (op === "prod") {
    cell.total = (cell.total ?? 1) * x;
    return;
  }
  if (op === "sum" || op === "mean") {
    let total = cell.total ?? 0;
    // Keep summing in smaller units if finite observations overflow the
    // numerator. A power of two leaves the significand intact.
    if (cell.scale) x /= cell.scale;
    if (
      op === "mean" &&
      Number.isFinite(total) &&
      Number.isFinite(x) &&
      !Number.isFinite(total + x)
    ) {
      cell.scale = (cell.scale ?? 1) * 2;
      total /= 2;
      x /= 2;
      cell.correction = (cell.correction ?? 0) / 2;
    }
    const next = total + x;
    if (Number.isFinite(next))
      cell.correction =
        (cell.correction ?? 0) +
        (Math.abs(total) >= Math.abs(x) ? total - next + x : x - next + total);
    cell.total = next;
    // Resume ordinary units after cancellation so tiny subsequent inputs survive.
    if (
      cell.scale &&
      Number.isFinite(next * cell.scale) &&
      Number.isFinite((cell.correction ?? 0) * cell.scale)
    ) {
      cell.total *= cell.scale;
      cell.correction = (cell.correction ?? 0) * cell.scale;
      cell.scale = undefined;
    }
    return;
  }
  if (!Number.isFinite(x)) {
    cell.squares = NaN;
    return;
  }
  const scale = Math.max(cell.scale ?? 0, x ? powerOfTwo(Math.abs(x)) : 0);
  const factor = scale ? (cell.scale ?? 0) / scale : 1;
  const origin = (cell.center ??= x);
  const centered = scale ? x / scale - origin / scale : 0;
  const mean = (cell.average ?? 0) * factor;
  const delta = centered - mean;
  cell.average = mean + delta / n;
  cell.squares =
    (cell.squares ?? 0) * factor * factor + delta * (centered - cell.average);
  cell.scale = scale;
}

function result(cell: Cell, op: BatchReduction): Scalar {
  if (op === "size" || op === "count") return cell.count;
  if (op === "any") return cell.value ?? false;
  if (op === "all") return cell.value ?? true;
  if (op === "prod") return cell.value ?? clean(cell.total ?? 1);
  if (op === "sum" || op === "mean") {
    const total = (cell.total ?? 0) + (cell.correction ?? 0);
    if (op === "sum") return cell.value ?? clean(total);
    if (!cell.count) return null;
    // A train of tiny increments can overflow only when the compensation
    // is added back, even though every running total was finite.
    if (
      !Number.isFinite(total) &&
      Number.isFinite(cell.total) &&
      Number.isFinite(cell.correction)
    ) {
      const m = Number.MAX_VALUE;
      return (
        ((cell.total! / m + cell.correction! / m) / cell.count) *
        (cell.scale ?? 1) *
        m
      );
    }
    return clean((total / cell.count) * (cell.scale ?? 1));
  }
  if (op === "var" || op === "std") {
    if (cell.count < 2) return null;
    const variance = cell.squares! / (cell.count - 1),
      scale = cell.scale!;
    return clean(
      op === "std" ? Math.sqrt(variance) * scale : variance * scale * scale,
    );
  }
  return cell.value ?? null;
}

/** Consume the source once and emit each completed group in exactly one output page. */
export async function* groupByBatches(
  source: Source,
  by: Names,
  spec: BatchAggregations,
  options: BatchGroupOptions = {},
): AsyncGenerator<DataFrame> {
  const { signal, asIndex = true, sort = true, dropna = true } = options;
  const max = integer(options.maxGroups ?? 65536, 1);
  const pageSize = integer(options.batchRows ?? 8192, 1);
  const keys = names(by);
  distinct(keys);
  if (!keys.length) throw new RangeError("Expected grouping columns");
  const plan = aggregationPlan(spec, keys, []).map(({ out, col, op }) => {
    if (!reductions.includes(op as BatchReduction))
      throw new TypeError("Expected a streaming reduction for " + out);
    return { out, col, op: op as BatchReduction };
  });
  if (!plan.length) throw new RangeError("Expected at least one aggregation");
  const columns = distinct([
    ...(asIndex ? [] : keys),
    ...plan.map((p) => p.out),
  ]);
  const inputs = [...new Set([...keys, ...plan.map((p) => p.col)])];
  const cache = new Map<string, GroupState>();
  let disk: GroupSpill | undefined;
  try {
    for await (const frame of fromBatches(source, {
      columns: inputs,
      batchRows: pageSize,
      signal,
    })) {
      const groupColumns = keys.map((name) => frame.raw(name));
      const sources = plan.map((p) => frame.raw(p.col));
      for (let i = 0; i < frame.length; i++) {
        if (!(i % 1024)) signal?.throwIfAborted();
        const values = groupColumns.map((c) => c[i]);
        if (dropna && values.some(isna)) continue;
        const id = key(values);
        let state = cache.get(id);
        if (!state) {
          if (cache.size === max) {
            if (!options.spill)
              throw new RangeError(
                "Group limit exceeded. Increase maxGroups or provide spill",
              );
            disk ??= options.spill();
            disk.save(cache);
            cache.clear();
          }
          state = disk?.get(id) ?? {
            keys: values.map(scalar),
            cells: plan.map(() => ({ count: 0 })),
          };
          cache.set(id, state);
        }
        for (let j = 0; j < plan.length; j++)
          update(state.cells[j], plan[j].op, sources[j][i]);
      }
    }
    signal?.throwIfAborted();
    if (disk) {
      disk.save(cache);
      cache.clear();
    }
    const groups = disk
      ? disk.results(sort)
      : sort
        ? [...cache.values()].sort((a, b) => compare(a.keys, b.keys))
        : cache.values();
    let offset = 0,
      page: GroupState[] = [];
    function output() {
      const rows = page.map((group) => {
        const row = plan.map((p, j) => result(group.cells[j], p.op));
        return asIndex ? row : [...group.keys, ...row];
      });
      return DataFrame.fromRows(
        rows,
        columns,
        asIndex
          ? {
              index: page.map((g) => (keys.length === 1 ? g.keys[0] : g.keys)),
              indexNames: keys,
            }
          : { index: page.map((_, i) => offset + i) },
      );
    }
    for (const group of groups) {
      page.push(group);
      if (page.length === pageSize) {
        signal?.throwIfAborted();
        yield output();
        signal?.throwIfAborted();
        offset += page.length;
        page = [];
      }
    }
    if (page.length || offset === 0) yield output();
  } finally {
    disk?.close();
  }
}

/** Collect the final output when the result itself fits in memory. */
export async function aggregateBatches(
  source: Source,
  by: Names,
  spec: BatchAggregations,
  options: BatchGroupOptions = {},
) {
  const pages: DataFrame[] = [];
  for await (const page of groupByBatches(source, by, spec, options))
    pages.push(page);
  return pages.length === 1 ? pages[0] : concat(pages);
}
