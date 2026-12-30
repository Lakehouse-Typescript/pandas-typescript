import { addFloat, floatResult, type FloatSum } from "./float-sum.js";
import { batchesOf, projectBatch, type BatchSource } from "./batches.js";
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
type Cell = FloatSum & {
  count: number;
  value?: Scalar;
  // An overflowing integer prefix, or null if a prior input rules out promotion.
  exact?: bigint | null;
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
  /** Project a named key or aggregate input from one physical column. Missing cells stay null. */
  derive?: Readonly<
    Record<string, { column: string; map: (value: unknown) => Scalar }>
  >;
  /** Maximum output page size. */
  batchRows?: number;
  /** Maximum groups buffered before spilling or raising a RangeError. */
  maxGroups?: number;
  spill?: () => GroupSpill;
  signal?: AbortSignal;
}

function scalar(value: unknown): Scalar {
  const v = label(value);
  if (Array.isArray(v)) {
    throw new TypeError("Batch groups require scalar keys and values");
  }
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
  if (cell.exact === null) {
    return false;
  }
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    cell.exact = null;
    return false;
  }
  const next = op === "sum" ? total + value : total * value;
  if (cell.exact !== undefined || !Number.isSafeInteger(next)) {
    cell.exact = combineIntegers(op, cell.exact ?? BigInt(total), value);
  }
  return false;
}

// Update the same accumulator in input order even after a spill. Combining
// previously rounded batch totals would make results depend on page size.
function update(cell: Cell, op: BatchReduction, value: unknown) {
  if (op === "size") {
    cell.count++;
    return;
  }
  if (isna(value)) {
    return;
  }
  cell.count++;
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
        cell.count === 1 ||
        op === "last" ||
        (op === "min" && compareValues(value, cell.value) < 0) ||
        (op === "max" && compareValues(value, cell.value) > 0)
      ) {
        cell.value = scalar(value);
      }
      return;
  }
  updateNumber(cell, op, value);
}

function updateNumber(
  cell: Cell,
  op: "sum" | "prod" | "mean" | "std" | "var",
  value: unknown,
) {
  if ((op === "sum" || op === "prod") && updateInteger(cell, op, value)) {
    return;
  }
  const x = numeric(value);
  if (op === "prod") {
    cell.total = (cell.total ?? 1) * x;
    return;
  }
  if (op === "sum" || op === "mean") {
    addFloat(cell, x);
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
  cell.average = mean + delta / cell.count;
  cell.squares =
    (cell.squares ?? 0) * factor * factor + delta * (centered - cell.average);
  cell.scale = scale;
}

function result(cell: Cell, op: BatchReduction): Scalar {
  if (op === "size" || op === "count") {
    return cell.count;
  }
  if (op === "any") {
    return cell.value ?? false;
  }
  if (op === "all") {
    return cell.value ?? true;
  }
  if (op === "prod") {
    return cell.value ?? clean(cell.total ?? 1);
  }
  if (op === "sum" || op === "mean") {
    if (op === "sum") {
      return cell.value ?? clean(floatResult(cell));
    }
    return cell.count ? clean(floatResult(cell, cell.count)) : null;
  }
  if (op === "var" || op === "std") {
    if (cell.count < 2) {
      return null;
    }
    const variance = cell.squares! / (cell.count - 1),
      scale = cell.scale!;
    return clean(
      op === "std" ? Math.sqrt(variance) * scale : variance * scale * scale,
    );
  }
  return cell.value ?? null;
}

/** Both derived and original fields can reference the same vector. Read it once per row. */
function inputPlan(inputs: string[], derive: BatchGroupOptions["derive"]) {
  const fields = new Map<string, number>();
  const slots = new Map<string, number>();
  const transforms = [];
  for (const name of new Set(inputs)) {
    const expr =
      derive && Object.hasOwn(derive, name) ? derive[name] : undefined;
    if (
      expr !== undefined &&
      (!expr ||
        typeof expr.column !== "string" ||
        typeof expr.map !== "function")
    ) {
      throw new TypeError("Expected a column and map function for " + name);
    }
    const column = expr?.column ?? name;
    if (!fields.has(column)) {
      fields.set(column, fields.size);
    }
    const index = fields.get(column)!;
    if (expr) {
      transforms.push({ name, index, map: expr.map });
    } else {
      slots.set(name, index);
    }
  }
  transforms.forEach(({ name }, i) => slots.set(name, fields.size + i));
  return { fields: [...fields.keys()], transforms, slots };
}

function batchPlan(
  by: Names,
  spec: BatchAggregations,
  asIndex: boolean,
  derive: BatchGroupOptions["derive"],
) {
  const keys = names(by);
  distinct(keys);
  if (!keys.length) {
    throw new RangeError("Expected grouping columns");
  }
  const plan = aggregationPlan(spec, keys, []).map(({ out, col, op }) => {
    if (!reductions.includes(op as BatchReduction)) {
      throw new TypeError("Expected a streaming reduction for " + out);
    }
    return { out, col, op: op as BatchReduction };
  });
  if (!plan.length) {
    throw new RangeError("Expected at least one aggregation");
  }
  const columns = distinct([
    ...(asIndex ? [] : keys),
    ...plan.map((p) => p.out),
  ]);
  const { fields, transforms, slots } = inputPlan(
    [...keys, ...plan.map((p) => p.col)],
    derive,
  );
  const groupSlots = keys.map((name) => slots.get(name)!);
  const sourceSlots = plan.map((p) => slots.get(p.col)!);
  return { keys, columns, plan, fields, transforms, groupSlots, sourceSlots };
}

/** Consume the source once and emit each completed group in exactly one output page. */
export async function* groupByBatches(
  source: BatchSource,
  by: Names,
  spec: BatchAggregations,
  options: BatchGroupOptions = {},
): AsyncGenerator<DataFrame> {
  const { signal, asIndex = true, sort = true, dropna = true } = options;
  const max = integer(options.maxGroups ?? 65536, 1);
  const pageSize = integer(options.batchRows ?? 8192, 1);
  const { keys, columns, plan, fields, transforms, groupSlots, sourceSlots } =
    batchPlan(by, spec, asIndex, options.derive);
  const row = new Array<unknown>(fields.length + transforms.length);
  const values = new Array<unknown>(keys.length);
  const checkEvery = Math.min(1024, pageSize);
  signal?.throwIfAborted();
  const cache = new Map<string, GroupState>();
  let disk: GroupSpill | undefined;
  function loadGroup(id: string) {
    if (cache.size === max) {
      if (!options.spill) {
        throw new RangeError(
          "Group limit exceeded. Increase maxGroups or provide spill",
        );
      }
      disk ??= options.spill();
      disk.save(cache);
      cache.clear();
    }
    const state = disk?.get(id) ?? {
      keys: values.map(scalar),
      cells: plan.map(() => ({ count: 0 })),
    };
    cache.set(id, state);
    return state;
  }
  function accumulate({ count, readers }: ReturnType<typeof projectBatch>) {
    for (let i = 0; i < count; i++) {
      if (!(i % checkEvery)) {
        signal?.throwIfAborted();
      }
      for (let j = 0; j < readers.length; j++) {
        row[j] = readers[j](i);
      }
      for (let j = 0; j < transforms.length; j++) {
        const { index, map } = transforms[j];
        row[fields.length + j] = isna(row[index]) ? null : map(row[index]);
      }
      for (let j = 0; j < groupSlots.length; j++) {
        values[j] = row[groupSlots[j]];
      }
      if (dropna && values.some(isna)) {
        continue;
      }
      const id = key(values);
      let state = cache.get(id);
      if (!state) {
        state = loadGroup(id);
      }
      for (let j = 0; j < plan.length; j++) {
        update(state.cells[j], plan[j].op, row[sourceSlots[j]]);
      }
    }
  }
  try {
    for await (const batch of batchesOf(source, signal)) {
      signal?.throwIfAborted();
      accumulate(projectBatch(batch, fields));
      signal?.throwIfAborted();
    }
    signal?.throwIfAborted();
    let groups: Iterable<GroupState> = cache.values();
    if (disk) {
      disk.save(cache);
      cache.clear();
      groups = disk.results(sort);
    } else if (sort) {
      groups = [...groups].sort((a, b) => compare(a.keys, b.keys));
    }
    let offset = 0,
      page: GroupState[] = [];
    function output() {
      const data = Object.fromEntries([
        ...(asIndex
          ? []
          : keys.map((name, i) => [name, page.map((g) => g.keys[i])])),
        ...plan.map(({ out, op }, j) => [
          out,
          page.map((g) => result(g.cells[j], op)),
        ]),
      ]);
      return new DataFrame(data, {
        columns,
        index: asIndex
          ? page.map((g) => (keys.length === 1 ? g.keys[0] : g.keys))
          : page.map((_, i) => offset + i),
        indexNames: asIndex ? keys : undefined,
      });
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
    if (page.length || offset === 0) {
      yield output();
    }
  } finally {
    disk?.close();
  }
}

/** Collect the final output when the result itself fits in memory. */
export async function aggregateBatches(
  source: BatchSource,
  by: Names,
  spec: BatchAggregations,
  options: BatchGroupOptions = {},
) {
  const pages: DataFrame[] = [];
  for await (const page of groupByBatches(source, by, spec, options)) {
    pages.push(page);
  }
  return pages.length === 1 ? pages[0] : concat(pages);
}
