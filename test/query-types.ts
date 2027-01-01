import { DataFrame, fromQueryResult, type QueryResult } from "../src/index.js";

interface Order {
  id: bigint;
  item: string | null;
}
declare const result: QueryResult<Order>;
const orders = DataFrame.fromQueryResult(result);
const id: bigint | null = orders.get("id").iat(0);
const item: string | null = orders.row(0).item;
// @ts-expect-error Query records retain their field names.
orders.get("missing");
const positions = fromQueryResult({
  columns: [{ name: "id", type: "bigint" }],
  rows: [[1n]],
} as const);
const key: bigint | null = positions.get("id").iat(0);
// @ts-expect-error Tuple rows map to the declared labels.
positions.get("missing");
const lines = fromQueryResult({
  columns: ["sku", { name: "units" }],
  rows: [
    ["tea", 3],
    ["coffee", null],
  ],
});
const units: number | null = lines.row(0).units;
declare const columns: string[];
const dynamic = fromQueryResult({ columns, rows: [[1n]] });
// @ts-expect-error Dynamic labels leave the cell type open.
const dynamicId: bigint = dynamic.row(0).id;
declare const choice: "id" | "order_id";
const variable = fromQueryResult({ columns: [choice], rows: [[1n]] });
// @ts-expect-error The selected label depends on the caller.
const selectedId: bigint | null = variable.row(0).id;
void [key, units, dynamicId, selectedId];
export { id, item, dynamic };

declare const labels: readonly ["id"] | readonly ["order_id"];
const alternate = fromQueryResult({ columns: labels, rows: [[1n]] });
const empty = fromQueryResult({ columns: ["id"], rows: [] });
// @ts-expect-error Only one of these two labels exists at runtime.
const both: { id: bigint; order_id: bigint } = alternate.row(0);
// @ts-expect-error Empty input leaves the column value type open.
const inferred: bigint | null = empty.row(0).id;
void [both, inferred];

const mixed = fromQueryResult({
  columns: ["sku", { name: choice }],
  rows: [["tea", 1n]],
});
const sku: string | null = mixed.row(0).sku;
// @ts-expect-error The identifier label is chosen at runtime.
const uncertain: bigint | null = mixed.row(0).id;
void [sku, uncertain];

declare const keyName: `order_${number}`;
const patterned = fromQueryResult({ columns: [keyName], rows: [[1n]] });
// @ts-expect-error The suffix is chosen at runtime.
const first: bigint | null = patterned.row(0).order_1;
void first;

const candidate: bigint | null | undefined = mixed.row(0).id;
const possible: bigint | null | undefined = patterned.row(0).order_1;
const dynamicCell: bigint | null | undefined = dynamic.row(0).order;
// @ts-expect-error A runtime label can be absent, even on a nonempty frame.
const dynamicRequired: bigint | null = dynamic.row(0).order;
declare const selection: ("sku" | "units")[];
const subset = lines.select(selection).row(0);
const amount: number | null | undefined = subset.units;
// @ts-expect-error The list might contain just sku.
const always: number | null = subset.units;
const prefix: string | null = lines.select(["sku", ...selection]).row(0).sku;
const projected: bigint | null = mixed.select(["id"]).row(0).id;
declare const named: QueryResult<
  readonly [number, boolean],
  readonly ["x", "y"]
>;
const y: boolean | null = fromQueryResult(named).row(0).y;
// @ts-expect-error The first slot is a number.
const mismatched: boolean | null = fromQueryResult(named).row(0).x;
void [
  candidate,
  possible,
  dynamicCell,
  dynamicRequired,
  amount,
  always,
  prefix,
  projected,
  y,
  mismatched,
];

const suffix = lines.select([...selection, "sku"]).row(0);
const tail: string | null = suffix.sku;
// @ts-expect-error The list preceding sku can be empty.
const rest: number | null = suffix.units;
void [tail, rest];
