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
const dynamic: unknown = positions.get("id").iat(0);
export { id, item, dynamic };
