import {
  DataFrame,
  aggregateBatches,
  fromBatches,
  type ArrowBatch,
  type ArrowFile,
  type BatchSource,
  groupByBatches,
  Series,
  concat,
  merge,
  mergeAsOf,
  merge_asof,
  type MergeAsOfOptions,
  readCSV,
  readJSON,
  toDatetime,
  writeJSON,
  type JSONReadOptions,
  type JSONWriteOptions,
} from "../src/index.js";
function expect<T>(_value: T) {}
const df = new DataFrame({ sku: ["a", "b"], units: [1, 2], price: [2, null] });
expect<number[][]>(df.toMatrix(["units"]));
expect<number | null>(df.get("units").iat(0));
expect<string | null>(df.row(0).sku);
expect<number | null>(df.get("price").iat(1));
const res = df.assign({ revenue: (d) => d.get("units").mul(d.get("price")) });
expect<number | null>(res.at(1, "revenue"));
expect<string | null>(res.at(1, "sku"));
const rows = new DataFrame([
  { x: 1, y: "a" },
  { x: 2, y: "b" },
]);
expect<string | null>(rows.iloc(-1).y);
expect<number | null>(rows.select(["x"]).row(0).x);
expect<number | null>(
  DataFrame.fromColumns({ x: new Float64Array([2, 3]) })
    .get("x")
    .iat(0),
);
expect<Date | null>(toDatetime(["2020-01-01"]).iat(0));
expect<number | null>(new Series([1, 2]).rolling(2).mean().iat(0));
const measures = df.select(["units", "price"]);
expect<number | null>(measures.rolling(2).var(0).at(1, "units"));
expect<number | null>(measures.expanding(2).std(0).at(1, "price"));
expect<number | null>(measures.rolling(2).quantile(0.95).get("price").iat(1));
const balances = new DataFrame({ cents: [1n, 2n], quantity: [1, 2] });
expect<bigint | null>(balances.expanding().max().at(0, "cents"));
expect<number | null>(balances.expanding().sum().at(0, "quantity"));
// @ts-expect-error Window results keep only the selected columns.
measures.expanding().quantile(0.5).get("sku");
// @ts-expect-error Degrees of freedom must be numeric.
measures.rolling(2).std("0");
expect<Series>(concat([df.get("sku"), df.get("sku")]));
expect<DataFrame>(concat([rows, df]));
expect<DataFrame>(merge(df, rows, { leftOn: "sku", rightOn: "y" }));
const asOf: MergeAsOfOptions = {
  leftOn: "units",
  rightOn: "x",
  direction: "nearest",
};
expect<DataFrame>(merge_asof(df, rows, asOf));
expect<DataFrame>(mergeAsOf(df, rows, { leftOn: "units", rightIndex: true }));
expect<DataFrame>(df.mergeAsOf(df, { on: "units", by: "sku", tolerance: 1 }));
// @ts-expect-error Paired group keys require a right key.
df.mergeAsOf(rows, { leftOn: "units", rightOn: "x", leftBy: "sku" });
// @ts-expect-error Both sides need an ordered key.
df.mergeAsOf(rows, { leftOn: "units" });
// @ts-expect-error Choose a column or the index on each side.
df.mergeAsOf(rows, { leftOn: "units", rightIndex: true, leftIndex: true });
expect<DataFrame>(readCSV("a\n1"));
const layout: JSONWriteOptions = { orient: "split" };
const readOptions: JSONReadOptions = { ...layout, largeIntegers: "bigint" };
expect<DataFrame>(readJSON(writeJSON(df, layout), readOptions));
// @ts-expect-error The precision option accepts bigint, string, or number.
readJSON("[]", { largeIntegers: "int64" });
expect<DataFrame>(df.ge(1n));
expect<Series<boolean>>(df.get("units").lt(1n));
expect<DataFrame>(df.add(1n).sub(2n).mul(3n));
// @ts-expect-error Division uses number operands.
df.div(2n);
const prices = new Series([9007199254740993n, null]);
expect<bigint | null>(prices.add(1).iat(0));
expect<bigint | null>(prices.sub(df.get("units")).iat(0));
expect<bigint | null>(prices.diff().iat(0));
expect<bigint | null>(df.get("units").add(prices).iat(0));
expect<bigint | null>(df.get("units").mul(2n).iat(0));
const exact = df.assign({ cents: (d) => d.get("units").mul(prices) });
expect<bigint | null>(exact.at(0, "cents"));
expect<number | null>(df.get("units").diff().iat(0));
expect<string | null>(df.get("sku").add("!").iat(0));
// @ts-expect-error The input has no missing column.
df.get("missing");
// @ts-expect-error The projection drops y.
rows.select(["x"]).get("y");
// @ts-expect-error A row predicate returns a boolean.
df.filter((row) => row.units);
expect<number | null>(df.get("units").sum());
expect<number | null>(df.get("units").rolling(2).sum().iat(0));
expect<number | null>(df.get("units").cumsum().iat(0));
const mixed = new Series([1, 9007199254740993n]);
expect<number | bigint | null>(mixed.mul(2).iat(0));
// @ts-expect-error A mixed column can produce an exact integer.
expect<number | null>(mixed.add(1).iat(0));
expect<number | bigint | null>(mixed.sum());
expect<number | bigint | null>(mixed.cumprod().iat(0));
expect<number | bigint | null>(mixed.expanding().sum().iat(0));
expect<number | bigint | null>(mixed.cummin().iat(0));
expect<number | bigint | null>(mixed.rolling(2).max().iat(0));
expect<number | null>(df.get("units").expanding().min().iat(0));
expect<bigint | null>(new Series([1n]).cummax().iat(0));
expect<bigint | null>(new Series([1n]).diff().abs().iat(0));
expect<number | null>(df.get("units").abs().iat(0));
expect<bigint | null>(new Series([1n]).rolling(2).min().iat(0));
// @ts-expect-error A mixed window can select a bigint.
expect<number | null>(mixed.expanding().max().iat(0));
expect<bigint | null>(new Series([1n]).cumsum().iat(0));
// @ts-expect-error Mixed integer totals can be bigint.
expect<number | null>(mixed.cumsum().iat(0));
expect<number | null>(df.get("units").add(1).iat(0));
expect<string | null>(df.groupby("sku").getGroup("a").get("sku").iat(0));
expect<number[][]>(df.toMatrix(["price"], { naValue: NaN }));
// @ts-expect-error Imputation placeholders must be numeric.
df.toMatrix(["price"], { naValue: "missing" });
const batches = [{ rowCount: 1, columns: { id: ["x"], count: [3] } }];
expect<Promise<DataFrame>>(
  aggregateBatches(batches, "id", { count: ["mean", "sum", "prod"] }),
);
expect<AsyncGenerator<DataFrame>>(
  groupByBatches(
    batches,
    ["id"],
    {
      total: { column: "count", agg: "sum" },
    },
    { maxGroups: 3, sort: false },
  ),
);
declare const batch: ArrowBatch;
const file: ArrowFile = {
  numRecordBatches: 1,
  schema: batch.schema,
  async readBatch() {
    return batch;
  },
};
const inputs: BatchSource[] = [batch, batches[0], file, [batch], batches];
for (const source of inputs) {
  expect<AsyncGenerator<DataFrame>>(fromBatches(source));
  expect<Promise<DataFrame>>(
    aggregateBatches(
      source,
      "bin",
      { count: "sum" },
      {
        derive: {
          bin: { column: "id", map: (value) => String(value).slice(0, 1) },
          count: { column: "count", map: (value) => BigInt(String(value)) },
        },
      },
    ),
  );
}
groupByBatches(
  batch,
  "id",
  { count: "sum" },
  {
    // @ts-expect-error Derived values must be scalars.
    derive: { count: { column: "count", map: () => ({}) } },
  },
);
// @ts-expect-error A full-group callback would require retaining the source rows.
groupByBatches(batches, "id", { count: (series: Series) => series.mean() });

const floatView = df.toMatrixView(["price"], {
  dtype: "float32",
  naValue: NaN,
});
expect<Float32Array>(floatView.data);
expect<Float64Array>(df.toMatrixView().data);
expect<readonly [number, number]>(floatView.shape);
expect<number | null>(
  DataFrame.fromMatrixView(floatView, ["score"]).get("score").iat(0),
);
expect<number | null>(
  DataFrame.fromMatrixView({ shape: [2, 2], get: (i, j) => i * j }, [
    "a",
    "b",
  ]).row(0).a,
);
// @ts-expect-error Matrix buffers use floating point values.
df.toMatrixView(["price"], { dtype: "int32" });
// @ts-expect-error Matrix readers expose numeric values.
DataFrame.fromMatrixView({ shape: [1, 1], get: () => "hello" }, ["x"]);

const maskedFeatures = df.toMaskedMatrix(["price"], { dtype: "float32" });
expect<Uint8Array>(maskedFeatures.mask);
expect<Float32Array>(maskedFeatures.data);
expect<Float64Array>(df.toMaskedMatrix().data);
expect<number | null>(
  DataFrame.fromMatrixView(maskedFeatures, ["price"]).at(0, "price"),
);
