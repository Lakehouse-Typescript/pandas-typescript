import {
  DataFrame,
  aggregateBatches,
  groupByBatches,
  Series,
  concat,
  merge,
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
expect<Series>(concat([df.get("sku"), df.get("sku")]));
expect<DataFrame>(concat([rows, df]));
expect<DataFrame>(merge(df, rows, { leftOn: "sku", rightOn: "y" }));
expect<DataFrame>(readCSV("a\n1"));
const layout: JSONWriteOptions = { orient: "split" };
const readOptions: JSONReadOptions = { ...layout, largeIntegers: "bigint" };
expect<DataFrame>(readJSON(writeJSON(df, layout), readOptions));
// @ts-expect-error The precision option accepts bigint, string, or number.
readJSON("[]", { largeIntegers: "int64" });
expect<DataFrame>(df.ge(1n));
expect<Series<boolean>>(df.get("units").lt(1n));
// @ts-expect-error Bigint scalar support is specific to comparisons.
df.mul(1n);
// @ts-expect-error The input has no missing column.
df.get("missing");
// @ts-expect-error The projection drops y.
rows.select(["x"]).get("y");
// @ts-expect-error A row predicate returns a boolean.
df.filter((row) => row.units);
expect<number | null>(df.get("units").sum());
expect<number | null>(df.get("units").add(1).iat(0));
expect<string | null>(df.groupby("sku").getGroup("a").get("sku").iat(0));
expect<number[][]>(df.toMatrix(["price"], { naValue: NaN }));
// @ts-expect-error Imputation placeholders must be numeric.
df.toMatrix(["price"], { naValue: "missing" });
const batches = [{ rowCount: 1, columns: { id: ["x"], count: [3] } }];
expect<Promise<DataFrame>>(
  aggregateBatches(batches, "id", { count: ["mean", "sum"] }),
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
// @ts-expect-error A full-group callback would require retaining the source rows.
groupByBatches(batches, "id", { count: (series: Series) => series.mean() });
