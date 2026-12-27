# pandas TypeScript — Labeled data and time series

Analyze labeled data in TypeScript and JavaScript. A `Series` holds one labeled column. A `DataFrame` combines columns on a shared row index. Use them to clean records, join tables, compute grouped statistics, and build time series.

Node.js 20+ · [Quick start](#quick-start) · [Features](FEATURES.md) · [Examples](examples) · [Development](#development) · [License](#license)

The native ES module includes TypeScript declarations and has **zero runtime dependencies**. It uses standard JavaScript arrays, dates, and iterables.

## Quick start

From a checkout, install the development tools and run the example.

```sh
npm ci
npm run demo
```

The [sales example](examples/sales.mjs) prices each order from a lookup table. The join checks that each SKU has one price. Grouping then produces one row per region.

```ts
import { DataFrame, readCSV } from "pandas-typescript";

const orders = readCSV(`region,sku,units
West,tea,3
East,tea,2
East,coffee,4
West,coffee,1
East,tea,
`);
const prices = new DataFrame({ sku: ["tea", "coffee"], price: [5, 8] });

const priced = orders.dropna({ subset: "units" }).merge(prices, {
  on: "sku",
  validate: "m:1",
});

const report = priced
  .assign({ revenue: (df) => df.get("units").mul(df.get("price")) })
  .groupBy("region", { asIndex: false })
  .agg({
    orders: { column: "sku", agg: "size" },
    units: "sum",
    revenue: "sum",
  })
  .sortValues("revenue", { ascending: false });

console.log(report.toCSV().trimEnd());
```

```csv
region,orders,units,revenue
East,2,6,42
West,2,4,23
```

Run `npm pack` in the checkout to create a portable package. In another project, run `npm install /path/to/pandas-typescript-0.1.0.tgz` and import the package by name.

## Analyze SQL results

Pass the complete result of `await db.query(sql)` to `DataFrame.fromQueryResult`. The frame uses the selected column order, even when the query returns zero rows. The standalone `fromQueryResult` function accepts the same input.

```ts
import { fromQueryResult } from "pandas-typescript";

const sales = fromQueryResult({
  columns: [{ name: "id" }, { name: "store" }],
  rows: [[9007199254740993n, "Oslo"]],
});
console.log(sales.toRecords()); // [{ id: 9007199254740993n, store: "Oslo" }]
```

DuckDB, Doris and Greptime supply named records. Iceberg SQL and Spark SQL supply positional rows. Both forms accept column names or objects with a `name` field. Give each column a unique, nonempty alias and each row one value per column. Use `null` for SQL NULL. The frame keeps native values such as `bigint` and applies its usual [missing-value rules](FEATURES.md#missing-values-and-arithmetic).

## Select features for a model

Use the `columns` option to read just the fields a model needs, in training order. Call `toMatrix()` to get a `number[][]` for a numerical library such as `sklearn-typescript`. It checks every selected value and reports the column name and row position for missing or nonfinite measurements. Keep the labels alongside the rows to match each prediction back to its source.

```js
import { DataFrame } from "pandas-typescript";

const records = [
  { station: "A", wind: 8, temperature: 13 },
  { station: "B", wind: 3, temperature: 17 },
];
const features = new DataFrame(records, {
  columns: ["temperature", "wind"],
  index: records.map(row => row.station),
});
console.log(features.toMatrix()); // [[13, 8], [17, 3]]
console.log(features.toMatrix(["wind"])); // [[8], [3]]
console.log(features.index); // ["A", "B"]
```

### Keep missing measurements distinct from zeros

Pass `{ naValue: NaN }` when the next step is a numeric imputer. A measured zero stays zero. You can also supply a finite replacement such as `0` when it has the right meaning for that column. The original frame keeps its missing cells.

```js
import { DataFrame } from "pandas-typescript";

const trips = new DataFrame({ stops: [0, null, 2] });
console.log(trips.toMatrix(["stops"], { naValue: NaN })); // [[0], [NaN], [2]]
```

## Work with labels

Arithmetic pairs values by label. Here the two measurements use different city orders. The result gives Berlin's change as 4 and Paris's as 2.

```ts
import { Series } from "pandas-typescript";

const sales = new Series([12, 25], { index: ["Paris", "Berlin"] });
const previous = new Series([21, 10], { index: ["Berlin", "Paris"] });
const change = sales.sub(previous);

console.log(change.index); // ["Berlin", "Paris"]
console.log(change.values); // [4, 2]
console.log(change.at("Paris")); // 2
```

## Keep column types through a calculation

The constructor infers the fields of row records and column arrays. Every cell can hold `null`. Selection and derived columns retain their field types.

```ts
import { DataFrame } from "pandas-typescript";

const items = new DataFrame([
  { item: "tea", price: 5, units: 3 },
  { item: "coffee", price: 8, units: 4 },
]);

const totals = items.assign({
  total: (df) => df.get("price").mul(df.get("units")),
});
const first: number | null = totals.at(0, "total"); // 15
const large = totals.filter(totals.get("total").ge(20));
console.log(large.select(["item", "total"]).toRecords());
// [{ item: "coffee", total: 32 }]
```

## Analyze a time series

Use `Date` values to form UTC time bins. Rolling windows count observations and retain the original labels.

```ts
import { DataFrame, toDatetime } from "pandas-typescript";

const readings = new DataFrame({
  time: toDatetime([
    "2024-02-29T01:00Z",
    "2024-02-29T01:15Z",
    "2024-02-29T02:05Z",
  ]),
  power: [1, 2, 4],
});

const halfHours = readings.resample("30min", { on: "time" }).mean();
console.log(halfHours.get("power").values); // [1.5, null, 4]
console.log(halfHours.get("power").interpolate().values); // [1.5, 2.75, 4]
console.log(readings.get("power").rolling(2).mean().values); // [null, 1.5, 3]
```

The 01:30 bin falls halfway between two observed means. Calling `interpolate()` on the evenly spaced bins estimates 2.75 for that interval and keeps the original time labels. The original series still records the gap as `null`.

## Development

| Command                | What it checks                                                                       |
| ---------------------- | ------------------------------------------------------------------------------------ |
| `npm test`             | Build and run the deterministic Node.js tests                                        |
| `npm run typecheck`    | Strict source compilation and typed consumer examples                                |
| `npm run test:package` | Pack, install offline in a temporary project, check declarations and run the example |
| `npm run bench`        | Construct and analyze 100,000 rows with result assertions                            |
| `npm run test:parity`  | Compare seeded datasets with a local Python pandas installation                      |

The optional comparison suite uses pandas 3.1.2 as its reference. Set `PYTHON` to a Python executable that has pandas installed. Set `CASES` to choose the number of generated datasets.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install pandas==3.1.2
PYTHON=.venv/bin/python CASES=200 npm run test:parity
```

The comparison checks labels, column order, dimensions, values, and the positions of `null` cells. It uses a numeric tolerance of `1e-9 × max(1, |reference|)`. The [API guide](FEATURES.md) describes the TypeScript conventions and the workflows covered.

## License

[Apache License 2.0](LICENSE)
