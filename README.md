# pandas TypeScript

Read a CSV, join it to a price list and calculate sales by region. Use `Series` and `DataFrame` for time series, grouping and statistics with JavaScript arrays, dates and iterables.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Keep SQL column names](#keep-sql-column-names) · [Features](https://github.com/Lakehouse-Typescript/pandas-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/pandas-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Run the [sales example](examples/sales.mjs) from the repository root.

```sh
npm ci
npm run demo
```

The example keeps rows with a unit count and looks up each product’s price. The `m:1` check lets many orders share a SKU while requiring that SKU to appear at most once in the price list.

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

## Explore the results

East sold two teas at 5 each and four coffees at 8 each, for a total of 42. West sold four units for 23.

When prices change, use `mergeAsOf` to [match each sale to the price in effect at order time](FEATURES.md#match-a-price-at-the-time-of-an-order).

## Group larger datasets

[Stream Arrow and Parquet batches](FEATURES.md#group-a-stream) with `groupByBatches`. Choose a group limit and a page size, then use the optional SQLite adapter on Node.js to keep larger results on disk.

<a id="install-the-local-build"></a>

## Install from source

Run these commands from the repository root to test the package in a temporary project. The final command prints `DataFrame`, confirming that the installed package exports it.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { DataFrame } from 'pandas-typescript'; console.log(DataFrame.name)")
```

## Keep SQL column names

The [query result example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#keep-query-columns) builds a DataFrame from column names and rows. Inspect the column names before grouping so the same calculation works across engines.

[Analyze SQL results](GUIDE.md#analyze-sql-results) · [Prepare model features](GUIDE.md#select-features-for-a-model) · [Time series](GUIDE.md#analyze-a-time-series)
