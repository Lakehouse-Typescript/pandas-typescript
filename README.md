# pandas TypeScript — DataFrames, CSV analysis and time series

Join tables, group rows and compute statistics with labeled `Series` and `DataFrame` objects in TypeScript or JavaScript. The library runs on standard arrays, dates and iterables.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/pandas-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/pandas-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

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

For changing prices, [match each sale to the price in effect at order time](FEATURES.md#match-a-price-at-the-time-of-an-order) with `mergeAsOf`.

## Group larger datasets

[Stream Arrow and Parquet batches](FEATURES.md#group-a-stream) with `groupByBatches`. Choose a group limit and a page size, then use the optional SQLite adapter on Node.js to keep larger results on disk.

## Explore the results

East sold six units for a total of 42. West sold four for 23. The `m:1` check verifies that each SKU maps to a single price.

[Analyze SQL results](GUIDE.md#analyze-sql-results) · [Prepare model features](GUIDE.md#select-features-for-a-model) · [Time series](GUIDE.md#analyze-a-time-series)
