// Run `npm run demo` from the repository root.

import { DataFrame, readCSV } from "pandas-typescript";

const orders = readCSV(`region,sku,units
West,tea,3
East,tea,2
East,coffee,4
West,coffee,1
East,tea,
`);
const prices = new DataFrame({ sku: ["tea", "coffee"], price: [5, 8] });
const priced = orders
  .dropna({ subset: "units" })
  .merge(prices, { on: "sku", validate: "m:1" });
const report = priced
  .assign({ revenue: (df) => df.get("units").mul(df.get("price")) })
  .groupBy("region", { asIndex: false })
  .agg({ orders: { column: "sku", agg: "size" }, units: "sum", revenue: "sum" })
  .sortValues("revenue", { ascending: false });

console.log(report.toCSV().trimEnd());
