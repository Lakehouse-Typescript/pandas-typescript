# pandas DataFrame recipes

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Features](FEATURES.md)

[Analyze SQL results](#analyze-sql-results) · [Select features for a model](#select-features-for-a-model) · [Work with labels](#work-with-labels) · [Keep column types through a calculation](#keep-column-types-through-a-calculation) · [Analyze a time series](#analyze-a-time-series)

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

For positional results, use a tuple such as
`QueryResult<readonly [bigint, string | null], readonly ["id", "item"]>`.
An inline selection or a list declared with `as const` keeps each field's
type. With `select(["id", ...names])`, `id` stays required and the fields
chosen at runtime are optional. Check for `undefined` to distinguish a
missing field from a SQL `null`.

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

### Exchange a matrix with NumPy or PyTorch

Use `toMatrixView` to collect selected features into a single row-major typed array. Its shape is `[rows, columns]`. The default `float64` preserves JavaScript number precision. Choose `float32` for a smaller buffer with single-precision rounding. Both formats use the same finite-number and `naValue` rules as `toMatrix`. Values that overflow the selected format raise a range error.

```js
import { DataFrame } from "pandas-typescript";
import np from "numpy-typescript";

const trips = new DataFrame(
  { distance: [8, 12], stops: [2, 3] },
  { index: [9007199254740993n, 9007199254740995n] },
);
const columns = ["stops", "distance"];
const batch = trips.toMatrixView(columns, { dtype: "float32" });
const x = np.fromView(batch);
console.log(x.get(0, 1)); // 8
const reversed = DataFrame.fromMatrixView(np.flip(x, 1), ["distance", "stops"], {
  index: trips.index,
});
console.log(reversed.at(9007199254740993n, "distance")); // 8
```

The buffer belongs to the caller, so a worker can take ownership of `batch.data.buffer` while the frame keeps its values. Keep exact identifiers in the index. `fromMatrixView` copies either a packed floating-point matrix or a rank-two view with `shape` and `get(row, column)`, including a transposed array or a PyTorch tensor. It stores `NaN` as a missing cell.

With built sibling checkouts of `numpy-typescript` and `pytorch-typescript`, run `node scripts/matrix-interop.mjs` to check both paths.

### Keep missing measurements distinct from zeros

Use `toMaskedMatrix` to send a floating-point buffer and a matching byte mask to NumPy. Each missing observation has a mask byte of `1`. Both buffers belong to the caller. Each measured zero has a mask byte of `0`.

```js
import np from "numpy-typescript";
import { DataFrame } from "pandas-typescript";

const trips = new DataFrame({ stops: [0, null, 4], km: [3, 5, null] });
const features = np.ma.fromView(trips.toMaskedMatrix());
console.log(features.count(0).tolist()); // [2, 2]
console.log(features.mean(0).filled(NaN).tolist()); // [2, 4]

const restored = DataFrame.fromMatrixView(features, ["stops", "km"]);
console.log(restored.values); // [[0, 3], [null, 5], [4, null]]
```

`fromMatrixView` accepts the packed result directly or reads a logical masked array, including transposed and reversed views. It stores masked cells and NaNs as missing values. Keep exact identifiers in the frame index.

The [masked readings example](examples/masked.mjs) takes a sliced Arrow fixed-size list through NumPy and a labeled frame, then exports one feature as a nullable Arrow column. Install `arrow-typescript`, `numpy-typescript` and `pandas-typescript` together to run it.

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

The 01:30 bin falls halfway between two observed means. Calling `interpolate()` on the evenly spaced bins estimates 2.75 for that interval and keeps the original time labels. The original series keeps `null` at 01:30.

## Development

| Command                | What it checks                                                                       |
| ---------------------- | ------------------------------------------------------------------------------------ |
| `npm test`             | Build and run the deterministic Node.js tests                                        |
| `npm run typecheck`    | Strict source compilation and typed consumer examples                                |
| `npm run test:package` | Pack, install offline in a temporary project, check declarations and run the example |
| `npm run bench`        | Construct and analyze 100,000 rows with result assertions                            |
| `npm run bench:groups` | Stream one million rows over 250,000 keys with 128 active groups and verify every result |
| `npm run test:batches` | Read Arrow IPC and Parquet data and group shared keys across both sources |
| `npm run test:parity`  | Compare seeded datasets with a local Python pandas installation                      |

The optional comparison suite uses pandas 3.1.2 as its reference. Set `PYTHON` to a Python executable that has pandas installed. Set `CASES` to choose the number of generated datasets.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install pandas==3.1.2
PYTHON=.venv/bin/python CASES=200 npm run test:parity
```

The comparison checks labels, column order, dimensions, values, and the positions of `null` cells. It uses a numeric tolerance of `1e-9 × max(1, |reference|)`. The [API guide](FEATURES.md) describes the TypeScript conventions and the workflows covered.
