# API guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

[Data model](#data-model) · [Missing values and arithmetic](#missing-values-and-arithmetic) · [Summaries and windows](#summaries-and-windows) · [Grouping and combining tables](#grouping-and-combining-tables) · [Arrow and Parquet batches](#arrow-and-parquet-batches) · [Text interchange](#text-interchange) · [Compatibility conventions](#compatibility-conventions)

## Data model

Use `new Series(values, { index, name })` and `new DataFrame(recordsOrColumns, { index, columns })`. `DataFrame.fromRows(matrix, columns)` gives each position in a matrix a column name. `fromRecords` and `fromColumns` offer explicit construction forms.

Use [typed matrix exchange](GUIDE.md#exchange-a-matrix-with-numpy-or-pytorch) to transfer numeric features and restore labels. `toMatrixView` exports row-major float32 or float64 data. `DataFrame.fromMatrixView` imports packed matrices and logical array or tensor views.

Columns have unique string names. Row labels support strings, numbers, booleans, bigints, dates, nulls, and tuples of these scalars. The default index starts at zero. Columns supplied as Series align by label. Array columns use positional order. For row records, pass `{ columns: ["x", "y"] }` to read just those fields in that order. Each omitted field contributes `null` to its column.

Operations return new containers. The containers copy input arrays and freeze their own arrays. Treat object-valued cells and Date instances as shared values. JavaScript numbers use double precision. Use `bigint` for exact whole-number storage, sums, and products.

| Task          | Methods                                                                                                        |
| ------------- | -------------------------------------------------------------------------------------------------------------- |
| Inspect       | `shape`, `size`, `length`, `empty`, `index`, `columns`, `dtype`, `dtypes`, `values`, `equals`                  |
| Select        | `get("x")`, `select(["x", "y"])`, `head`, `tail`, `slice`, `take`, `filter`, `query`                           |
| Locate        | `at(label, column)`, `iat(rowPosition, columnPosition)`, `loc([label])`, `iloc(position)`, `iloc([positions])` |
| Manage labels | `setIndex`, `resetIndex`, `reindex`, `rename`, `drop`, `sortIndex`, `sortValues`, `nlargest`, `nsmallest`      |
| Transform     | `assign`, `apply`, `applyRows`, `transform`, `map`, `pipe`, `replace`, `selectDtypes`                          |
| Export        | `toRecords`, `toDict`, `toCSV`, `iterrows`, `Series.toArray`, `Series.toFrame`                                 |

Use `column(name)` for a column name known at runtime. `get` checks names against inferred record keys. `slice(start, end)` uses an exclusive end. Negative positions count from the end. `loc` retains every occurrence of each requested label, and `at` expects a unique match. `filter` accepts a boolean array, an aligned boolean Series, or a predicate. `query` accepts a predicate.

`at` and `loc` use default row numbers directly. For custom labels, the first lookup builds a map of row positions using O(n) space. Later lookups on the same frame or Series reuse it. Indexes containing dates rebuild the map on each call because dates can change in place.

Use `orders.nlargest(10, ["revenue", "units"])` for the ten highest revenues, breaking ties by units. Use `latency.nsmallest(10)` for the ten lowest Series values. Both methods keep the original labels, prefer earlier rows on ties and put missing values last. For small limits on scalar keys, they track only the best row positions and copy just the selected rows. When the comparison reaches an object key such as a record, selection falls back to the full `sortValues` order.

## Missing values and arithmetic

`null`, `undefined`, `NaN`, and invalid dates share the internal representation `null`. Use `isna`, `notna`, `dropna`, `fillna`, `ffill`, and `bfill`. Series also supports linear `interpolate`, `where`, `isin`, and `between`. For frames, `dropna({ subset, how, thresh })` accepts a column selection, an any/all rule, or a minimum valid count.

Use `add`, `sub`, `mul`, `div`, `eq`, `ne`, `lt`, `le`, `gt`, and `ge` with scalars or labeled data. Frames align rows and columns. A Series operand on a frame broadcasts by column name. Identical row indexes pair positionally. Different indexes use sorted union alignment with repeated labels expanded into matching pairs. Arithmetic propagates missing cells. For missing values, `ne` returns true and the other comparisons return false.

For exact integer arithmetic, use `add`, `sub`, `mul` or `diff`. When either input for a column contains a `bigint`, the entire result column uses `bigint` for present values. Combine these values with safe integer numbers. Division uses JavaScript numbers.

```js
const orders = readJSON('[{"units":2,"cents":9007199254740993},{"units":3,"cents":5}]');
const revenue = orders.get("units").mul(orders.get("cents"));
revenue.values; // [18014398509481986n, 15n]
revenue.sum(); // 18014398509482001n
```

Filters, sorting, ranks, minima and maxima compare `bigint` and `number` by numeric value. For example, `ids.gt(0)` selects positive SQL integer IDs, and `ids.eq(5)` matches both `5` and `5n`. Use a bigint literal such as `9007199254740993n` for an exact 64-bit threshold. Index labels, join keys and group keys keep `5` and `5n` distinct.

Use `orders.duplicated("id")` to flag repeated IDs or `orders.dropDuplicates(["shop", "id"], "last")` to keep the last row for each pair in input order. The default `"first"` keeps the first occurrence. Pass `false` to remove every occurrence of repeated keys. Missing keys match each other, and `5` and `5n` stay distinct. Duplicate checks store one row position per distinct key.

## Summaries and windows

Floating-point sums keep small contributions when large values cancel. For example, `new Series([1e16, 1, -1e16]).cumsum().iat(-1)` returns `1`. Grouped, rolling and streaming sums use the same arithmetic, including when groups move to SQLite. Means divide the accumulated value before rounding the result.

Use `latency.rolling(50000, { minPeriods: 1 }).quantile(0.95)` for the 95th percentile of the last 50,000 rows, or `latency.expanding().median()` for the median so far. Both compute exact ranks and skip missing and infinite observations. For numeric data, a window of width `w` uses O(w) extra space and O(log w) amortized work per row.

For exact totals, combine `bigint` values with safe integer numbers. Each group with a `bigint` produces a `bigint` sum or product. Running products and running, rolling and expanding sums use the same precision throughout the series, even when the first wide integer arrives late.

```js
const sales = readJSON('[{"cents":9007199254740993},{"cents":2}]');
sales.get("cents").sum(); // 9007199254740995n
sales.get("cents").cumsum().values; // [9007199254740993n, 9007199254740995n]
```

Running, rolling and expanding minima and maxima keep the winning value's numeric type. Equal values such as `5n` and `5` keep the first occurrence in the window. For a `bigint` balance series, `balance.diff().abs()` gives each change in exact cents. Use `balance.rolling(7, { minPeriods: 1 }).max().sub(balance)` to measure the drop from the highest balance in the last seven observations.

- `count`, `sum`, `min`, `max`, `mean`, `median`, `quantile`, `var`, `std`, `nunique`, `describe`, `corr`, and `cov` summarize columns. Variance and standard deviation default to one degree of freedom. Correlation and covariance use pairwise valid observations.
- `Series.valueCounts`, `unique`, `duplicated`, `dropDuplicates`, and `rank` support frequency and ordering work. Ranking methods include average, min, max, first, and dense.
- `shift`, `diff`, `pctChange`, and `cumsum` preserve labels. Series adds `cumprod`, `cummin`, and `cummax`. Percentage change is a fractional change.
- Series and DataFrames support `rolling(width, { minPeriods, center })` and `expanding(minPeriods)`. Rolling requires a full window by default. Expanding starts with the first observation. DataFrames compute each column independently and keep the original row labels.
- Call `frame.rolling(20).var(0)` or `frame.expanding().std(0)` for population statistics. The default `ddof` is 1 for sample statistics. A window with `n` valid observations uses the divisor `n - ddof` and returns null when `n <= ddof`. Use `frame.rolling(20).quantile(0.95)` for each column’s 95th percentile.
- Series also supports custom window `apply` and exponential `ewm({ span, adjust, ignoreNA }).mean()`. Choose one of `alpha`, `span`, `com`, or `halflife` for exponential decay.
- `toDatetime` parses ISO strings and millisecond timestamps. UTC applies to ISO strings with an omitted offset. `dateRange(start, periods, frequency)` generates evenly spaced dates. The `dt` accessor exposes UTC calendar fields and `floor`.
- `frame.resample("15min", { on: "time" })` groups by fixed UTC intervals. Frequencies accept positive multiples of ms, s, min, h, and D. Use the Date index by omitting `on`. `closed`, `label`, and `origin` control boundaries. The default `maxBins` is 1,000,000. Empty bins use zero for count and sum, and null for mean.
- `Series.str` supports case conversion, stripping, Unicode code-point length and slicing, splitting, literal and regular-expression matching, and replacement.

## Grouping and combining tables

`groupBy("region")` sorts group labels, skips missing keys, and places keys in the index by default. Set `sort: false` for discovery order, `dropna: false` to keep missing keys, or `asIndex: false` for key columns. Multiple keys create tuple labels with named levels.

```ts
const summary = orders.groupBy(["region", "sku"]).agg({
  units: ["sum", "max"],
  typical: { column: "units", agg: "median" },
});
```

Each aggregation has a flat output name, such as `units_sum` or `typical`. A callback receives a Series. `size()` returns a frame with a size column. Groups support iteration, `getGroup`, `head`, `tail`, `filter`, `apply`, and `cumcount`.

`transform(column, operation)` returns a Series in the original row order. A scalar result repeats across the group. A returned Series must have the group's length. Values match by row label within the group, so `orders.groupBy("region").transform("units", s => s.sortValues().cumsum())` assigns each running total to the order that produced it. Missing labels yield null. A result with duplicate labels must keep the original index order.

| Operation                             | Behavior                                                                                                                                                                                                                   |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `merge`                               | Match `on` or paired `leftOn` and `rightOn` keys. Inner, left, right, outer, cross, left_anti, and right_anti joins support repeated keys. Null keys match. Use `validate` for cardinality and `indicator` for provenance. |
| `join`                                | Match row indexes, with `lsuffix` and `rsuffix` for shared column names.                                                                                                                                                   |
| `concat`                              | Stack rows or set `axis: 1` to align columns by row index. Choose `join: "inner"` for intersection and `ignoreIndex: true` for fresh labels.                                                                               |
| `melt`                                | Retain `idVars` and turn `valueVars` into variable/value rows.                                                                                                                                                             |
| `pivot`, `pivotTable`                 | Spread a single values column across stringified headings. Pivot expects unique cells. Pivot tables aggregate repeats with `aggfunc`.                                                                                      |
| `transpose`, `T`, `explode`           | Swap axes using stringified row labels, or expand an array-valued column into rows.                                                                                                                                        |
| `factorize`, `getDummies`, `crosstab` | Produce category codes and uniques, boolean indicators, and frequency tables with optional normalization.                                                                                                                  |

### Check merge keys

Use `orders.merge(prices, { on: "sku", validate: "m:1" })` to catch duplicate prices before they multiply order rows. The check covers the entire price list, including SKUs awaiting their first order. Repeated null keys also count as duplicates.

- `"1:1"` or `"one_to_one"` checks both sides.
- `"1:m"` or `"one_to_many"` checks the left side.
- `"m:1"` or `"many_to_one"` checks the right side.
- `"m:m"` or `"many_to_many"` allows repeats on both sides. This is the default.

Other values throw a `TypeError`. For `left_anti` and `right_anti`, the result keeps the row numbers of the corresponding left or right join. With `sort: true`, those numbers refer to the sorted join.

### Match a price at the time of an order

Sort both frames by time across all products. The default backward search picks the latest price in effect for each SKU. The first tea order keeps its original price through a later change.

```js
import { DataFrame } from "pandas-typescript";

const orders = new DataFrame({ at: [2, 4, 6], sku: ["tea", "rice", "tea"] });
const prices = new DataFrame({
  since: [1, 3, 5],
  sku: ["tea", "tea", "rice"],
  price: [5, 7, 9],
});
const priced = orders.mergeAsOf(prices, {
  leftOn: "at",
  rightOn: "since",
  by: "sku",
});
priced.get("price").toArray(); // [5, null, 7]
```

`mergeAsOf(left, right, options)` and `merge_asof` also work as standalone functions. Each left row produces one output row. Unmatched fields are null. Use `on` for a shared time column, or choose `leftOn` and `rightOn` individually. Either side can use its index with `leftIndex: true` or `rightIndex: true`. Index joins keep the left labels. Column joins start at zero.

- Use ascending, present keys of the same type on both sides. Choose finite numbers, dates or bigint timestamps. Set `tolerance` to the largest accepted distance, in milliseconds for dates or in the same units as a numeric key.
- Use `by` for one or more matching columns, or `leftBy` and `rightBy` for different names. Group keys follow the same typed equality as `merge`. Set `suffixes` to name overlapping columns.
- Choose `direction: "forward"` for the first matching row at or after the observation, or `"nearest"` for the closest row. Ties favor the backward match. Backward selects the last duplicate, forward the first. Use `allowExactMatches: false` for strict time comparisons.

With `leftIndex: true` and `rightOn`, a fully matched join keeps the matched timestamps in the right column. If any row is unmatched, pandas uses the left index for the entire shared time column. To keep both timestamps even when matches are missing, use separate columns with distinct `leftOn` and `rightOn` names.

## Arrow and Parquet batches

Use `fromBatches` with Arrow record batches or Parquet column batches. Each frame owns its column arrays, keeps nulls and bigint IDs, and continues the row index across batches. The iterator reads one input batch at a time. Set `batchRows` on both the reader and the frame iterator to control memory use. The default frame limit is 8192 rows.

```js
import { fromBatches } from "pandas-typescript";
import { streamParquetBatches } from "parquet-typescript";

const batches = streamParquetBatches(bytes, { columns: ["id", "city"], batchRows: 4096 });
for await (const frame of fromBatches(batches, { batchRows: 1024 })) {
  console.log(frame.get("city").valueCounts());
}
```

For Arrow, pass a table, a record batch, a stream of batches such as `readIPCStream(chunks)`, or an indexed file from `openIPCFile` or `openIPCFileAsync`. File readers fetch a batch on demand. Use `table.batches` to keep the original batch boundaries. Use `columns` to select or reorder fields and `signal` to check cancellation between frames. Breaking the loop closes the source iterator. Run `npm run test:batches` with built Arrow and Parquet sibling checkouts to verify both formats.

### Group a stream

`groupByBatches` reads the grouping keys and aggregate inputs once. Each key can reappear in any later batch. After the last input batch, the iterator yields each completed group once, in pages of up to `batchRows` rows.

```ts
import { groupByBatches } from "pandas-typescript";
import { sqliteSpill } from "pandas-typescript/node";

for await (const page of groupByBatches(
  batches,
  "city",
  { rows: { column: "id", agg: "size" }, latest: { column: "id", agg: "last" } },
  { batchRows: 1024, maxGroups: 4096, spill: sqliteSpill(), asIndex: false },
)) {
  console.log(page.values);
}
```

Use `derive` to create a key or a reduction input as values arrive. This example groups trips into 15-minute intervals and sums integer fares exactly.

```js
import { openIPCFile } from "arrow-typescript";
import { aggregateBatches } from "pandas-typescript";

const trips = openIPCFile(bytes, { columns: ["station", "ended_ms", "fare"] });
const demand = await aggregateBatches(
  trips,
  ["station", "interval"],
  { rides: { column: "fare", agg: "size" }, fare: "sum" },
  {
    derive: {
      interval: {
        column: "ended_ms",
        map: (ms) => ms / 900000n - (ms % 900000n < 0n ? 1n : 0n),
      },
      fare: { column: "fare", map: BigInt },
    },
    asIndex: false,
  },
);
```

Each `column` names a physical field, even when the output shares its name. A single vector read supplies every use of that field in a row. Each selected expression runs once per present value and passes missing cells through as null. Use `size` to count every ride and `count` to count recorded fares.

The default cache holds 65,536 groups. Choose `maxGroups` based on the number of reductions and the size of your keys and values. Memory includes the reader's current batch, a set of projected values for the current row, active groups and the output page. The in-memory path raises a `RangeError` on overflow. On Node.js 22.13+, 23.5+ or 24+, `sqliteSpill(directory?)` opens a private scratch database on the first overflow. Space on disk grows with the number and size of groups. Completion, cancellation, errors and early loop exit release the scratch files. The main entry point also works in browsers.

Use `await aggregateBatches(batches, by, spec, options)` to collect the final result as one DataFrame when it fits in memory. Both APIs take the usual `sort`, `dropna`, `asIndex` and named aggregation options. A single column accepts a list of operations such as `{ units: ["sum", "mean"] }`. Use `signal` to cancel.

Supported reductions are `size`, `count`, `first`, `last`, `min`, `max`, `any`, `all`, `sum`, `prod`, `mean`, sample `std` and sample `var`. Group keys and retained values are scalars. Numeric reductions accept numbers and booleans. Sums and products keep exact integer precision when a group combines `bigint` values and safe integers across batches or spills. The memory for an exact product grows with its number of digits. Use eager grouping for string concatenation, exact medians, distinct counts and custom callbacks.

## Text interchange

`readCSV` accepts CSV text. Use `sep`, `quote`, `header`, `names`, `usecols`, `indexCol`, `skiprows`, `nrows`, `naValues`, `keepDefaultNA`, and `dtype` to control parsing. Quoted fields support embedded line breaks and doubled quotes. Set `dtype: { id: "string" }` to preserve leading zeros. Automatic inference keeps integers beyond JavaScript's safe range as text. Explicit `bigint` converts integer strings exactly.

`toCSV()` writes data columns with a header. Use `{ index: true }` to include labels. `readJSON` and `writeJSON` use records by default. Choose `orient: "columns"` for column arrays, `orient: "split"` for index, columns and matrix data, or `lines: true` for newline-delimited records. File and network access belong to the calling application.

`readJSON` keeps plain integers outside JavaScript’s safe range as `bigint`, including nested values and split index labels. Choose `largeIntegers: "string"` for exact decimal text or `largeIntegers: "number"` for standard `JSON.parse` rounding. Safe integers, fractions and exponents use `number`. Quoted IDs stay strings. `writeJSON` writes each `bigint` as a quoted decimal string.

```js
const orders = readJSON('[{"id":9007199254740992},{"id":9007199254740993}]');
orders.get("id").nunique(); // 2
writeJSON(orders); // '[{"id":"9007199254740992"},{"id":"9007199254740993"}]'
```

## Compatibility conventions

The package follows pandas behavior for the operations in the local comparison suite. It uses eager in-memory tables, unique string columns, nullable JavaScript values, and UTC dates at millisecond precision. The API uses explicit methods for indexing and arithmetic. Common aliases include `read_csv`, `read_json`, `to_numeric`, `to_datetime`, `date_range`, `get_dummies`, `groupby`, `set_index`, `reset_index`, `sort_values`, `drop_duplicates`, `value_counts`, `pct_change` on Series, `pivot_table`, and `to_csv`.

The reference suite exercises randomized numeric and categorical records with missing cells and duplicate keys. It checks Series and frame alignment, ranks, statistics, rolling and exponential windows, grouped aggregations and transforms, joins, pivots, melting, concatenation, category encoding, cross-tabs, and time bins. The local Node.js suite also checks text parsing, input validation, composite keys, date boundaries, precision, and empty tables.
