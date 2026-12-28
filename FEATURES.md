# API guide

## Data model

Use `new Series(values, { index, name })` and `new DataFrame(recordsOrColumns, { index, columns })`. `DataFrame.fromRows(matrix, columns)` gives each position in a matrix a column name. `fromRecords` and `fromColumns` offer explicit construction forms.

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

## Missing values and arithmetic

`null`, `undefined`, `NaN`, and invalid dates share the internal representation `null`. Use `isna`, `notna`, `dropna`, `fillna`, `ffill`, and `bfill`. Series also supports linear `interpolate`, `where`, `isin`, and `between`. For frames, `dropna({ subset, how, thresh })` accepts a column selection, an any/all rule, or a minimum valid count.

Use `add`, `sub`, `mul`, `div`, `eq`, `ne`, `lt`, `le`, `gt`, and `ge` with scalars or labeled data. Frames align rows and columns. A Series operand on a frame broadcasts by column name. Identical row indexes pair positionally. Different indexes use sorted union alignment with repeated labels expanded into matching pairs. Arithmetic propagates missing cells. Comparisons with missing values return false except for `ne`.

Filters, sorting, ranks, minima and maxima compare `bigint` and `number` by numeric value. For example, `ids.gt(0)` selects positive SQL integer IDs, and `ids.eq(5)` matches both `5` and `5n`. Use a bigint literal such as `9007199254740993n` for an exact 64-bit threshold. Index labels, join keys and group keys keep `5` and `5n` distinct.

## Summaries and windows

- `count`, `sum`, `min`, `max`, `mean`, `median`, `quantile`, `var`, `std`, `nunique`, `describe`, `corr`, and `cov` summarize columns. Variance and standard deviation default to one degree of freedom. Correlation and covariance use pairwise valid observations.
- `Series.valueCounts`, `unique`, `duplicated`, `dropDuplicates`, and `rank` support frequency and ordering work. Ranking methods include average, min, max, first, and dense.
- `shift`, `diff`, `pctChange`, and `cumsum` preserve labels. Series adds `cumprod`, `cummin`, and `cummax`. Percentage change is a fractional change.
- `rolling(width, { minPeriods, center })` uses observation counts. A full window is the default. Series adds `expanding(minPeriods)`, custom window `apply`, and exponential `ewm({ span, adjust, ignoreNA }).mean()`. Choose one of `alpha`, `span`, `com`, or `halflife` for exponential decay.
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

Each aggregation has a flat output name, such as `units_sum` or `typical`. A callback receives a Series. `transform(column, operation)` returns a Series aligned to the input rows. `size()` returns a frame with a size column. Groups support iteration, `getGroup`, `head`, `tail`, `filter`, `apply`, and `cumcount`.

| Operation                             | Behavior                                                                                                                                                                                                                   |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `merge`                               | Match `on` or paired `leftOn` and `rightOn` keys. Inner, left, right, outer, cross, left_anti, and right_anti joins support repeated keys. Null keys match. Use `validate` for cardinality and `indicator` for provenance. |
| `join`                                | Match row indexes, with `lsuffix` and `rsuffix` for shared column names.                                                                                                                                                   |
| `concat`                              | Stack rows or set `axis: 1` to align columns by row index. Choose `join: "inner"` for intersection and `ignoreIndex: true` for fresh labels.                                                                               |
| `melt`                                | Retain `idVars` and turn `valueVars` into variable/value rows.                                                                                                                                                             |
| `pivot`, `pivotTable`                 | Spread a single values column across stringified headings. Pivot expects unique cells. Pivot tables aggregate repeats with `aggfunc`.                                                                                      |
| `transpose`, `T`, `explode`           | Swap axes using stringified row labels, or expand an array-valued column into rows.                                                                                                                                        |
| `factorize`, `getDummies`, `crosstab` | Produce category codes and uniques, boolean indicators, and frequency tables with optional normalization.                                                                                                                  |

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

Pass `table.batches` for Arrow. Use `columns` to select or reorder fields and `signal` to check cancellation between frames. Breaking the loop closes the source iterator. Run `npm run test:batches` with built Arrow and Parquet sibling checkouts to verify both formats.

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

The default cache holds 65,536 groups. Choose `maxGroups` based on the number of reductions and the size of your keys and values. Memory includes the reader's current batch, projected frame, active groups and output page. The in-memory path raises a `RangeError` on overflow. On Node.js 22.13+, 23.5+ or 24+, `sqliteSpill(directory?)` opens a private scratch database on the first overflow. Space on disk grows with the number and size of groups. Completion, cancellation, errors and early loop exit release the scratch files. The main entry point also works in browsers.

Use `await aggregateBatches(batches, by, spec, options)` to collect the final result as one DataFrame when it fits in memory. Both APIs take the usual `sort`, `dropna`, `asIndex` and named aggregation options. A single column accepts a list of operations such as `{ units: ["sum", "mean"] }`. Use `signal` to cancel.

Supported reductions are `size`, `count`, `first`, `last`, `min`, `max`, `any`, `all`, `sum`, `mean`, sample `std` and sample `var`. Group keys and retained values are scalars. Numeric reductions accept numbers and booleans. Summing bigint values keeps exact integer precision. Use eager grouping for string concatenation, exact medians, distinct counts and custom callbacks.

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

The reference suite exercises randomized numeric and categorical records with missing cells and duplicate keys. It checks Series and frame alignment, ranks, statistics, rolling and exponential windows, grouped aggregations and transforms, joins, pivots, melting, concatenation, category encoding, cross-tabs, and time bins. The local Node.js suite additionally covers text parsing, invalid inputs, composite keys, date boundaries, precision, and empty tables.
