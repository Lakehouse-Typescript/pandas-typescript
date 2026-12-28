import { assertLength, distinct, integer } from "./core.js";
import { DataFrame } from "./frame.js";

/** Structural subset shared by Arrow record batches and tables. */
export interface ArrowBatch {
  readonly numRows: number;
  readonly schema: { readonly fields: readonly { readonly name: string }[] };
  getChildAt(
    index: number,
  ): { readonly length: number; get(index: number): unknown } | null;
}

/** Column batches from streamParquetBatches, including empty projections. */
export interface ParquetBatch {
  readonly rowCount: number;
  readonly columns: Readonly<Record<string, ArrayLike<unknown>>>;
}

export interface BatchOptions {
  /** Maximum rows per frame. Smaller source batches keep their boundaries. */
  batchRows?: number;
  columns?: readonly string[];
  signal?: AbortSignal;
}

type Batch = ArrowBatch | ParquetBatch;

function reader(batch: Batch, name: string, index: number) {
  if ("numRows" in batch) {
    const column = batch.getChildAt(index);
    if (!column) throw new TypeError("Missing Arrow column " + name);
    assertLength(column.length, batch.numRows);
    return (i: number) => column.get(i);
  }
  const column = batch.columns[name];
  assertLength(column.length, batch.rowCount);
  return (i: number) => column[i];
}

/** Yield owned DataFrames without collecting the input stream or constructing row records. */
export async function* fromBatches(
  batches: AsyncIterable<Batch> | Iterable<Batch>,
  { batchRows = 8192, columns, signal }: BatchOptions = {},
): AsyncGenerator<DataFrame> {
  integer(batchRows, 1);
  signal?.throwIfAborted();
  let selected = columns && distinct([...columns]);
  let offset = 0;
  for await (const batch of batches) {
    signal?.throwIfAborted();
    const count = integer(
      "numRows" in batch ? batch.numRows : batch.rowCount,
      0,
    );
    const fields = distinct(
      "numRows" in batch
        ? batch.schema.fields.map((field) => field.name)
        : Object.keys(batch.columns),
    );
    selected ??= fields;
    if (!columns) assertLength(fields.length, selected.length);
    const positions = new Map(fields.map((name, i) => [name, i]));
    const readers = selected.map((name) => {
      const index = positions.get(name);
      if (index === undefined)
        throw new RangeError("Missing batch column " + name);
      return reader(batch, name, index);
    });
    for (let start = 0; start < count || start === 0; start += batchRows) {
      const length = Math.min(count - start, batchRows);
      const index = Array.from({ length }, (_, i) => offset + i);
      const data = Object.fromEntries(
        selected.map((name, i) => [
          name,
          Array.from({ length }, (_, j) => readers[i](start + j)),
        ]),
      );
      yield new DataFrame(data, { columns: selected, index });
      signal?.throwIfAborted();
      offset += length;
    }
  }
}
