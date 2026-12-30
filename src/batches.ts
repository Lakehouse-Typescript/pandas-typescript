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

/** Indexed IPC files expose their batches on demand, synchronously or by range. */
export interface ArrowFile {
  readonly numRecordBatches: number;
  readonly schema: ArrowBatch["schema"];
  readBatch(index: number): ArrowBatch | Promise<ArrowBatch>;
}

export type BatchSource =
  Batch | ArrowFile | AsyncIterable<Batch> | Iterable<Batch>;

async function* indexed(file: ArrowFile, signal?: AbortSignal) {
  const count = integer(file.numRecordBatches, 0);
  if (!count) {
    // Keep the schema and its physical order even for a file with no batches.
    yield {
      numRows: 0,
      schema: file.schema,
      getChildAt: () => ({ length: 0, get: () => null }),
    };
  }
  for (let i = 0; i < count; i++) {
    signal?.throwIfAborted();
    yield await file.readBatch(i);
  }
}

export function batchesOf(source: BatchSource, signal?: AbortSignal) {
  // Arrow tables and record batches also iterate over rows. Prefer their vectors.
  if (
    ("numRows" in source && "getChildAt" in source) ||
    ("rowCount" in source && "columns" in source)
  ) {
    return [source];
  }
  if ("numRecordBatches" in source && "readBatch" in source) {
    return indexed(source, signal);
  }
  return source;
}

function reader(batch: Batch, name: string, index: number) {
  if ("numRows" in batch) {
    const column = batch.getChildAt(index);
    if (!column || typeof column.get !== "function") {
      throw new TypeError("Missing Arrow column " + name);
    }
    assertLength(column.length, batch.numRows);
    return (i: number) => column.get(i);
  }
  const column = batch.columns[name];
  assertLength(column.length, batch.rowCount);
  return (i: number) => column[i];
}

/** Resolve field positions once per batch, including when the input order changes. */
export function projectBatch(
  batch: Batch,
  columns?: readonly string[],
  matchWidth = false,
) {
  const count = integer("numRows" in batch ? batch.numRows : batch.rowCount, 0);
  const fields = distinct(
    "numRows" in batch
      ? batch.schema.fields.map((field) => field.name)
      : Object.keys(batch.columns),
  );
  const selected = columns ?? fields;
  if (matchWidth) {
    assertLength(fields.length, selected.length);
  }
  const positions = new Map(fields.map((name, i) => [name, i]));
  const readers = selected.map((name) => {
    const index = positions.get(name);
    if (index === undefined) {
      throw new RangeError("Missing batch column " + name);
    }
    return reader(batch, name, index);
  });
  return { count, selected, readers };
}

/** Yield owned DataFrames without collecting the input stream or constructing row records. */
export async function* fromBatches(
  batches: BatchSource,
  { batchRows = 8192, columns, signal }: BatchOptions = {},
): AsyncGenerator<DataFrame> {
  integer(batchRows, 1);
  signal?.throwIfAborted();
  let selected = columns && distinct([...columns]);
  let offset = 0;
  for await (const batch of batchesOf(batches, signal)) {
    signal?.throwIfAborted();
    const view = projectBatch(batch, selected, !columns);
    const { count, readers } = view;
    selected ??= view.selected;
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
