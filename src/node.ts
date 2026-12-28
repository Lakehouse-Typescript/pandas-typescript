import { DatabaseSync } from "node:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { serialize, deserialize } from "node:v8";
import type { GroupSpill, GroupState } from "./batch-groups.js";
import type { Scalar } from "./core.js";

// SQLite compares blobs bytewise. Encode core.compare's scalar type order,
// then signed numbers and UTF-16 code units in lexicographic order.
function orderKey(keys: Scalar[]) {
  const bytes: number[] = [];
  for (const value of keys) {
    if (value === null) {
      bytes.push(6);
      continue;
    }
    if (typeof value === "bigint") {
      const negative = value < 0n;
      const digits = (negative ? -value : value).toString();
      const size = Buffer.alloc(4);
      size.writeUInt32BE(negative ? 0xffffffff - digits.length : digits.length);
      bytes.push(0, negative ? 0 : 1, ...size);
      for (const d of digits)
        bytes.push(negative ? 57 - d.charCodeAt(0) : d.charCodeAt(0));
    } else if (typeof value === "boolean") bytes.push(1, +value);
    else if (typeof value === "string") {
      bytes.push(4);
      for (let i = 0; i < value.length; i++)
        bytes.push(1, value.charCodeAt(i) >>> 8, value.charCodeAt(i) & 255);
      bytes.push(0);
    } else {
      const b = Buffer.alloc(8);
      b.writeDoubleBE(+value || 0);
      if (b[0] & 128) for (let i = 0; i < 8; i++) b[i] ^= 255;
      else b[0] ^= 128;
      bytes.push(value instanceof Date ? 3 : 2, ...b);
    }
  }
  return Buffer.from(bytes);
}

/** Open a private scratch database on first overflow. Each iterator owns its files. */
export function sqliteSpill(directory = tmpdir()): () => GroupSpill {
  return () => {
    const root = mkdtempSync(join(directory, "pandas-groups-"));
    let db: DatabaseSync | undefined;
    function close() {
      try {
        db?.close();
      } finally {
        rmSync(root, { recursive: true, force: true });
      }
    }
    try {
      const store = (db = new DatabaseSync(join(root, "groups.db")));
      store.exec(`PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-2048;
        CREATE TABLE groups (id BLOB UNIQUE, ordering BLOB, data BLOB);
        CREATE INDEX sorted_groups ON groups(ordering);`);
      const get = store.prepare("SELECT data FROM groups WHERE id=?");
      const save =
        store.prepare(`INSERT INTO groups(id,ordering,data) VALUES(?,?,?)
        ON CONFLICT(id) DO UPDATE SET data=excluded.data`);
      return {
        get(id) {
          const row = get.get(Buffer.from(id, "utf16le"));
          return row
            ? (deserialize(row.data as Uint8Array) as GroupState)
            : undefined;
        },
        save(groups) {
          store.exec("BEGIN");
          for (const [id, state] of groups)
            save.run(
              Buffer.from(id, "utf16le"),
              orderKey(state.keys),
              serialize(state),
            );
          store.exec("COMMIT");
        },
        *results(sort) {
          const query = store.prepare(
            "SELECT data FROM groups ORDER BY " + (sort ? "ordering" : "rowid"),
          );
          for (const row of query.iterate())
            yield deserialize(row.data as Uint8Array) as GroupState;
        },
        close,
      };
    } catch (error) {
      close();
      throw error;
    }
  };
}
