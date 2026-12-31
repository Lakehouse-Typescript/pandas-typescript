import { linearQuantile } from "./stats.js";

// Each heap stores source rows. Their original order breaks ties, including
// between -0 and +0, just as a stable sort of the current window would.
class RowHeap {
  readonly rows: number[] = [];
  private readonly values: number[] = [];

  constructor(
    private readonly positions: Uint32Array | undefined,
    private readonly max: boolean,
  ) {}

  get top() {
    return this.values[0];
  }

  private before(value: number, row: number, i: number) {
    const order = value - this.values[i] || row - this.rows[i];
    return this.max ? order > 0 : order < 0;
  }

  private put(i: number, value: number, row: number) {
    this.values[i] = value;
    this.rows[i] = row;
    if (this.positions) {
      this.positions[row % this.positions.length] = i;
    }
  }

  push(value: number, row: number, i = this.rows.length) {
    while (i > 0) {
      const parent = Math.floor((i - 1) / 2);
      if (!this.before(value, row, parent)) {
        break;
      }
      this.put(i, this.values[parent], this.rows[parent]);
      i = parent;
    }
    this.put(i, value, row);
  }

  remove(i: number) {
    const row = this.rows.pop()!;
    const value = this.values.pop()!;
    if (i < this.rows.length) {
      // The last row may belong above or below the vacancy.
      while (2 * i + 1 < this.rows.length) {
        let child = 2 * i + 1;
        if (
          child + 1 < this.rows.length &&
          this.before(this.values[child + 1], this.rows[child + 1], child)
        ) {
          child++;
        }
        if (this.before(value, row, child)) {
          break;
        }
        this.put(i, this.values[child], this.rows[child]);
        i = child;
      }
      this.push(value, row, i);
    }
  }

  moveTopTo(other: RowHeap) {
    other.push(this.top, this.rows[0]);
    this.remove(0);
  }
}

export class WindowQuantile {
  private readonly lower: RowHeap;
  private readonly upper: RowHeap;
  private readonly positions?: Uint32Array;

  constructor(length: number, width: number, offset: number) {
    // A row expires before its slot is reused. Expanding windows never evict.
    if (width < length + offset) {
      this.positions = new Uint32Array(Math.min(width, length));
    }
    this.lower = new RowHeap(this.positions, true);
    this.upper = new RowHeap(this.positions, false);
  }

  add(row: number, value: number) {
    // A new tie sorts after all existing rows.
    if (!this.upper.rows.length || value < this.upper.top) {
      this.lower.push(value, row);
    } else {
      this.upper.push(value, row);
    }
  }

  remove(row: number) {
    const slots = this.positions!;
    const i = slots[row % slots.length];
    const heap = this.lower.rows[i] === row ? this.lower : this.upper;
    heap.remove(i);
  }

  result(q: number, minimum: number) {
    const { lower, upper } = this;
    const n = lower.rows.length + upper.rows.length;
    if (!n || n < minimum) {
      return null;
    }
    // Place the two ranks used for interpolation at the roots.
    const p = (n - 1) * q;
    const rank = Math.floor(p);
    while (lower.rows.length > rank + 1) {
      lower.moveTopTo(upper);
    }
    while (lower.rows.length < rank + 1) {
      upper.moveTopTo(lower);
    }
    return p === rank
      ? lower.top
      : linearQuantile(lower.top, upper.top, p - rank);
  }
}
