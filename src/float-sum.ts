// The spill store serializes these fields along with the rest of each group.
// Exact additions need only total. Lower terms occupy disjoint significand bits.
export type FloatSum = {
  total?: number;
  parts?: number[];
  units?: number;
};

const unit = 2 ** 1023;
const bits = new DataView(new ArrayBuffer(8));

export function addFloat(state: FloatSum, x: number) {
  const high = state.total ?? 0;
  if (!Number.isFinite(x) || !Number.isFinite(high)) {
    state.total = high + x;
    return;
  }

  // Split off whole units so two finite remainders always fit when added.
  if (Math.abs(x) >= unit) {
    const sign = Math.sign(x);
    state.units = (state.units ?? 0) + sign;
    x -= sign * unit;
  }
  let parts = state.parts;
  const length = parts?.length ?? 0;
  let kept = 0;
  for (let i = 0; i <= length; i++) {
    let y = i === length ? high : parts![i];
    if (Math.abs(y) > Math.abs(x)) {
      const swap = x;
      x = y;
      y = swap;
    }
    // FastTwoSum recovers the exact rounding error, smallest terms first.
    const sum = x + y;
    const error = y - (sum - x);
    if (error !== 0) {
      parts ??= state.parts = [];
      parts[kept++] = error;
    }
    x = sum;
  }
  if (Math.abs(x) >= unit) {
    const sign = Math.sign(x);
    state.units = (state.units ?? 0) + sign;
    x -= sign * unit;
  }
  if (!x && kept) x = parts![--kept];
  if (parts && kept < parts.length) parts.length = kept;
  state.total = x;
}

// Express any finite double in units of the smallest positive double.
function ticks(x: number) {
  bits.setFloat64(0, Math.abs(x));
  const raw = bits.getBigUint64(0);
  const exponent = raw >> 52n;
  const hidden = 1n << 52n;
  const fraction = raw & (hidden - 1n);
  const n = exponent ? (hidden + fraction) << (exponent - 1n) : fraction;
  return x < 0 ? -n : n;
}

export function floatResult(state: FloatSum, divisor = 1) {
  const { total = 0, parts, units = 0 } = state;
  if (!Number.isFinite(total)) return total;
  if (!units) {
    if (!parts?.length) return total / divisor;
    if (divisor === 1 && parts.length === 1) return total + parts[0];

    // Most moving averages can be rounded in double precision. Split the
    // quotient so each product with a 26-bit count fits in 53 bits.
    const q = total / divisor,
      magnitude = Math.abs(q);
    // Cancellation can leave two large terms. In that case the rounding
    // error in the correction itself can exceed the margin below.
    if (
      divisor < 2 ** 26 &&
      magnitude >= 2 ** -900 &&
      magnitude <= 2 ** 900 &&
      Math.abs(parts[parts.length - 1]) <= Math.abs(total) * 2 ** -48
    ) {
      const split = (2 ** 27 + 1) * q;
      const upper = split - (split - q);
      let residual = total - upper * divisor - (q - upper) * divisor;
      for (const part of parts) residual += part;
      const correction = residual / divisor;
      const margin = magnitude * 2 ** -90;
      const lower = q + (correction - margin);
      if (lower === q + (correction + margin)) return lower;
    }
  }

  // At a rounding boundary or extreme scale, divide before rounding and
  // break ties toward the even significand, including for subnormals.
  let sum = (BigInt(units) << 2097n) + ticks(total);
  if (parts) for (const part of parts) sum += ticks(part);
  const absolute = sum < 0n ? -sum : sum;
  const count = BigInt(divisor);
  const shift = Math.max(0, (absolute / count).toString(2).length - 53);
  const step = count << BigInt(shift);
  let mantissa = absolute / step;
  const twice = (absolute % step) * 2n;
  if (twice > step || (twice === step && mantissa % 2n)) mantissa++;
  const value = Number(mantissa) * 2 ** (shift - 1074);
  return sum < 0n ? -value : value;
}
