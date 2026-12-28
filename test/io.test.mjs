import test from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  readCSV,
  read_csv,
  readJSON,
  writeCSV,
  writeJSON,
} from "pandas-typescript";
test("parse BOM, quoted newlines, escaped quotes, CRLF and missing fields", () => {
  const text =
    '\ufeffid,note,b\r\n1,"a,b",true\r\n2,"line\r\n""two""",False\r\n3,\r\n';
  const d = read_csv(text);
  assert.deepEqual(d.values, [
    [1, "a,b", true],
    [2, 'line\r\n"two"', false],
    [3, null, null],
  ]);
  assert.ok(readCSV(writeCSV(d)).equals(d));
  assert.deepEqual(readCSV("a\n\n1\n\n2").values, [[1], [2]]);
  assert.deepEqual(readCSV('a\n""\n1').values, [[null], [1]]);
});
test("custom CSV dialect and typed projections", () => {
  const input = "ignored\nid|name|qty\n001|'a|b'|3\n002|'d''e'|4\n003|NA|NA";
  const d = readCSV(input, {
    skiprows: 1,
    quote: "'",
    sep: "|",
    dtype: { id: "string" },
    indexCol: "id",
    usecols: ["id", "name", "qty"],
    nrows: 2,
  });
  assert.deepEqual(d.index, ["001", "002"]);
  assert.deepEqual(d.values, [
    ["a|b", 3],
    ["d'e", 4],
  ]);
  assert.equal(
    d.to_csv({ index: true, quote: "'", sep: "|" }),
    "id|name|qty\n001|'a|b'|3\n002|'d''e'|4\n",
  );
  assert.deepEqual(
    readCSV("a;b\nX;2", { names: ["x", "y"], sep: ";", naValues: ["X"] })
      .values,
    [
      ["a", "b"],
      [null, "2"],
    ],
  );
  assert.deepEqual(
    readCSV("a\nNA\nNone\nnull", { keepDefaultNA: false }).values,
    [["NA"], ["None"], ["null"]],
  );
  assert.deepEqual(readCSV("1,2\n3,4", { header: false }).columns, ["0", "1"]);
  assert.deepEqual(readCSV("a\n9223372036854775807").values, [
    ["9223372036854775807"],
  ]);
  assert.deepEqual(
    readCSV("a\n9223372036854775807", { dtype: { a: "bigint" } }).values,
    [[9223372036854775807n]],
  );
  assert.deepEqual(readCSV("a,b\n1,2", { nrows: 0 }).shape, [0, 2]);
});
test("reject malformed CSV records, conflicting delimiters and absent columns", () => {
  for (const text of ['a\n"unfinished', 'a\n"x"bad', "x,x\n1,2", "x\n1,2"])
    assert.throws(() => readCSV(text));
  assert.throws(() => readCSV("a", { sep: '"' }));
  assert.throws(() => readCSV("a", { usecols: ["x"] }));
  assert.throws(() => readCSV("a\nx", { dtype: { a: "number" } }));
});
test("random strings round trip through CSV across dialects", () => {
  let seed = 123;
  function pick(a) {
    seed = Math.imul(48271, seed) >>> 0;
    return a[seed % a.length];
  }
  const alphabet = [
    "a",
    "'",
    "|",
    '"',
    ",",
    "\r",
    "\n",
    " ",
    "0",
    "💡",
    "Ж",
    "ß",
    "漢",
  ];
  const text = () =>
    Array.from({ length: pick([0, 1, 2, 3, 9, 32]) }, () =>
      pick(alphabet),
    ).join("");
  const df = new DataFrame(
    Array.from({ length: 500 }, () => ({ a: text(), b: text(), c: text() })),
  );
  for (const opts of [
    {},
    { sep: "|", quote: "'" },
    { sep: "\t", lineTerminator: "\r\n" },
  ]) {
    const restored = readCSV(df.toCSV(opts), {
      ...opts,
      keepDefaultNA: false,
      inferTypes: false,
    });
    assert.deepEqual(restored.values, df.values);
  }
});
test("special column names stay ordinary data", () => {
  const d = readCSV("__proto__,constructor,toString,0\n1,2,3,4");
  const projected = readCSV(d.toCSV(), {
    usecols: ["0", "__proto__", "toString"],
  });
  assert.deepEqual(projected.columns, ["0", "__proto__", "toString"]);
  assert.deepEqual(projected.values, [[4, 1, 3]]);
  assert.equal(d.row(0).__proto__, 1);
  assert.equal(d.row(0).constructor, 2);
  assert.equal(d.get("toString").iat(0), 3);
  assert.equal(d.toCSV(), "__proto__,constructor,toString,0\n1,2,3,4\n");
  assert.ok(d.equals(d.rename({})));
});
test("CSV projection preserves record counts, trailing fields and lazy limits", () => {
  const input = 'x,y,z\r1,"two\nlines",\r\n\r3\n4,"bad';
  const options = { nrows: 3, skipBlankLines: false, keepDefaultNA: false };
  const data = readCSV(input, { ...options, usecols: ["z", "x"] });
  assert.deepEqual(data.values, [
    ["", "1"],
    [null, ""],
    [null, "3"],
  ]);
  assert.deepEqual(readCSV(input, { ...options, usecols: [] }).shape, [3, 0]);
  assert.throws(() => readCSV(input, { usecols: ["x"] }), /Unterminated/);
  assert.deepEqual(readCSV("x,y\n1,", { keepDefaultNA: false }).values, [
    [1, ""],
  ]);
  assert.deepEqual(readCSV('x\nabc"def\n"a""b""c"').values, [
    ['abc"def'],
    ['a"b"c'],
  ]);
});
test("numeric CSV inference keeps original spellings when a later field changes the type", () => {
  const frame = readCSV(
    "a,b,c,d\n001,-0,TRUE,.25\n+2, 2.5 ,NA,2e-3\n9007199254740993,4e1,1,0x10",
  );
  assert.deepEqual(frame.values, [
    ["001", -0, "TRUE", ".25"],
    ["+2", 2.5, null, "2e-3"],
    ["9007199254740993", 40, "1", "0x10"],
  ]);
});
test("round-trip records, split, columns and newline JSON", () => {
  const d = new DataFrame([
    { x: 1, y: "line\n1" },
    { x: null, y: "東京" },
  ]);
  for (const options of [
    {},
    { lines: true },
    { orient: "columns" },
    { orient: "split" },
  ])
    assert.ok(readJSON(writeJSON(d, options), options).equals(d));
  assert.deepEqual(JSON.parse(JSON.stringify(d)), d.toRecords());
  const labeled = d.setIndex("y");
  assert.ok(
    readJSON(writeJSON(labeled, { orient: "split" }), {
      orient: "split",
    }).equals(labeled),
  );
  assert.throws(() => readJSON("null"));
  assert.throws(() => readJSON("[2]"));
  assert.throws(() => readJSON('{"a":1}', { orient: "columns" }));
});
test("typed CSV preserves false values and validates impossible dates", () => {
  const d = readCSV("ok,time\nFalse,2024-02-29 12:15\n1,2024-03-01", {
    dtype: { ok: "boolean", time: "datetime" },
  });
  assert.deepEqual(d.get("ok").values, [false, true]);
  assert.equal(d.get("time").iat(0).toISOString(), "2024-02-29T12:15:00.000Z");
  assert.throws(() => readCSV("flag\nunknown", { dtype: { flag: "boolean" } }));
  assert.throws(() => readCSV("d\n2023-02-29", { dtype: { d: "datetime" } }));
  assert.throws(() => new DataFrame({ x: 42 }), /array or Series/);
  assert.throws(() => new DataFrame([42]), /row records/);
});
