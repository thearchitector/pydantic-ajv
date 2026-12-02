// Checks that Ajv judges the payloads in tests/keyword_cases.py as Pydantic does.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { test } from "node:test";
import Ajv2020 from "ajv/dist/2020.js";
import addErrors from "ajv-errors";
import addAjvKeywords from "ajv-keywords";
import { addKeywords } from "./index.js";

const python = ["run", "python", "-m", "tests.keyword_cases"];
const cwd = new URL("..", import.meta.url);
const cases = JSON.parse(execFileSync("uv", python, { cwd }));

function errors(name, keyword, payload) {
  const validate = compile(cases.find((each) => each.name === name).schema);
  validate(payload);
  return validate.errors
    .filter((error) => error.keyword === keyword)
    .map(({ instancePath, params }) => [instancePath, params.value]);
}

function compile(schema) {
  const ajv = new Ajv2020({ allErrors: true, strict: false });
  addErrors(ajv);
  addAjvKeywords(ajv, ["uniqueItemProperties"]);
  return addKeywords(ajv).compile(schema);
}

for (const { name, schema, valid, invalid } of cases) {
  test(name, () => {
    const validate = compile(schema);
    for (const payload of valid) {
      assert.ok(validate(payload), JSON.stringify([payload, validate.errors]));
    }
    for (const payload of invalid) {
      assert.ok(!validate(payload), JSON.stringify(payload));
    }
  });
}

test("errors are at the subject and carry the rule's message", () => {
  const validate = compile(cases.find(({ name }) => name === "Gathered").schema);
  validate({ overview: "a", fields: [], column: "a" });
  const [column, overview] = validate.errors.toSorted((a, b) => a.keyword < b.keyword ? 1 : -1);
  assert.deepEqual([column.keyword, column.instancePath], ["inValues", "/column"]);
  assert.equal(overview.message, "overview must name a field");
  const originals = overview.params.errors.map((e) => [e.keyword, e.instancePath]);
  assert.deepEqual(originals[0], ["inValues", "/overview"]);
});

test("each error is at a failing value and carries it", () => {
  assert.deepEqual(errors("Filtered", "inValues", { owner: "a", single: "b", fields: [] }), [
    ["/owner", "a"],
    ["/single", "b"],
  ]);
  const payload = {
    pages: [{}, { contents: [{ type: "table", id: "b" }, { type: "field", id: "a" }] }],
    tables: [{ column_ids: ["b"] }, { column_ids: ["c", "a"] }],
    key_ids: ["d", "c"],
  };
  assert.deepEqual(errors("NoOverlap", "disjointValues", payload), [
    ["/pages/1/contents/1/id", "a"],
    ["/tables/1/column_ids/1", "a"],
    ["/key_ids/1", "c"],
    ["/tables/1/column_ids/0", "c"],
  ]);
});

test("an error for a default or an outer value is at the rule's root", () => {
  assert.deepEqual(errors("NoOverlap", "disjointValues", { key_ids: ["name"], tables: [{}] }), [
    ["/key_ids/0", "name"],
    ["", "name"],
  ]);
  const payload = { groups: [], limited: ["t"], nested: [{ named: [{ tags: ["t"] }] }] };
  assert.deepEqual(errors("Outer", "disjointValues", payload), [
    ["/nested/0/named/0/tags/0", "t"],
    ["/nested/0/named/0", "t"],
  ]);
});
