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
