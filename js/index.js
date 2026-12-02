/** Keyword tests, each given the values of its two operands. */
const keywords = {
  inValues: {
    test: (subject, values) => values.includes(subject),
    message: "must be equal to one of the referenced values",
  },
  disjointValues: {
    test: (left, right) => !left.some((value) => right.includes(value)),
    message: "must NOT share values with the referenced values",
  },
};

const segments = (pointer) =>
  pointer
    .split("/")
    .slice(1)
    .map((key) => key.replaceAll("~1", "/").replaceAll("~0", "~"));

const pointer = (keys) =>
  keys.map((key) => "/" + String(key).replaceAll("~", "~0").replaceAll("/", "~1")).join("");

const read = (value, keys) => keys.reduce((parent, key) => parent?.[key], value);

/** A function reading the first case of a source that holds at a location, if any does. */
function compileSource(ajv, cases) {
  const readers = cases.map(({ if: condition = true, path, const: constant, each }) => {
    const holds = ajv.compile(condition);
    const items = each && compileEach(ajv, each);
    return (at) => {
      if (!holds(at.value)) return undefined;
      if (!path) return { value: constant };
      const found = { ...at, value: read(at.value, path), keys: [...at.keys, ...path] };
      return items ? { value: items(found) } : found;
    };
  });
  return (at) => {
    for (const reader of readers) {
      const found = reader(at);
      if (found) return found;
    }
  };
}

function compileEach(ajv, { value, where = true }) {
  const source = compileSource(ajv, value);
  const included = ajv.compile(where);
  return (at) =>
    at.value.flatMap((item, index) => {
      const found = included(item) && source({ ...at, value: item, keys: [...at.keys, index] });
      return found ? found.value : [];
    });
}

/** Adds the keywords pydantic-ajv exports to an Ajv instance, and returns it. */
export function addKeywords(ajv) {
  for (const [keyword, { test, message }] of Object.entries(keywords)) {
    ajv.addKeyword({
      keyword,
      schemaType: "array",
      compile(operands) {
        const [left, right] = operands.map((cases) => compileSource(ajv, cases));
        return function validate(value, { instancePath, rootData }) {
          const at = { value, keys: segments(instancePath), root: rootData };
          const subject = left(at);
          const values = right(at);
          if (!subject || !values || test(subject.value, values.value)) return true;
          // As with Ajv's own keywords, the error is at the value that failed.
          const path = pointer(subject.keys ?? at.keys);
          validate.errors = [{ keyword, instancePath: path, message, params: {} }];
          return false;
        };
      },
    });
  }
  return ajv;
}
