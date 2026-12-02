const has = (entries, { value }) => entries.some((entry) => entry.value === value);

/** Keywords, each finding the failing entries among those of its two operands. */
const keywords = {
  inValues: {
    failing: (subject, values) => subject.filter((entry) => !has(values, entry)),
    message: "must be equal to one of the referenced values",
  },
  disjointValues: {
    failing: (left, right) => [
      ...left.filter((entry) => has(right, entry)),
      ...right.filter((entry) => has(left, entry)),
    ],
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

/** The location a number of keys above another, such as the root of an outer rule. */
const ancestor = ({ root, keys }, up) => {
  const above = keys.slice(0, -up);
  return { root, keys: above, value: read(root, above) };
};

/** The entries of a value, which are its items if it is an array. */
const entriesOf = ({ value, keys }) =>
  Array.isArray(value)
    ? value.map((item, index) => ({ value: item, keys: keys && [...keys, index] }))
    : [{ value, keys }];

/**
 * A function reading the entries of the first case of a source that holds at a
 * location, if any does. Those below the location have their own.
 */
function compileSource(ajv, cases) {
  const readers = cases.map(({ if: condition = true, up, path, const: constant, each }) => {
    const holds = ajv.compile(condition);
    const items = each && compileEach(ajv, each);
    return (item) => {
      const at = up ? ancestor(item, up) : item;
      if (!holds(at.value)) return undefined;
      if (!path) return entriesOf({ value: constant });
      const found = { ...at, value: read(at.value, path), keys: [...at.keys, ...path] };
      const entries = items ? items(found) : entriesOf(found);
      return up ? entries.map(({ value }) => ({ value })) : entries;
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
  return ({ root, keys, value: items }) =>
    // A dictionary's items are its keys.
    (Array.isArray(items) ? items : Object.keys(items)).flatMap((item, index) => {
      const at = { root, keys: [...keys, Array.isArray(items) ? index : item], value: item };
      const context = {
        instancePath: pointer(at.keys),
        parentData: items,
        parentDataProperty: index,
        rootData: root,
      };
      return (included(item, context) && source(at)) || [];
    });
}

/** Adds the keywords pydantic-ajv exports to an Ajv instance, and returns it. */
export function addKeywords(ajv) {
  for (const [keyword, { failing, message }] of Object.entries(keywords)) {
    ajv.addKeyword({
      keyword,
      schemaType: "array",
      compile(operands) {
        const [left, right] = operands.map((cases) => compileSource(ajv, cases));
        return function validate(value, { instancePath, rootData }) {
          const at = { value, keys: segments(instancePath), root: rootData };
          const operandEntries = [left(at), right(at)];
          if (operandEntries.includes(undefined)) return true;
          // As with Ajv's own keywords, each error is at the value that failed.
          validate.errors = failing(...operandEntries).map(({ value: failed, keys }) => ({
            keyword,
            instancePath: pointer(keys ?? at.keys),
            message,
            params: { value: failed },
          }));
          return validate.errors.length === 0;
        };
      },
    });
  }
  return ajv;
}
