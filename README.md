# pydantic-ajv

![PyPI Downloads](https://img.shields.io/pypi/dm/pydantic-ajv?style=flat)
![Made with AI](https://img.shields.io/badge/%E2%9C%A8-Made_with_AI-8A2BE2?style=flat)
![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/thearchitector/pydantic-ajv/ci.yaml?style=flat)

Add composable validation rules to Pydantic models and export them as Ajv-compatible JSON Schema.

It supports:

- comparing fields with other fields or literal values
- checking membership in a fixed set or another field's values
- combining rules with AND and OR at any depth
- accessing nested models, dictionary keys, and array items
- checking every item of an array
- checking membership in a property of an array of objects
- applying rules to selected types and discriminated union variants
- requiring unique properties across a collection of objects
- custom validation messages, rule IDs, and descriptions
- Pydantic aliases, defaults, inherited rules, and `RootModel`

Requires Python 3.13+ and Pydantic `>=2.12,<3`.

## Quick start

Place `@rule` above `@classmethod`, return a rule expression, and validate with
Pydantic as usual:

```python
from pydantic import BaseModel, ValidationError
from pydantic_ajv import Rule, RuleModel, rule


class Article(BaseModel):
    tags: list[str]
    primary_tag: str

    @rule(error="primary_tag must occur in tags")
    @classmethod
    def primary_tag_exists(cls, x: RuleModel) -> Rule:
        return x.primary_tag.in_(x.tags)


article = Article(tags=["python", "validation"], primary_tag="python")
schema = Article.model_json_schema()

try:
    Article(tags=["python"], primary_tag="rust")
except ValidationError as exc:
    error = exc.errors()[0]
    assert error["msg"] == "primary_tag must occur in tags"
    assert error["ctx"]["rule_id"] == "primary_tag_exists"
```

### Available operations

In a rule method, `x` refers to the model's fields:

| Operation        | Syntax                 | Example                                   |
| ---------------- | ---------------------- | ----------------------------------------- |
| Equality         | `==`, `!=`             | `x.password == x.confirmation`            |
| Numeric ordering | `<`, `<=`, `>`, `>=`   | `x.low <= x.high`                         |
| Fixed membership | `.in_(list_or_tuple)`  | `x.status.in_(["draft", "published"])`    |
| Field membership | `.in_(field)`          | `x.primary_tag.in_(x.tags)`               |
| Object property  | `.in_(array.field)`    | `x.owner_id.in_(x.users.id)`              |
| Filtered items   | `.where(function)`     | `x.users.where(lambda u: u.age > 17).id`  |
| Dictionary keys  | `.keys()`              | `x.locale.in_(x.titles.keys())`           |
| No shared values | `.disjoint(array)`     | `x.key_ids.disjoint(x.tables.column_ids)` |
| Array contains   | `.contains(value)`     | `x.tags.contains("python")`               |
| AND              | `&`                    | `(x.low >= 0) & (x.low <= x.high)`        |
| OR               | `\|`                   | `(x.status == "draft") \| (x.score > 0)`  |
| Nested field     | `.field`               | `x.address.country == "US"`               |
| Dictionary key   | `["key"]`              | `x.prices["sale"] <= x.prices["regular"]` |
| Array item       | `[index]`              | `x.values[0] < x.values[1]`               |
| Type condition   | `.when(type_or_union)` | `x.value.when(int \| float) > 0`          |
| Every item       | `.every(function)`     | `x.items.every(lambda i: i.quantity > 0)` |
| Unique property  | `.unique_by("field")`  | `x.items.unique_by("sku")`                |

Equality and membership accept JSON primitives: strings, numbers, booleans, and
`None`. Models, dictionaries, and arrays compare only with `None`, as in
`x.address != None`. Ordering accepts numbers. Parenthesize comparisons when combining rules;
use `&` and `|`, not Python `and`, `or`, or chained comparisons.

## Compare fields and compose rules

Combine field comparisons, literal comparisons, and membership checks:

```python
from pydantic import BaseModel
from pydantic_ajv import Rule, RuleModel, rule


class Publication(BaseModel):
    status: str
    score: int
    minimum_score: int = 10

    @rule(error="Use a valid status and meet the publishing score")
    @classmethod
    def publishable(cls, x: RuleModel) -> Rule:
        return x.status.in_(["draft", "published"]) & (
            (x.status == "draft") | (x.score >= x.minimum_score)
        )


Publication(status="draft", score=0)
Publication(status="published", score=12)
```

Add multiple decorated methods to require multiple rules. Subclasses inherit
rules; a method with the same name replaces the inherited rule.

## Validate nested values

Access model fields, literal dictionary keys, and fixed nonnegative array indexes
in the same expression:

```python
from pydantic import BaseModel, Field
from pydantic_ajv import Rule, RuleModel, rule


class Budget(BaseModel):
    limit: int


class Project(BaseModel):
    budget: Budget
    costs: dict[str, int]
    milestones: list[int] = Field(min_length=2)

    @rule(error="Costs and milestones must fit the project limits")
    @classmethod
    def within_limits(cls, x: RuleModel) -> Rule:
        return (x.costs["total"] <= x.budget.limit) & (
            x.milestones[0] < x.milestones[1]
        )


Project(budget=Budget(limit=100), costs={"total": 80}, milestones=[1, 3])
```

A missing dictionary key or array index skips that individual check. Use
Pydantic fields and collection constraints to require values.

An omitted model field with a default is not missing: Pydantic checks the
default, and the exported schema does too, so `{}` fails both for a model with
`low: int = 9`, `high: int = 0` and the rule `x.low < x.high`. Exporting
calls a `default_factory` once and runs a validated default
(`validate_default=True`) through its field's validators, so both should be
deterministic. Defaults the schema can't know at export time still skip the
check when omitted: a factory that takes validated data, a validated default
whose validators take `ValidationInfo` or that fails validation, a default
that isn't JSON serializable (such as a sentinel `object()`), and a field read
through an `AliasPath` with a negative index.

For model fields whose names collide with helpers, use brackets, such as
`x["when"]`.

## Apply rules conditionally

Use `.when()` to check only matching types. Values of other types pass that
individual check:

```python
from pydantic import BaseModel
from pydantic_ajv import Rule, RuleModel, rule


class Measurement(BaseModel):
    value: int | float | str

    @rule(error="Numeric measurements must be positive")
    @classmethod
    def positive_number(cls, x: RuleModel) -> Rule:
        return x.value.when(int | float) > 0


Measurement(value=2.5)
Measurement(value="pending")
```

### Discriminated unions

Select a model variant before accessing its fields. Declare a discriminator for
unions containing multiple model types:

```python
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ajv import Rule, RuleModel, rule


class Delivery(BaseModel):
    kind: Literal["delivery"]
    distance: int


class Pickup(BaseModel):
    kind: Literal["pickup"]
    store: str


class Order(BaseModel):
    fulfillment: Delivery | Pickup = Field(discriminator="kind")
    delivery_radius: int = 20

    @rule(error="Delivery must be within the service area")
    @classmethod
    def in_service_area(cls, x: RuleModel) -> Rule:
        return x.fulfillment.when(Delivery).distance <= x.delivery_radius


Order(fulfillment=Delivery(kind="delivery", distance=12))
Order(fulfillment=Pickup(kind="pickup", store="downtown"))
```

The tag itself needs no narrowing: `x.fulfillment.kind == "delivery"` reads it from
every variant.

For nullable models or containers, select the non-null type before traversing:
`x.budget.when(Budget).limit > 0` or `x.costs.when(dict)["total"] > 0`.
Use runtime types such as `dict` as targets.

## Check every item

Use `.every()` with a function that receives one item and returns a rule for
it. The rule holds when it holds for every item:

```python
from pydantic import BaseModel
from pydantic_ajv import Rule, RuleModel, rule


class Range(BaseModel):
    low: int
    high: int = 10


class Schedule(BaseModel):
    ranges: list[Range]
    labels: list[str] | None = None

    @rule(error="Each range must be ordered")
    @classmethod
    def ordered(cls, x: RuleModel) -> Rule:
        return x.ranges.every(lambda r: r.low < r.high)

    @rule(error="Labels must not be empty")
    @classmethod
    def labelled(cls, x: RuleModel) -> Rule:
        return x.labels.when(list).every(lambda label: label != "")


Schedule(ranges=[Range(low=1, high=2), Range(low=3)], labels=["morning"])
```

The item is the root of the rule the function returns, so its own defaults apply
and its fields compare with each other. Narrow nullable arrays with `.when(list)`.
Fixed-length tuples aren't supported.

The function can also compare the item with values outside it:

```python
class Limits(BaseModel):
    maximum: int = 10
    ranges: list[Range]

    @rule(error="Each range must end by the maximum")
    @classmethod
    def bounded(cls, x: RuleModel) -> Rule:
        return x.ranges.every(lambda r: r.high <= x.maximum)
```

A value from outside is only compared: `x.ranges.every()` can't be called inside
the function.

## Check against values in an array of objects

An array of models gathers a field of its items as one list, for `.in_()` and
`.contains()`. Nested arrays flatten, items without a value are left out, and
`.when()` narrows the value of each item:

```python
from pydantic import BaseModel
from pydantic_ajv import Rule, RuleModel, rule


class Column(BaseModel):
    id: str


class Table(BaseModel):
    columns: list[Column]


class Report(BaseModel):
    tables: list[Table]
    sort_by: str

    @rule(error="sort_by must name a column")
    @classmethod
    def sort_column_exists(cls, x: RuleModel) -> Rule:
        return x.sort_by.in_(x.tables.columns.id)


Report(tables=[Table(columns=[Column(id="name")])], sort_by="name")
```

Filter the items first with `.where()` and a function like `.every()`'s, such as
`x.owner.in_(x.fields.where(lambda f: f.type == "user").id)`. As in any rule, a check
on a missing or unselected value passes, so it keeps the item.

`.keys()` gathers a dictionary's keys, such as
`x.default_locale.in_(x.title.when(dict).keys())`. The keys must be strings, as JSON
property names are.

`.disjoint()` requires that two arrays share no value, such as
`x.key_ids.disjoint(x.tables.column_ids)`. One of the two can be gathered: the schema
checks each of its values against the other array, which it has to read whole. Two
gathered arrays, such as `x.admins.id.disjoint(x.guests.id)`, fail at export.

Use brackets for fields whose names collide with helpers, such as
`x.tables["contains"]`.

The schema searches the array for the one value: here, `tables` must contain a
table whose `columns` contain a column whose `id` is `sort_by`. It can't do the
reverse, so the value can't be an item of another array. Inside `.every()`,
`item.in_(x.tables.columns.id)` fails at export, while values gathered from the item
itself work.

When the array is omitted, its default is checked instead. A default that `.where()`
filters by a value outside the items isn't known at export, so the schema leaves
that case unchecked, and only Pydantic checks it.

## Require unique object properties

Use `.unique_by()` with a direct primitive property of each model or dictionary
in a collection:

```python
from pydantic import BaseModel
from pydantic_ajv import Rule, RuleModel, rule


class Item(BaseModel):
    sku: str
    quantity: int


class Cart(BaseModel):
    items: list[Item]

    @rule(error="Each SKU must appear only once")
    @classmethod
    def unique_skus(cls, x: RuleModel) -> Rule:
        return x.items.unique_by("sku")


Cart(items=[Item(sku="book", quantity=2), Item(sku="pen", quantity=5)])
```

Ajv consumers must enable
[`uniqueItemProperties`](https://ajv.js.org/packages/ajv-keywords.html#uniqueitemproperties)
from `ajv-keywords`; see [Validate with Ajv](#validate-with-ajv).

## Customize errors and descriptions

Set an explicit rule ID, description, and validation message:

```python
from pydantic import BaseModel, ValidationError
from pydantic_ajv import Rule, RuleModel, rule


class Bounds(BaseModel):
    low: int
    high: int

    @rule(
        id="ordered_bounds",
        description="The lower bound must not exceed the upper bound.",
        error="low must be less than or equal to high",
    )
    @classmethod
    def ordered(cls, x: RuleModel) -> Rule:
        return x.low <= x.high


try:
    Bounds(low=10, high=5)
except ValidationError as exc:
    error = exc.errors()[0]
    assert error["loc"] == ()
    assert error["ctx"]["rule_id"] == "ordered_bounds"
    assert error["msg"] == "low must be less than or equal to high"
```

All three options are optional. The ID defaults to the method name, the
description to its docstring, and the error to `Rule '<id>' failed`. IDs must be
unique within a model. Custom messages are also available in Ajv with
[`ajv-errors`](https://ajv.js.org/packages/ajv-errors.html).

## Use field aliases

Write rules with Python field names. Export with aliases or Python names using
`model_json_schema(by_alias=...)`:

```python
from pydantic import BaseModel, Field
from pydantic_ajv import Rule, RuleModel, rule


class Window(BaseModel):
    start: int = Field(alias="startTime")
    end: int = Field(alias="endTime")

    @rule
    @classmethod
    def ordered(cls, x: RuleModel) -> Rule:
        return x.start <= x.end


Window(startTime=1, endTime=3)
schema = Window.model_json_schema(by_alias=True)
assert "startTime" in schema["properties"]
```

## Validate root models

Use `x.root` for `RootModel` values:

```python
from pydantic import RootModel
from pydantic_ajv import Rule, RuleModel, rule


class Interval(RootModel[tuple[int, int]]):
    @rule(error="The start must precede the end")
    @classmethod
    def ordered(cls, x: RuleModel) -> Rule:
        return x.root[0] < x.root[1]


Interval.model_validate([1, 5])
schema = Interval.model_json_schema()
```

## Evaluate a rule directly

Create a rule for an existing model and check instances with `.resolve()`:

```python
from pydantic import BaseModel
from pydantic_ajv import RuleModel


class Range(BaseModel):
    low: int
    high: int


x = RuleModel.for_model(Range)
ordered = x.low <= x.high

assert ordered.resolve(Range(low=1, high=3))
assert not ordered.resolve(Range(low=3, high=1))
```

## Validate with Ajv

Use Ajv, with support for custom errors and unique object properties:

```bash
pnpm add ajv@8 ajv-errors ajv-keywords
```

Validate the `Article` schema exported by `Article.model_json_schema()` in the
[quick start](#quick-start):

```js
const Ajv2020 = require("ajv/dist/2020");
const addErrors = require("ajv-errors");
const addKeywords = require("ajv-keywords");

const schema = {
    allOf: [
        {
            errorMessage: "primary_tag must occur in tags",
            if: {
                allOf: [
                    {
                        properties: { primary_tag: true },
                        required: ["primary_tag"],
                        type: "object",
                    },
                    {
                        properties: { tags: true },
                        required: ["tags"],
                        type: "object",
                    },
                ],
            },
            then: {
                properties: { primary_tag: { enum: { $data: "1/tags" } } },
                type: "object",
            },
            title: "primary_tag_exists",
        },
    ],
    properties: {
        tags: { items: { type: "string" }, title: "Tags", type: "array" },
        primary_tag: { title: "Primary Tag", type: "string" },
    },
    required: ["tags", "primary_tag"],
    title: "Article",
    type: "object",
};

const ajv = new Ajv2020({
    $data: true,
    allErrors: true,
    strict: false,
});
addErrors(ajv);
addKeywords(ajv, ["uniqueItemProperties"]);

const validate = ajv.compile(schema);

console.log(validate({ tags: ["python"], primary_tag: "python" })); // true
console.log(validate({ tags: ["python"], primary_tag: "rust" })); // false
console.log(validate.errors);
```

Use the 2020-12 entry point with
[`$data: true`](https://ajv.js.org/guide/combining-schemas.html#data-reference)
and [`strict: false`](https://ajv.js.org/strict-mode.html).

Rules that compare two fields use `$data`. For an Ajv without `$data`, export with
`NoDataJsonSchema`, which fails for any rule that would need it:

```python
from pydantic import BaseModel
from pydantic_ajv import NoDataJsonSchema, Rule, RuleModel, rule


class Limit(BaseModel):
    value: int

    @rule
    @classmethod
    def positive(cls, x: RuleModel) -> Rule:
        return x.value > 0


schema = Limit.model_json_schema(schema_generator=NoDataJsonSchema)
```

## License

[BSD 3-Clause Clear](LICENSE).
