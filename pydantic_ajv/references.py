"""Typed model references, structural traversal, and local narrowing guards."""

import json
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from functools import reduce
from operator import or_
from types import MappingProxyType, UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    Protocol,
    TypeGuard,
    Union,
    cast,
    get_args,
    get_origin,
    runtime_checkable,
)

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    Field,
    GetJsonSchemaHandler,
    InstanceOf,
    ValidateAs,
)
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import (
    CoreSchema,
    PydanticSerializationError,
    PydanticUndefined,
    PydanticUndefinedType,
    SchemaValidator,
    ValidationError,
    core_schema,
    to_jsonable_python,
)

from .validation import (
    JsonLiteral,
    Number,
    PathKey,
    Primitive,
    PropertyName,
    RuleDefinitionError,
    definition,
)

__all__ = [
    "MISSING",
    "NUMERIC",
    "OUTSIDE",
    "SCALARS",
    "ArrayOperand",
    "ContainerStep",
    "Data",
    "Default",
    "Each",
    "JsonKind",
    "LiteralCollection",
    "LiteralValue",
    "ModelStep",
    "Narrowing",
    "Number",
    "NumericOperand",
    "ObjectCollection",
    "Operand",
    "Path",
    "Primitive",
    "PrimitiveArray",
    "PrimitiveCollection",
    "Projection",
    "Reference",
    "RuleDefinitionError",
    "ScalarOperand",
    "Schema",
    "SchemaScope",
    "Scope",
    "Step",
    "Test",
    "TypeShape",
    "UnboundReference",
    "absent",
    "at",
    "bound",
    "conjunction",
    "containing",
    "deciding",
    "enclosing",
    "entered",
    "holds",
    "is_model",
    "lookup",
    "require_shape",
    "scalar_operand",
    "uniqueness_inputs",
]

type Path = tuple[str | int, ...]
type PrimitiveCollection = tuple[Primitive, ...]
type LiteralCollection = list[Primitive] | PrimitiveCollection
type ObjectCollection = Collection[BaseModel | Mapping[str, Primitive]]
type PrimitiveArray = Collection[Primitive]
type Schema = JsonSchemaValue | bool

MISSING = PydanticUndefined


class JsonKind(StrEnum):
    INTEGER = "integer"
    NUMBER = "number"
    STRING = "string"
    BOOLEAN = "boolean"
    NULL = "null"
    ARRAY = "array"
    OBJECT = "object"


SCALARS = frozenset({
    JsonKind.INTEGER,
    JsonKind.NUMBER,
    JsonKind.STRING,
    JsonKind.BOOLEAN,
    JsonKind.NULL,
})
NUMERIC = frozenset({JsonKind.INTEGER, JsonKind.NUMBER})


def is_model(annotation: object) -> TypeGuard[type[BaseModel]]:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


@dataclass(frozen=True, slots=True)
class TypeShape:
    """The declared alternatives of one reference, known before operators run."""

    annotation: object
    discriminator: str | None = None

    def __post_init__(self) -> None:
        annotation = self.annotation
        while get_origin(annotation) is Annotated:
            annotation, *metadata = get_args(annotation)
            for item in metadata:
                if isinstance(item, FieldInfo) and isinstance(item.discriminator, str):
                    object.__setattr__(self, "discriminator", item.discriminator)
        object.__setattr__(self, "annotation", annotation)

    @property
    def alternatives(self) -> tuple[object, ...]:
        if get_origin(self.annotation) in (Union, UnionType):
            return get_args(self.annotation)
        return (self.annotation,)

    @property
    def kinds(self) -> frozenset[JsonKind]:
        kinds: set[JsonKind] = set()
        for alternative in self.alternatives:
            if get_origin(alternative) is Annotated:
                kinds.update(TypeShape(alternative).kinds)
            elif get_origin(alternative) is Literal:
                for value in get_args(alternative):
                    kinds.update(TypeShape(type(value)).kinds)
            elif alternative is Any:
                kinds.update(JsonKind)
            else:
                typ = get_origin(alternative) or alternative
                if typ is type(None):
                    kinds.add(JsonKind.NULL)
                elif typ is bool:
                    kinds.add(JsonKind.BOOLEAN)
                elif isinstance(typ, type) and issubclass(typ, int):
                    kinds.add(JsonKind.INTEGER)
                elif isinstance(typ, type) and issubclass(typ, float):
                    kinds.add(JsonKind.NUMBER)
                elif isinstance(typ, type) and issubclass(typ, str):
                    kinds.add(JsonKind.STRING)
                elif typ in (list, tuple, set, frozenset, Sequence):
                    kinds.add(JsonKind.ARRAY)
                elif is_model(typ) or typ in (dict, Mapping):
                    kinds.add(JsonKind.OBJECT)
                else:
                    raise RuleDefinitionError(
                        f"Unsupported referenced type: {alternative!r}"
                    )
        return frozenset(kinds)

    def declared(self) -> object:
        """The annotation, with the discriminator it was declared with."""
        if self.discriminator is None:
            return self.annotation
        return Annotated[self.annotation, Field(discriminator=self.discriminator)]

    def concrete(self) -> object:
        if len(self.alternatives) != 1:
            raise RuleDefinitionError("Union traversal requires narrowing with .when()")
        return self.annotation

    def select(self, target: object) -> "tuple[TypeShape, tuple[type, ...]]":
        targets = TypeShape(target).alternatives
        if not targets:
            raise RuleDefinitionError(
                ".when() requires runtime types, not parameterized targets"
            )
        selected: list[object] = []
        checked: list[type] = []
        for target_type in targets:
            if not isinstance(target_type, type) or target_type is Any:
                raise RuleDefinitionError(
                    ".when() requires runtime types, not parameterized targets"
                )
            matching: list[object] = []
            for alternative in self.alternatives:
                alternative = TypeShape(alternative).annotation
                if alternative is Any:
                    matching.append(target_type)
                elif get_origin(alternative) is Literal:
                    values = tuple(
                        v for v in get_args(alternative) if type(v) is target_type
                    )
                    if values:
                        matching.append(Literal[values])
                elif (get_origin(alternative) or alternative) is target_type:
                    matching.append(alternative)
            if not matching:
                raise RuleDefinitionError(
                    f"Narrowing target {target_type!r} cannot match {self.annotation!r}"
                )
            selected.extend(t for t in matching if t not in selected)
            checked.append(target_type)
        annotation = reduce(or_, selected)
        return TypeShape(annotation, self.discriminator), tuple(checked)

    def array_items(self) -> "tuple[TypeShape, ...]":
        require_shape(
            self, frozenset({JsonKind.ARRAY}), "Membership requires an array operand"
        )
        items: list[TypeShape] = []
        for alternative in self.alternatives:
            args = get_args(TypeShape(alternative).annotation)
            if not args:
                raise RuleDefinitionError(
                    "Array operations require a declared item type"
                )
            items.extend(TypeShape(arg) for arg in args if arg is not Ellipsis)
        return tuple(items)

    def keys(self) -> "TypeShape":
        """The key type of a dictionary."""
        annotation = self.concrete()
        if get_origin(annotation) not in (dict, Mapping):
            raise RuleDefinitionError(
                "keys requires a typed dictionary; narrow unions with .when()"
            )
        keys = TypeShape(get_args(annotation)[0])
        # A JSON property name is a string, which never equals the number 1.
        if keys.kinds != {JsonKind.STRING}:
            raise RuleDefinitionError(
                "keys requires string keys, as JSON property names are strings"
            )
        return keys

    def item(self) -> "TypeShape":
        """The one item type of an array whose items all share it."""
        require_shape(
            self,
            frozenset({JsonKind.ARRAY}),
            "Item rules and values require an array; narrow nullable arrays with .when()",
        )
        items = self.array_items()
        fixed = any(
            get_origin(TypeShape(alternative).annotation) is tuple
            and get_args(TypeShape(alternative).annotation)[-1] is not Ellipsis
            for alternative in self.alternatives
        )
        if fixed or len(items) != 1:
            raise RuleDefinitionError(
                "Item rules and values require one item type for every item"
            )
        return items[0]


@dataclass(frozen=True, slots=True)
class ContainerStep:
    key: str | int

    def exported_key(self, handler: GetJsonSchemaHandler) -> str | int:
        return self.key


@dataclass(frozen=True, slots=True)
class ModelStep:
    key: str
    model: type[BaseModel]
    field: FieldInfo

    def exported_key(self, handler: GetJsonSchemaHandler) -> str | None:
        if self.model.__pydantic_root_model__ and self.key == "root":
            return None
        names: dict[str, str] = {}
        for name, info in self.model.model_fields.items():
            alias = info.validation_alias
            validation_alias = (
                alias.convert_to_aliases()
                if alias is not None and not isinstance(alias, str)
                else alias
            )
            one = handler(
                core_schema.typed_dict_schema({
                    name: core_schema.typed_dict_field(
                        core_schema.any_schema(), validation_alias=validation_alias
                    )
                })
            )
            names[name] = next(iter(one["properties"]))
        key = names[self.key]
        if list(names.values()).count(key) != 1:
            raise RuleDefinitionError(
                "Referenced model field has colliding exported aliases"
            )
        return key

    def default(self) -> object:
        """The value an instance holds when the field is omitted, or ``MISSING``.

        As in Pydantic, a factory is called and a validated default is passed
        through the field's own validator. A factory that reads validated data,
        a validated default whose validators take ``ValidationInfo`` (its data
        holds other inputs), or a default that fails validation has no value
        known at export, so an omitted field with any of them still skips the
        check.
        """
        info = self.field
        if info.is_required() or info.default_factory_takes_validated_data:
            return MISSING
        value = info.get_default(call_default_factory=True)
        validated = (
            info.validate_default
            if info.validate_default is not None
            else self.model.model_config.get("validate_default", False)
        )
        if not validated:
            return value
        validator = field_validator(self.model, self.key)
        if validator is None:
            return MISSING
        try:
            return validator.validate_python(value)
        except ValidationError:
            return MISSING

    def input_paths(self) -> tuple[Path, ...] | None:
        """Every location Pydantic may read this field from, or None."""
        # An empty string is a valid alias, so only None means there is none.
        alias = self.field.validation_alias
        if alias is None:
            alias = self.field.alias
        if alias is None:
            return ((self.key,),)
        config = self.model.model_config
        paths: set[Path] = (
            {(self.key,)}
            if config.get("validate_by_name") or config.get("populate_by_name")
            else set()
        )
        if config.get("validate_by_alias", True):
            for choice in alias.choices if isinstance(alias, AliasChoices) else [alias]:
                path = (choice,) if isinstance(choice, str) else tuple(choice.path)
                # A negative index counts from the end, which JSON Schema can't address.
                if any(type(key) is int and key < 0 for key in path):
                    return None
                paths.add(path)
        return tuple(
            sorted(paths, key=lambda path: [(type(k) is int, str(k)) for k in path])
        )


@dataclass(frozen=True, slots=True)
class TagStep(ContainerStep):
    """A tagged union's tag, which every alternative has under one alias."""

    member: ModelStep

    def exported_key(self, handler: GetJsonSchemaHandler) -> str | int:
        key = self.member.exported_key(handler)
        assert key is not None
        return key


def field_validator(model: type[BaseModel], key: str) -> SchemaValidator | None:
    """A validator for one model field alone, without the model's own validators.

    None when the field can't be validated alone, including when one of its
    validators takes ``ValidationInfo``, whose data only a model provides.
    """
    core: Mapping[str, Any] = model.__pydantic_core_schema__
    definitions: list[CoreSchema] = []
    if core["type"] == "definitions":
        definitions = core["definitions"]
        core = core["schema"]
    refs = {definition.get("ref"): definition for definition in definitions}
    while core["type"] != "model":
        if core["type"] == "definition-ref" and core["schema_ref"] in refs:
            core = refs[core["schema_ref"]]
        elif "schema" in core:
            core = core["schema"]
        else:
            return None
    if core["cls"] is not model:
        return None
    fields = core["schema"]
    while fields["type"] != "model-fields" and "schema" in fields:
        fields = fields["schema"]
    if fields["type"] != "model-fields" or key not in fields["fields"]:
        return None
    inner = fields["fields"][key]["schema"]
    if inner["type"] == "default":
        inner = inner["schema"]
    if reads_validation_info(inner, refs, set()):
        return None
    if definitions:
        inner = core_schema.definitions_schema(inner, definitions)
    return SchemaValidator(inner, core.get("config"))


def reads_validation_info(
    schema: object, refs: Mapping[object, CoreSchema], seen: set[str]
) -> bool:
    """Whether a field schema runs a validator that takes ``ValidationInfo``.

    A nested model validates with its own data, so the search stops there.
    """
    if isinstance(schema, list):
        return any(reads_validation_info(item, refs, seen) for item in schema)
    if not isinstance(schema, Mapping):
        return False
    kind = schema.get("type")
    if kind == "model":
        return False
    if kind == "with-info":
        return True
    if kind == "definition-ref":
        ref = schema["schema_ref"]
        if ref in seen or ref not in refs:
            return False
        seen.add(ref)
        return reads_validation_info(refs[ref], refs, seen)
    return any(reads_validation_info(value, refs, seen) for value in schema.values())


type Step = ContainerStep | ModelStep


def lookup(value: object, path: Path) -> object:
    for key in path:
        if isinstance(value, BaseModel) and isinstance(key, str):
            value = getattr(value, key, MISSING)
        elif isinstance(value, Mapping):
            value = value.get(key, MISSING)
        elif (
            isinstance(value, (list, tuple))
            and type(key) is int
            and 0 <= key < len(value)
        ):
            value = value[key]
        else:
            return MISSING
    return value


def absent(paths: tuple[Path, ...]) -> Schema:
    """No path resolves in an object, as when Pydantic finds no input for a field."""
    found: list[Schema] = []
    for first, *rest in paths:
        resolved: JsonSchemaValue = {"required": [first]}
        if rest:
            resolved["properties"] = {first: at(tuple(rest), True, required=True)}
        found.append(resolved)
    return {"type": "object", "not": found[0] if len(found) == 1 else {"anyOf": found}}


def disjunction(parts: list[Schema]) -> Schema:
    filtered = [part for part in parts if part is not False]
    return (
        True
        if True in filtered
        else False
        if not filtered
        else filtered[0]
        if len(filtered) == 1
        else {"anyOf": filtered}
    )


def conjunction(parts: list[Schema]) -> Schema:
    filtered = [part for part in parts if part is not True]
    return (
        True
        if not filtered
        else filtered[0]
        if len(filtered) == 1
        else {"allOf": filtered}
    )


def containing(item: Schema) -> JsonSchemaValue:
    """An array with an item that matches a schema.

    ``contains`` alone isn't enough for Ajv 8.20: where the array is itself an item
    of an array, it accepts an empty one after an earlier one had a match.
    """
    return {"type": "array", "minItems": 1, "contains": item}


def at(path: Path, leaf: Schema, *, required: bool = False) -> Schema:
    for key in reversed(path):
        if isinstance(key, str):
            leaf = {
                "type": "object",
                "properties": {key: leaf},
                **({"required": [key]} if required else {}),
            }
        else:
            leaf = {
                "type": "array",
                "prefixItems": [True] * key + [leaf],
                **({"minItems": key + 1} if required else {}),
            }
    return leaf


@dataclass(frozen=True, slots=True)
class Data:
    """One emitted JSON location, with relative $data addressing.

    A location in an enclosing scope is ``up`` JSON keys above the root of the scope
    being exported. A schema there can't constrain it, only read it with ``$data``.
    """

    path: Path
    up: int = 0

    def constrain(self, leaf: Schema) -> Schema:
        if self.up:
            raise RuleDefinitionError(OUTSIDE)
        return at(self.path, leaf)

    def present(self) -> Schema:
        return at(self.path, True, required=True)

    def relative_to(self, subject: "Data") -> JsonSchemaValue:
        pointer = "/".join(
            str(key).replace("~", "~0").replace("/", "~1") for key in self.path
        )
        levels = len(subject.path) + self.up
        return {"$data": str(levels) + ("/" + pointer if self.path else "")}

    def item(self) -> "Data":
        """An item of the array here."""
        return Data((*self.path, 0), self.up)


OUTSIDE = "A value from outside an item can only be compared with a value of the item"


class Scope:
    """The root of references to one array item, or None for the model itself."""


class UnboundReference(RuleDefinitionError):
    """An outer value that isn't known, such as when checking a default."""


@dataclass(frozen=True, slots=True)
class Frame:
    """A scope being exported, and how many JSON keys its items are below the root."""

    scope: Scope | None
    schema: JsonSchemaValue
    depth: int


class Undecided(Exception):
    """A dump asked about a condition that an enclosing scope's dump hasn't decided."""

    def __init__(self, level: int, condition: Schema) -> None:
        super().__init__(level, condition)
        self.level = level
        self.condition = condition


# Nested scopes, outermost first: their values in resolve, and their schemas in dump.
INSTANCES: ContextVar[Mapping[Scope | None, Any]] = ContextVar(
    "instances", default=MappingProxyType({})
)
FRAMES: ContextVar[tuple[Frame, ...]] = ContextVar("frames", default=())
# Whether each condition asked about holds, by the scope's level and the condition.
DECIDED: ContextVar[Mapping[tuple[int, str], bool]] = ContextVar(
    "decided", default=MappingProxyType({})
)


@contextmanager
def assigned[T](variable: ContextVar[T], value: T) -> Iterator[None]:
    token = variable.set(value)
    try:
        yield
    finally:
        variable.reset(token)


def bound(scope: Scope | None, value: object) -> AbstractContextManager[None]:
    return assigned(INSTANCES, {**INSTANCES.get(), scope: value})


def entered(
    scope: Scope | None,
    item: JsonSchemaValue,
    schema: JsonSchemaValue,
    path: Path,
    below: int = 1,
) -> AbstractContextManager[None]:
    """Export an item found one key below a path in the current scope's schema.

    A value that is its own scope, not an item, is no key below its path.
    """
    frames = FRAMES.get() or (Frame(None, schema, 0),)
    depth = frames[-1].depth + len(path) + below
    return assigned(FRAMES, (*frames, Frame(scope, item, depth)))


@contextmanager
def enclosing(level: int) -> Iterator[JsonSchemaValue]:
    """Export as the enclosing scope at a level, whose schema this yields."""
    frames = FRAMES.get()
    with assigned(FRAMES, frames[: level + 1]):
        yield frames[level].schema


def holds(level: int, condition: Schema) -> bool:
    """Whether a condition holds in the scope at a level, as that scope's dump decides.

    An item's schema can't check a value outside the item, so the scope that holds
    the value does, and exports the item for each outcome.
    """
    if isinstance(condition, bool):
        return condition
    decided = DECIDED.get()
    key = (level, json.dumps(condition, sort_keys=True))
    if key not in decided:
        raise Undecided(level, condition)
    return decided[key]


def deciding[S: Schema](dump: Callable[[], S]) -> S | JsonSchemaValue:
    """The dump of the scope being exported, for each outcome of what ``holds`` asks."""
    level = max(len(FRAMES.get()) - 1, 0)
    try:
        return dump()
    except Undecided as undecided:
        if undecided.level != level:
            raise
        key = (level, json.dumps(undecided.condition, sort_keys=True))
        outcomes: list[Schema] = []
        for outcome in (True, False):
            with assigned(DECIDED, {**DECIDED.get(), key: outcome}):
                outcomes.append(deciding(dump))
        then, otherwise = outcomes
        if then == otherwise:
            return cast(S, then)
        return {
            "if": undecided.condition,
            **({} if then in (True, {}) else {"then": then}),
            **({} if otherwise in (True, {}) else {"else": otherwise}),
        }


class SchemaScope:
    """Checks emitted field availability without mutating the base schema."""

    def __init__(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> None:
        self.handler = handler
        self.schema = schema

    def alternatives(self, schema: Schema) -> list[JsonSchemaValue]:
        if isinstance(schema, bool):
            return []
        schema = self.handler.resolve_ref_schema(schema)
        result = [schema]
        for keyword in ("anyOf", "oneOf", "allOf"):
            for alternative in schema.get(keyword, []):
                result.extend(self.alternatives(alternative))
        return result

    def verify(self, steps: tuple[Step, ...], path: Path) -> list[Schema]:
        """The emitted schemas at a path, which must exist."""
        nodes: list[Schema] = [self.schema]
        for step, key in zip(steps, path, strict=True):
            children: list[Schema] = []
            for node in nodes:
                for alternative in self.alternatives(node):
                    if isinstance(key, int):
                        prefix = alternative.get("prefixItems", [])
                        children.append(
                            prefix[key]
                            if key < len(prefix)
                            else alternative.get("items", True)
                        )
                    elif key in alternative.get("properties", {}):
                        children.append(alternative["properties"][key])
                    elif isinstance(step, ContainerStep):
                        children.append(alternative.get("additionalProperties", True))
            if not children:
                raise RuleDefinitionError(
                    f"Referenced field {step.key!r} is omitted from the emitted schema"
                )
            nodes = children
        return nodes

    def items(self, nodes: list[Schema]) -> JsonSchemaValue:
        """The emitted item schemas of the arrays among nodes."""
        return {
            "anyOf": [
                alternative["items"]
                for node in nodes
                for alternative in self.alternatives(node)
                if "items" in alternative
            ]
        }


@dataclass(frozen=True, slots=True)
class Default[T]:
    """An operand's value when one model field on its path is omitted."""

    condition: Schema
    value: T


@dataclass(frozen=True, slots=True)
class Narrowing:
    """An explicit local guard attached before its predicate is constructed."""

    reference: "Reference[object]"
    targets: tuple[type, ...]

    def __post_init__(self) -> None:
        narrowing_inputs(self.reference, self.targets)

    def matches(self, instance: BaseModel) -> bool:
        return type(lookup(instance, self.reference._path)) in self.targets

    def dump(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Schema:
        location = self.reference._data(handler, schema)
        alternatives: list[Schema] = []
        for target in self.targets:
            discriminator = self.reference._shape.discriminator
            if is_model(target) and discriminator is not None:
                info = target.model_fields[discriminator]
                key = ModelStep(discriminator, target, info).exported_key(handler)
                assert key is not None
                values = get_args(TypeShape(info.annotation).annotation)
                leaf = (
                    {"const": values[0]} if len(values) == 1 else {"enum": list(values)}
                )
                alternatives.append(at((*location.path, key), leaf, required=True))
            else:
                guard_shape = TypeShape(target)
                while (
                    is_model(guard_shape.annotation)
                    and guard_shape.annotation.__pydantic_root_model__
                ):
                    guard_shape = TypeShape(
                        guard_shape.annotation.model_fields["root"].annotation
                    )
                kinds = guard_shape.kinds
                json_type = next(iter(kinds)) if len(kinds) == 1 else sorted(kinds)
                alternatives.append(
                    at(location.path, {"type": json_type}, required=True)
                )
        return alternatives[0] if len(alternatives) == 1 else {"anyOf": alternatives}


@runtime_checkable
class Check(Protocol):
    """What a node does for the references it is built from."""

    def resolve(self, instance: BaseModel) -> bool: ...

    def dump(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> JsonSchemaValue: ...


class Test(Protocol):
    """A check of one value, which is the root of its own scope."""

    @property
    def scope(self) -> Scope | None: ...

    def schema(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> Schema: ...

    def passes(self, handler: GetJsonSchemaHandler, value: object) -> bool:
        """Whether a value known at export passes, such as one of a default."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Each:
    """A value of every array item that has one, flattening values that are arrays.

    A dictionary's items are its keys. Items that ``where`` doesn't hold for are
    left out.
    """

    collection: "Reference[Any]"
    value: "Reference[Any]"
    where: Check | None = None

    @property
    def shape(self) -> TypeShape:
        return TypeShape(list[self.item_shape.declared()])  # type: ignore[misc]

    @property
    def item_shape(self) -> TypeShape:
        shape = self.value._shape
        return shape.item() if shape.kinds == {JsonKind.ARRAY} else shape

    def gather(self, items: Collection[Any]) -> list[Any]:
        values: list[Any] = []
        for item in items:
            with bound(self.value._scope, item):
                if self.where is not None and not self.where.resolve(item):
                    continue
                value = self.value._resolve(item)
            if isinstance(value, PydanticUndefinedType):
                continue
            if self.value._shape.kinds == {JsonKind.ARRAY}:
                values.extend(value)
            else:
                values.append(value)
        return values


@dataclass(frozen=True, slots=True, eq=False)
class Item:
    """A test of an item: one, or every one, of the values gathered from it passes."""

    each: Each
    test: Test
    some: bool

    @property
    def scope(self) -> Scope | None:
        return self.each.value._scope

    def schema(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Schema:
        value = self.each.value
        condition = value._condition(handler, schema)
        found = value._found(handler, schema, self.test, self.some)
        # An item that omits the value holds its default, which either passes or not.
        defaults = [
            default.condition
            for default in value._defaults(handler, schema)
            if self.known(handler, default.value) is self.some
        ]
        where = self.each.where
        included: Schema = True if where is None else where.dump(handler, schema)
        if self.some:
            passing = disjunction([conjunction([condition, found]), *defaults])
            return conjunction([included, passing])
        failing: list[Schema] = [{"if": default, "then": False} for default in defaults]
        checked = conjunction([{"if": condition, "then": found}, *failing])
        return checked if included is True else {"if": included, "then": checked}

    def passes(self, handler: GetJsonSchemaHandler, value: object) -> bool:
        with bound(self.scope, value):
            # The references read each item as its root, whatever its type.
            item = cast(BaseModel, value)
            if self.each.where is not None and not self.each.where.resolve(item):
                return not self.some
            found = self.each.value._resolve(item)
        if isinstance(found, PydanticUndefinedType):
            return not self.some
        return self.known(handler, found)

    def known(self, handler: GetJsonSchemaHandler, value: object) -> bool:
        flattened = self.each.value._shape.kinds == {JsonKind.ARRAY}
        values = cast(Collection[object], value) if flattened else [value]
        quantifier = any if self.some else all
        return quantifier(self.test.passes(handler, each) for each in values)


@dataclass(frozen=True, slots=True, eq=False)
class Reference[T]:
    """A reference already carrying its model fields, types, and local guards."""

    _shape: TypeShape
    _steps: tuple[Step, ...] = ()
    _guards: tuple[Narrowing, ...] = ()
    _each: Each | None = None
    _scope: Scope | None = None

    def __post_init__(self) -> None:
        reference_metadata(self._shape, self._steps, self._guards)

    @property
    def _path(self) -> Path:
        return tuple(step.key for step in self._steps)

    def _child(self, key: str | int) -> tuple[TypeShape, tuple[Step, ...]]:
        models = [TypeShape(a).annotation for a in self._shape.alternatives]
        if key == self._shape.discriminator and len(models) > 1:
            members = [
                ModelStep(key, model, model.model_fields[key])
                for model in models
                if is_model(model)
            ]
            if len(members) == len(models):
                shape = TypeShape(reduce(or_, (m.field.annotation for m in members)))
                return shape, (*self._steps, TagStep(key, members[0]))
        annotation = self._shape.concrete()
        if is_model(annotation):
            if not isinstance(key, str) or key not in annotation.model_fields:
                raise RuleDefinitionError(f"Unknown model field {key!r}")
            field = annotation.model_fields[key]
            step: Step = ModelStep(key, annotation, field)
            shape = TypeShape(
                field.annotation,
                field.discriminator if isinstance(field.discriminator, str) else None,
            )
        else:
            origin, args = get_origin(annotation), get_args(annotation)
            if (origin or annotation) in (dict, Mapping):
                if not isinstance(key, str) or not args or args[0] is not str:
                    raise RuleDefinitionError(
                        "Dictionary paths require typed string keys"
                    )
                shape = TypeShape(args[1])
            elif (origin or annotation) in (list, tuple, Sequence):
                if type(key) is not int or key < 0 or not args:
                    raise RuleDefinitionError(
                        "Sequence paths require a nonnegative fixed index and an element type"
                    )
                if origin is tuple and args[-1] is not Ellipsis:
                    if key >= len(args):
                        raise RuleDefinitionError(
                            "Tuple index is outside its declared shape"
                        )
                    shape = TypeShape(args[key])
                else:
                    shape = TypeShape(args[0])
            else:
                raise RuleDefinitionError(f"Cannot traverse {annotation!r}")
            step = ContainerStep(key)
        return shape, (*self._steps, step)

    def _resolve(self, instance: BaseModel) -> T | PydanticUndefinedType:
        if self._each is not None:
            items = self._each.collection._resolve(instance)
            # Gathered values are a list, the shape such a reference declares.
            return (
                items
                if isinstance(items, PydanticUndefinedType)
                else cast(T, self._each.gather(items))
            )
        instances = INSTANCES.get()
        if instances:
            if self._scope not in instances:
                raise UnboundReference("An outer value is only known in a whole rule")
            instance = instances[self._scope]
        if not all(guard.matches(instance) for guard in self._guards):
            return MISSING
        # Model lookup is dynamic; construction has checked the declared shape.
        return cast(T | PydanticUndefinedType, lookup(instance, self._path))

    def _level(self) -> int | None:
        """The level of the enclosing scope this reads, if not the one being exported."""
        frames = FRAMES.get()
        if self._scope is (frames[-1].scope if frames else None):
            return None
        for level, frame in enumerate(frames[:-1]):
            if frame.scope is self._scope:
                return level
        raise RuleDefinitionError(
            "An item can only be used inside the function it was passed to"
        )

    def _data(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Data:
        level = self._level()
        if level is None:
            return self._located(handler, schema)[0]
        depth = FRAMES.get()[-1].depth
        with enclosing(level) as outer:
            path = self._located(handler, outer)[0].path
        return Data(path, depth - FRAMES.get()[level].depth)

    def _located(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Data, list[Schema]]:
        """This reference's emitted location and the schemas there."""
        if self._each is not None:
            raise RuleDefinitionError("Gathered values have no single location")
        if self._level() is not None:
            raise RuleDefinitionError(OUTSIDE)
        keys = [(step, step.exported_key(handler)) for step in self._steps]
        emitted_steps = tuple(step for step, key in keys if key is not None)
        path = tuple(key for _, key in keys if key is not None)
        return Data(path), SchemaScope(handler, schema).verify(emitted_steps, path)

    def _condition(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> Schema:
        level = self._level()
        if level is not None:
            with enclosing(level) as outer:
                return holds(level, self._condition(handler, outer))
        if self._each is not None:
            return self._each.collection._condition(handler, schema)
        return conjunction([
            self._data(handler, schema).present(),
            *(guard.dump(handler, schema) for guard in self._guards),
        ])

    def _defaults(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Default[T], ...]:
        """One case per omitted model field on the path whose default Pydantic uses.

        None for a value outside the item being exported: ``settled`` has replaced
        such a value with the default its own scope found.
        """
        if self._level() is not None:
            return ()
        if self._each is not None:
            gathered: list[Default[T]] = []
            for case in self._each.collection._defaults(handler, schema):
                # A default gathered with an outer value isn't known until validation.
                with suppress(UnboundReference):
                    values = self._each.gather(case.value)
                    gathered.append(Default(case.condition, cast(T, values)))
            return tuple(gathered)
        path = self._data(handler, schema).path
        defaults: list[Default[T]] = []
        emitted = 0
        for index, step in enumerate(self._steps):
            if step.exported_key(handler) is None:
                continue
            if isinstance(step, ModelStep):
                default = self._default(handler, schema, index, path[:emitted], step)
                if default is not None:
                    defaults.append(default)
            emitted += 1
        return tuple(defaults)

    def _default(
        self,
        handler: GetJsonSchemaHandler,
        schema: JsonSchemaValue,
        index: int,
        parent: Path,
        step: ModelStep,
    ) -> Default[T] | None:
        paths = step.input_paths()
        if paths is None:
            return None
        value = step.default()
        if value is MISSING:
            return None
        conditions = [at(parent, absent(paths), required=True)]
        for guard in self._guards:
            guarded = guard.reference._path
            if len(guarded) <= index:
                conditions.append(guard.dump(handler, schema))
            elif type(lookup(value, guarded[index + 1 :])) not in guard.targets:
                return None
        value = lookup(value, self._path[index + 1 :])
        if value is MISSING:
            return None
        # A default Ajv can't compare against, such as a sentinel object(), has
        # no JSON value, so like Pydantic's own export it is left out.
        try:
            to_jsonable_python(value)
        except PydanticSerializationError:
            return None
        # As in _resolve, the default's type is dynamic but matches the declared shape.
        return Default(conjunction(conditions), cast(T, value))

    def _found(
        self,
        handler: GetJsonSchemaHandler,
        schema: JsonSchemaValue,
        test: Test,
        some: bool,
    ) -> Schema:
        """A schema in which one, or every one, of the values here passes a test.

        The values are the ones this gathers, its items if it is an array, or
        else itself. A caller checks that it is present.
        """
        if self._each is not None:
            item = Item(self._each, test, some)
            return self._each.collection._found(handler, schema, item, some)
        data, nodes = self._located(handler, schema)
        keyed = get_origin(TypeShape(self._shape.alternatives[0]).annotation) in (
            dict,
            Mapping,
        )
        if self._shape.kinds != {JsonKind.ARRAY} and not keyed:
            with entered(test.scope, {}, schema, data.path, below=0):
                return data.constrain(test.schema(handler, {}))
        items = (
            {"type": "string"} if keyed else SchemaScope(handler, schema).items(nodes)
        )
        with entered(test.scope, items, schema, data.path):
            item_schema = deciding(lambda: test.schema(handler, items))
        if keyed and some:
            # No keyword finds a key, so not every key fails the test.
            negated = {"not": {"propertyNames": {"not": item_schema}}}
            return data.constrain({"type": "object", **negated})
        if keyed:
            return data.constrain({"type": "object", "propertyNames": item_schema})
        if some:
            return data.constrain(containing(item_schema))
        return data.constrain({"type": "array", "items": item_schema})


@dataclass(frozen=True, slots=True)
class LiteralValue[T]:
    value: T

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", literal_contents(self.value))

    def _resolve(self, instance: BaseModel) -> T:
        return self.value

    def _data(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> T:
        return self.value

    def _condition(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> Schema:
        return True

    def _defaults(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Default[T], ...]:
        return ()


type Operand[T] = LiteralValue[T] | Reference[T]


@dataclass(frozen=True, slots=True)
class Projection:
    step: Step
    key: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", projection_metadata(self.step))

    @classmethod
    def for_collection(cls, collection: Reference[object], key: str) -> "Projection":
        items = collection._shape.array_items()
        if len(items) != 1:
            raise RuleDefinitionError(
                "unique_by requires one concrete object item type"
            )
        shape, steps = Reference[object](items[0])._child(key)
        require_shape(shape, SCALARS, "unique_by requires primitive property values")
        return cls(steps[0])

    def dump(self, handler: GetJsonSchemaHandler) -> str:
        key = self.step.exported_key(handler)
        if not isinstance(key, str):
            raise RuleDefinitionError("unique_by requires a direct object property")
        return key


def require_shape(shape: TypeShape, allowed: frozenset[JsonKind], message: str) -> None:
    if not shape.kinds <= allowed:
        raise RuleDefinitionError(message)


@definition(".when() requires runtime types, not parameterized targets")
def narrowing_inputs(
    reference: InstanceOf[Reference[object]], targets: tuple[type, ...]
) -> None:
    if not targets:
        raise RuleDefinitionError(
            ".when() requires runtime types, not parameterized targets"
        )
    reference._shape.select(reduce(or_, targets))
    models = [
        TypeShape(t).annotation
        for t in reference._shape.alternatives
        if is_model(TypeShape(t).annotation)
    ]
    if (
        len(models) > 1
        and any(is_model(t) for t in targets)
        and reference._shape.discriminator is None
    ):
        raise RuleDefinitionError(
            "Narrowing multiple model alternatives requires an explicit discriminator"
        )


@definition("Invalid reference metadata")
def reference_metadata(
    shape: InstanceOf[TypeShape],
    steps: tuple[InstanceOf[ContainerStep] | InstanceOf[ModelStep], ...],
    guards: tuple[InstanceOf[Narrowing], ...],
) -> None:
    for step in steps:
        path_key(step.key)
        if isinstance(step, ModelStep):
            if not is_model(step.model) or step.key not in step.model.model_fields:
                raise RuleDefinitionError("Invalid model field metadata")
            if step.field is not step.model.model_fields[step.key]:
                raise RuleDefinitionError("Invalid model field metadata")
    if steps and isinstance(steps[-1], ModelStep):
        terminal = steps[-1]
        expected = TypeShape(
            terminal.field.annotation,
            terminal.field.discriminator
            if isinstance(terminal.field.discriminator, str)
            else None,
        )
        path = tuple(step.key for step in steps)
        for guard in guards:
            if guard.reference._path == path:
                expected, _ = expected.select(reduce(or_, guard.targets))
        if shape != expected:
            raise RuleDefinitionError("Reference shape does not match its model field")


@definition("Paths require string keys or nonnegative indexes")
def path_key(key: PathKey) -> None:
    pass


@definition("Unsupported rule literal: {value!r}")
def literal_contents(
    value: Annotated[
        object,
        ValidateAs(
            JsonLiteral | list[JsonLiteral] | tuple[JsonLiteral, ...], lambda v: v
        ),
    ],
) -> object:
    return value


@dataclass(frozen=True, slots=True)
class OperandShape:
    allowed: frozenset[JsonKind]
    message: str

    def __call__[T](self, operand: Operand[T]) -> Operand[T]:
        shape = (
            operand._shape
            if isinstance(operand, Reference)
            else TypeShape(type(operand.value))
        )
        require_shape(shape, self.allowed, self.message)
        return operand


def primitive_array_operand[T](operand: Operand[T]) -> Operand[T]:
    if isinstance(operand, Reference):
        for item in operand._shape.array_items():
            require_shape(item, SCALARS, "Membership requires primitive array elements")
    elif not isinstance(operand.value, (list, tuple)):
        raise RuleDefinitionError("Membership requires an array operand")
    return operand


type ScalarOperand = (
    InstanceOf[Reference[Primitive]] | InstanceOf[LiteralValue[Primitive]]
)
scalar_operand = OperandShape(SCALARS, "Comparison operands must be JSON primitives")
type MembershipSubject = Annotated[
    InstanceOf[Reference[Primitive]] | InstanceOf[LiteralValue[Primitive]],
    AfterValidator(
        OperandShape(SCALARS, "Membership subjects must be JSON primitives")
    ),
]
type NumericOperand = Annotated[
    InstanceOf[Reference[Number]] | InstanceOf[LiteralValue[Number]],
    AfterValidator(
        OperandShape(
            NUMERIC,
            "Numeric comparisons require numeric operands; narrow unions with .when()",
        )
    ),
]
type ArrayOperand = Annotated[
    InstanceOf[Reference[PrimitiveArray]] | InstanceOf[LiteralValue[LiteralCollection]],
    AfterValidator(primitive_array_operand),
]


@definition("unique_by requires a string property name")
def uniqueness_inputs(
    collection: InstanceOf[Reference[ObjectCollection]],
    projection: InstanceOf[Projection],
) -> None:
    expected = Projection.for_collection(collection, projection.key)
    if projection != expected:
        raise RuleDefinitionError("unique_by projection must belong to its collection")


@definition("unique_by requires a string property name")
def projection_key(key: PropertyName) -> None:
    pass


@definition("unique_by requires a direct object property")
def projection_metadata(step: InstanceOf[ContainerStep] | InstanceOf[ModelStep]) -> str:
    key = step.key
    if not isinstance(key, str):
        raise RuleDefinitionError("unique_by requires a direct object property")
    projection_key(key)
    return key
