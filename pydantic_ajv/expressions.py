"""Model-shaped symbolic authoring with eager operator type checks."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Annotated, Any, ClassVar, cast

from pydantic import BaseModel, GetJsonSchemaHandler, InstanceOf, ValidateAs
from pydantic.json_schema import JsonSchemaValue

from .nodes import (
    Disjoint,
    Equality,
    EqualityOperator,
    Every,
    Logical,
    LogicalOperator,
    Membership,
    Node,
    Ordering,
    OrderingOperator,
    Uniqueness,
)
from .references import (
    Each,
    JsonKind,
    LiteralValue,
    Narrowing,
    Number,
    Operand,
    Primitive,
    Projection,
    Reference,
    RuleDefinitionError,
    Scope,
    Step,
    TypeShape,
    bound,
    deciding,
    is_model,
)
from .validation import (
    JsonCollection,
    JsonLiteral,
    JsonNumber,
    PathKey,
    PropertyName,
    definition,
)


@dataclass(frozen=True, slots=True)
class Rule:
    """A named expression evaluated as a boolean or dumped as a constraint."""

    node: Node
    id: str = "rule"
    description: str | None = None
    error: str | None = None

    def resolve(self, instance: BaseModel) -> bool:
        with bound(None, instance):
            return self.node.resolve(instance)

    def dump(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> JsonSchemaValue:
        fragment = dict(deciding(lambda: self.node.dump(handler, schema)))
        fragment["title"] = self.id
        if self.description is not None:
            fragment["description"] = self.description
        if self.error is not None:
            fragment["errorMessage"] = self.error.replace("${", "\\$\\{")
        return fragment

    def __bool__(self) -> bool:
        raise RuleDefinitionError(
            "Rules have no Python truth value; use & or |, and split chained comparisons"
        )

    def __and__(self, other: "Rule") -> "Rule":
        return Rule(Logical(LogicalOperator.AND, self.node, other.node))

    def __or__(self, other: "Rule") -> "Rule":
        return Rule(Logical(LogicalOperator.OR, self.node, other.node))


@dataclass(frozen=True, slots=True)
class ModelAttribute:
    """A generated model field, constructed lazily to support recursive models."""

    name: str

    def __get__(
        self, instance: "RuleModel | None", owner: "type[RuleModel]"
    ) -> "RuleModel | ModelAttribute":
        return self if instance is None else instance[self.name]


class RuleModel(Reference[Any]):
    """A typed symbolic value; concrete models have generated field descriptors.

    A rule factory receives the model-specific root automatically. Use
    ``RuleModel.for_model(Model)`` when constructing a standalone expression.
    """

    __slots__ = ()
    _model_types: ClassVar[dict[type[BaseModel], "type[RuleModel]"]] = {}

    @classmethod
    def for_model(cls, model: type[BaseModel]) -> "RuleModel":
        return cls._new(TypeShape(model))

    @classmethod
    def _new(
        cls,
        shape: TypeShape,
        steps: tuple[Step, ...] = (),
        guards: tuple[Narrowing, ...] = (),
        each: Each | None = None,
        scope: Scope | None = None,
    ) -> "RuleModel":
        symbolic = RuleModel
        if is_model(shape.annotation):
            model = shape.annotation
            if model not in cls._model_types:
                cls._model_types[model] = type(
                    f"{model.__name__}RuleModel",
                    (RuleModel,),
                    {
                        "__slots__": (),
                        "__module__": model.__module__,
                        "__annotations__": dict.fromkeys(model.model_fields, RuleModel),
                        **{name: ModelAttribute(name) for name in model.model_fields},
                    },
                )
            symbolic = cls._model_types[model]
        return symbolic(shape, steps, guards, each, scope)

    def __getattr__(self, name: str) -> "RuleModel":
        if name.startswith("_"):
            raise AttributeError(name)
        if (
            name != self._shape.discriminator
            and not is_model(self._shape.concrete())
            and self._shape.kinds != {JsonKind.ARRAY}
        ):
            raise RuleDefinitionError(
                "Attribute access requires a model; use indexing for containers"
            )
        return self[name]

    @classmethod
    def _item(cls, shape: TypeShape) -> "RuleModel":
        return cls._new(shape, scope=Scope())

    def _gather(self, value: "RuleModel", where: Node | None = None) -> "RuleModel":
        each = Each(self, value, where)
        return RuleModel._new(each.shape, each=each, scope=self._scope)

    def _mapped(self, change: "Callable[[RuleModel], RuleModel]") -> "RuleModel":
        assert self._each is not None
        # Gathered values come from references made while authoring the rule.
        each = replace(self._each, value=change(cast(RuleModel, self._each.value)))
        return RuleModel._new(each.shape, each=each, scope=self._scope)

    @definition("Paths require string keys or nonnegative indexes")
    def __getitem__(self, key: PathKey) -> "RuleModel":
        each = self._each
        if each is not None and each.value._shape == each.item_shape:
            return self._mapped(lambda value: value[key])
        if isinstance(key, str) and self._shape.kinds == {JsonKind.ARRAY}:
            return self._gather(RuleModel._item(self._shape.item())[key])
        if each is not None:
            raise RuleDefinitionError("Gathered values have no single item")
        shape, steps = Reference._child(self, key)
        return RuleModel._new(shape, steps, self._guards, scope=self._scope)

    def when(self, target: object) -> "RuleModel":
        if self._each is not None:
            return self._mapped(lambda value: value.when(target))
        shape, targets = self._shape.select(target)
        guard = Narrowing(self, targets)
        guards = (*self._guards, guard)
        return RuleModel._new(shape, self._steps, guards, scope=self._scope)

    def __bool__(self) -> bool:
        raise RuleDefinitionError("Compare a reference to construct a rule")

    @definition("Unsupported rule literal: {value!r}")
    def _equality(
        self,
        operator: EqualityOperator,
        other: "Annotated[object, ValidateAs(InstanceOf[RuleModel] | JsonLiteral, lambda value: value)]",
    ) -> Rule:
        return Rule(Equality(operator, self, _operand(other)))

    @definition(
        "Numeric comparisons require numeric operands; narrow unions with .when()"
    )
    def _ordering(
        self, operator: OrderingOperator, other: "InstanceOf[RuleModel] | JsonNumber"
    ) -> Rule:
        return Rule(Ordering(operator, self, _operand(other)))

    def __eq__(self, other: object) -> Rule:  # type: ignore[override]
        return self._equality(EqualityOperator.EQ, other)

    def __ne__(self, other: object) -> Rule:  # type: ignore[override]
        return self._equality(EqualityOperator.NE, other)

    def __lt__(self, other: "RuleModel | Number") -> Rule:
        return self._ordering(OrderingOperator.LT, other)

    def __le__(self, other: "RuleModel | Number") -> Rule:
        return self._ordering(OrderingOperator.LE, other)

    def __gt__(self, other: "RuleModel | Number") -> Rule:
        return self._ordering(OrderingOperator.GT, other)

    def __ge__(self, other: "RuleModel | Number") -> Rule:
        return self._ordering(OrderingOperator.GE, other)

    @definition("Membership requires an array of primitive elements")
    def in_[T: Primitive](
        self, collection: "InstanceOf[RuleModel] | JsonCollection[T]"
    ) -> Rule:
        return Rule(Membership(self, _collection(collection)))

    @definition("Membership requires an array of primitive elements")
    def contains(
        self,
        value: "Annotated[object, ValidateAs(InstanceOf[RuleModel] | JsonLiteral, lambda value: value)]",
    ) -> Rule:
        return Rule(Membership(_operand(value), self))

    @definition("disjoint requires two arrays of primitive elements")
    def disjoint[T: Primitive](
        self, other: "InstanceOf[RuleModel] | JsonCollection[T]"
    ) -> Rule:
        return Rule(Disjoint(self, _collection(other)))

    def every(self, check: "Callable[[RuleModel], Rule]") -> Rule:
        """A rule that ``check`` returns for each item, which it receives as its root."""
        item, node = self._item_rule(check)
        assert item._scope is not None
        return Rule(Every(self, item._scope, node))

    def keys(self) -> "RuleModel":
        """The keys of a dictionary, as gathered values."""
        return self._gather(RuleModel._item(self._shape.keys()))

    def where(self, check: "Callable[[RuleModel], Rule]") -> "RuleModel":
        """The items, as gathered values, for which the rule ``check`` returns holds."""
        return self._gather(*self._item_rule(check))

    def _item_rule(
        self, check: "Callable[[RuleModel], Rule]"
    ) -> "tuple[RuleModel, Node]":
        item = RuleModel._item(self._shape.item())
        result = check(item)
        if not isinstance(result, Rule):
            raise RuleDefinitionError(
                "every and where require a function that returns a Rule"
            )
        return item, result.node

    @definition("unique_by requires a string property name")
    def unique_by(self, property_name: PropertyName) -> Rule:
        return Rule(Uniqueness(self, Projection.for_collection(self, property_name)))


def _collection[T: Primitive](
    values: RuleModel | JsonCollection[T],
) -> Reference[Any] | LiteralValue[Any]:
    return values if isinstance(values, RuleModel) else LiteralValue(tuple(values))


def _operand(value: object) -> Operand[Any]:
    # Dynamic model authoring cannot statically know a field's value type.
    # Each node validates this operand against its declared shape on construction.
    return value if isinstance(value, RuleModel) else LiteralValue(value)
