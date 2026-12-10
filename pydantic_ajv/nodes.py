"""Expression nodes own construction checks, evaluation, and schema output."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import combinations, product
from operator import ge, gt, le, lt
from typing import Self, cast

from pydantic import BaseModel, GetJsonSchemaHandler, InstanceOf
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import PydanticUndefinedType, to_jsonable_python

from .references import (
    ArrayOperand,
    Data,
    Default,
    LiteralCollection,
    LiteralValue,
    MembershipSubject,
    Number,
    NumericOperand,
    ObjectCollection,
    Operand,
    Primitive,
    PrimitiveArray,
    Projection,
    Reference,
    RuleDefinitionError,
    ScalarOperand,
    Schema,
    SchemaScope,
    Scope,
    Test,
    UnboundReference,
    bound,
    conjunction,
    containing,
    deciding,
    enclosing,
    entered,
    holds,
    lookup,
    scalar_operand,
    uniqueness_inputs,
)
from .validation import definition


class EqualityOperator(StrEnum):
    EQ = "eq"
    NE = "ne"


class OrderingOperator(StrEnum):
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"

    def compare(self, left: Number, right: Number) -> bool:
        operation: Callable[[Number, Number], bool] = {
            self.LT: lt,
            self.LE: le,
            self.GT: gt,
            self.GE: ge,
        }[self]
        return operation(left, right)

    @property
    def reverse(self) -> "OrderingOperator":
        return {self.LT: self.GT, self.LE: self.GE, self.GT: self.LT, self.GE: self.LE}[
            self
        ]

    @property
    def keyword(self) -> str:
        return {
            self.LT: "exclusiveMaximum",
            self.LE: "maximum",
            self.GT: "exclusiveMinimum",
            self.GE: "minimum",
        }[self]


class LogicalOperator(StrEnum):
    AND = "and"
    OR = "or"


class Node(ABC):
    """Implement both methods to add an operation; no backend registry exists."""

    @abstractmethod
    def resolve(self, instance: BaseModel) -> bool: ...

    @abstractmethod
    def dump(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> JsonSchemaValue: ...


class AtomicNode[Left, Right, SchemaLeft, SchemaRight](Node):
    """Local guards and missing operands skip only this predicate.

    An omitted model field with a default is not missing: as in Pydantic, the
    predicate checks the default instead.
    """

    @property
    @abstractmethod
    def operands(self) -> tuple[Operand[Left], Operand[Right]]: ...

    @abstractmethod
    def test(self, left: Left, right: Right) -> bool: ...

    @abstractmethod
    def rebuild(self, left: Operand[Left], right: Operand[Right]) -> Self:
        """This predicate over other operands, such as a default in place of a field."""

    @abstractmethod
    def constraint(self, left: SchemaLeft, right: SchemaRight) -> Schema: ...

    def resolve(self, instance: BaseModel) -> bool:
        left_operand, right_operand = self.operands
        left, right = left_operand._resolve(instance), right_operand._resolve(instance)
        if isinstance(left, PydanticUndefinedType) or isinstance(
            right, PydanticUndefinedType
        ):
            return True
        return self.test(left, right)

    @abstractmethod
    def values(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[SchemaLeft, SchemaRight]: ...

    def branch(
        self,
        handler: GetJsonSchemaHandler,
        schema: JsonSchemaValue,
        conditions: list[Schema],
    ) -> JsonSchemaValue:
        condition = conjunction([
            *conditions,
            *(operand._condition(handler, schema) for operand in self.operands),
        ])
        return {"if": condition, "then": self.then(handler, schema)}

    def then(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Schema:
        return self.constraint(*self.values(handler, schema))

    def outside(self, handler: GetJsonSchemaHandler) -> bool | None:
        """Whether this holds, when it reads no value of the item being exported.

        Then it is the same for every item, so the innermost scope it reads decides.
        """
        levels = [o._level() for o in self.operands if isinstance(o, Reference)]
        level = max((level for level in levels if level is not None), default=None)
        if level is None or None in levels:
            return None
        with enclosing(level) as outer:
            check = self.dump(handler, outer)
        return holds(level, check)

    def dump(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> JsonSchemaValue:
        outside = self.outside(handler)
        if outside is not None:
            return {} if outside else {"not": {}}
        left, right = self.operands
        settled_left, settled_right = settled(left, handler), settled(right, handler)
        if settled_left is None or settled_right is None:
            return {}
        if settled_left is not left or settled_right is not right:
            return self.rebuild(settled_left, settled_right).dump(handler, schema)
        branches = [self.branch(handler, schema, [])]
        cases = product(
            [None, *left._defaults(handler, schema)],
            [None, *right._defaults(handler, schema)],
        )
        for left_case, right_case in cases:
            if left_case is None and right_case is None:
                continue
            branch = self.default_branch(
                handler, schema, (left, left_case), (right, right_case)
            )
            if branch is not None:
                branches.append(branch)
        return branches[0] if len(branches) == 1 else {"allOf": branches}

    def default_branch(
        self,
        handler: GetJsonSchemaHandler,
        schema: JsonSchemaValue,
        left: tuple[Operand[Left], Default[Left] | None],
        right: tuple[Operand[Right], Default[Right] | None],
    ) -> JsonSchemaValue | None:
        """Check the defaults statically, or rebuild with each default as a literal."""
        conditions = [case.condition for _, case in (left, right) if case is not None]
        (left_operand, left_case), (right_operand, right_case) = left, right
        left_static = left_case is not None or isinstance(left_operand, LiteralValue)
        right_static = right_case is not None or isinstance(right_operand, LiteralValue)
        if left_static and right_static:
            left_value = static(left_operand, left_case)
            right_value = static(right_operand, right_case)
            if self.test(left_value, right_value):
                return None
            return {"if": conjunction(conditions), "then": False}
        node = self.rebuild(
            left_operand if left_case is None else literal(left_case),
            right_operand if right_case is None else literal(right_case),
        )
        if (outside := node.outside(handler)) is not None:
            return None if outside else {"if": conjunction(conditions), "then": False}
        return node.branch(handler, schema, conditions)


@dataclass(frozen=True, slots=True)
class Equality(AtomicNode[Primitive, Primitive, Data, Primitive | Data]):
    operator: EqualityOperator
    left: Operand[Primitive]
    right: Operand[Primitive]
    _schema_operands: tuple[Reference[Primitive], Operand[Primitive]] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        equality_inputs(self.operator, self.left, self.right)
        object.__setattr__(
            self, "_schema_operands", comparison_operands(self.left, self.right)
        )

    @property
    def operands(self) -> tuple[Operand[Primitive], Operand[Primitive]]:
        return self.left, self.right

    def test(self, left: Primitive, right: Primitive) -> bool:
        return left == right if self.operator is EqualityOperator.EQ else left != right

    def rebuild(self, left: Operand[Primitive], right: Operand[Primitive]) -> Self:
        return type(self)(self.operator, left, right)

    def values(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Data, Primitive | Data]:
        left, right = self._schema_operands
        return left._data(handler, schema), right._data(handler, schema)

    def constraint(self, left: Data, right: Primitive | Data) -> Schema:
        if isinstance(right, Data) and left.up:
            # Only the item's own value can be constrained.
            left, right = right, left
        value = right.relative_to(left) if isinstance(right, Data) else right
        target = {"const": value}
        return left.constrain(
            {"not": target} if self.operator is EqualityOperator.NE else target
        )


@dataclass(frozen=True, slots=True)
class Ordering(AtomicNode[Number, Number, Data, Number | Data]):
    operator: OrderingOperator
    left: Operand[Number]
    right: Operand[Number]
    _schema_operands: tuple[Reference[Number], Operand[Number]] = field(
        init=False, repr=False
    )
    _schema_operator: OrderingOperator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ordering_inputs(self.operator, self.left, self.right)
        object.__setattr__(
            self, "_schema_operands", comparison_operands(self.left, self.right)
        )
        object.__setattr__(
            self,
            "_schema_operator",
            self.operator
            if isinstance(self.left, Reference)
            else self.operator.reverse,
        )

    @property
    def operands(self) -> tuple[Operand[Number], Operand[Number]]:
        return self.left, self.right

    def test(self, left: Number, right: Number) -> bool:
        return self.operator.compare(left, right)

    def rebuild(self, left: Operand[Number], right: Operand[Number]) -> Self:
        return type(self)(self.operator, left, right)

    def values(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Data, Number | Data]:
        left, right = self._schema_operands
        return left._data(handler, schema), right._data(handler, schema)

    def constraint(self, left: Data, right: Number | Data) -> Schema:
        operator = self._schema_operator
        if isinstance(right, Data) and left.up:
            # Only the item's own value can be constrained.
            left, right, operator = right, left, operator.reverse
        value = right.relative_to(left) if isinstance(right, Data) else right
        return left.constrain({"type": "number", operator.keyword: value})


@dataclass(frozen=True, slots=True, eq=False)
class Same:
    """A test that a gathered value is the subject, a value from outside its scope."""

    subject: Operand[Primitive]
    scope: Scope = field(default_factory=Scope)

    def schema(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Schema:
        subject = self.subject._data(handler, schema)
        if isinstance(subject, Data):
            return {"const": subject.relative_to(Data(()))}
        return {"const": subject}

    def passes(self, handler: GetJsonSchemaHandler, value: object) -> bool:
        subject = self.subject
        if isinstance(subject, LiteralValue):
            return value == subject.value
        # The subject is only known to the schema of its own scope, which decides.
        level = subject._level()
        assert level is not None
        with enclosing(level) as outer:
            check = subject._data(handler, outer).constrain({
                "const": to_jsonable_python(value)
            })
        return holds(level, check)


@dataclass(frozen=True, slots=True)
class Membership(
    AtomicNode[Primitive, PrimitiveArray, Primitive | Data, LiteralCollection | Data]
):
    subject: Operand[Primitive]
    collection: Reference[PrimitiveArray] | LiteralValue[LiteralCollection]

    def __post_init__(self) -> None:
        membership_inputs(self.subject, self.collection)

    @property
    def operands(self) -> tuple[Operand[Primitive], Operand[PrimitiveArray]]:
        return self.subject, self.collection

    def test(self, left: Primitive, right: PrimitiveArray) -> bool:
        return left in right

    def rebuild(self, left: Operand[Primitive], right: Operand[PrimitiveArray]) -> Self:
        # A literal collection is a list or tuple; construction checks it.
        collection = cast(
            Reference[PrimitiveArray] | LiteralValue[LiteralCollection], right
        )
        return type(self)(left, collection)

    def values(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Primitive | Data, LiteralCollection | Data]:
        return self.subject._data(handler, schema), self.collection._data(
            handler, schema
        )

    def then(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Schema:
        collection = self.collection
        if isinstance(collection, Reference) and collection._each is not None:
            if collection._level() is not None:
                raise RuleDefinitionError(
                    "A value of an item can't be checked against values gathered"
                    " from outside the item"
                )
            # One of the gathered values is the subject.
            test: Test = Same(self.subject)
            return collection._found(handler, schema, test, some=True)
        return super().then(handler, schema)

    def constraint(
        self, left: Primitive | Data, right: LiteralCollection | Data
    ) -> Schema:
        if isinstance(right, Data):
            if isinstance(left, Data) and not left.up:
                return left.constrain({"enum": right.relative_to(left)})
            # A value from outside the item is read from each item of the array.
            value = left.relative_to(right.item()) if isinstance(left, Data) else left
            return right.constrain(containing({"const": value}))
        values = distinct(right)
        if isinstance(left, Data):
            return left.constrain({"enum": values}) if values else False
        return left in values


@dataclass(frozen=True, slots=True, eq=False)
class Apart:
    """A test that a gathered value isn't in an array from outside its scope."""

    other: Operand[PrimitiveArray]
    scope: Scope = field(default_factory=Scope)

    def schema(self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue) -> Schema:
        other = self.other._data(handler, schema)
        if isinstance(other, Data):
            return {"not": {"enum": other.relative_to(Data(()))}}
        values = distinct(tuple(other))
        return {"not": {"enum": values}} if values else True

    def passes(self, handler: GetJsonSchemaHandler, value: object) -> bool:
        other = self.other
        if isinstance(other, LiteralValue):
            return value not in other.value
        # The array is only known to the schema of its own scope, which decides.
        level = other._level()
        assert level is not None
        differs = {"not": {"const": to_jsonable_python(value)}}
        with enclosing(level) as outer:
            check = other._data(handler, outer).constrain({
                "type": "array",
                "items": differs,
            })
        return holds(level, check)


@dataclass(frozen=True, slots=True)
class Disjoint(AtomicNode[PrimitiveArray, PrimitiveArray, Schema, None]):
    """Two arrays that share no value: no value of one is in the other."""

    left: Reference[PrimitiveArray] | LiteralValue[LiteralCollection]
    right: Reference[PrimitiveArray] | LiteralValue[LiteralCollection]

    def __post_init__(self) -> None:
        try:
            disjoint_inputs(self.left, self.right)
        except RuleDefinitionError as error:
            # The operand types describe themselves in terms of membership.
            raise RuleDefinitionError(
                "disjoint requires two arrays of primitive elements"
            ) from error

    @property
    def operands(self) -> tuple[Operand[PrimitiveArray], Operand[PrimitiveArray]]:
        return self.left, self.right

    def test(self, left: PrimitiveArray, right: PrimitiveArray) -> bool:
        return not any(value in right for value in left)

    def rebuild(
        self, left: Operand[PrimitiveArray], right: Operand[PrimitiveArray]
    ) -> Self:
        # A literal array is a list or tuple; construction checks it.
        side = Reference[PrimitiveArray] | LiteralValue[LiteralCollection]
        return type(self)(cast(side, left), cast(side, right))

    def values(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Schema, None]:
        """The whole constraint, which is built from the references themselves."""
        checked, other = self.sides()
        test: Test = Apart(other)
        return checked._found(handler, schema, test, some=False), None

    def constraint(self, left: Schema, right: None) -> Schema:
        return left

    def sides(self) -> tuple[Reference[PrimitiveArray], Operand[PrimitiveArray]]:
        """The array whose values the schema checks, and the one it reads.

        It checks each value where it is, so it reads the other array whole: that
        one can be outside the item, but only the checked one can be gathered.
        """
        for checked, other in ((self.left, self.right), (self.right, self.left)):
            if (
                isinstance(checked, Reference)
                and checked._level() is None
                and not (isinstance(other, Reference) and other._each is not None)
            ):
                return checked, other
        raise RuleDefinitionError(
            "disjoint can gather the values of one array, from the item it is in"
        )


@dataclass(frozen=True, slots=True)
class Uniqueness(AtomicNode[ObjectCollection, str, Data, str]):
    collection: Reference[ObjectCollection]
    projection: Projection
    _property: LiteralValue[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        uniqueness_inputs(self.collection, self.projection)
        object.__setattr__(self, "_property", LiteralValue(self.projection.key))

    @property
    def operands(self) -> tuple[Operand[ObjectCollection], Operand[str]]:
        return self.collection, self._property

    def test(self, left: ObjectCollection, right: str) -> bool:
        return not any(
            a == b
            for a, b in combinations((lookup(item, (right,)) for item in left), 2)
        )

    def rebuild(self, left: Operand[ObjectCollection], right: Operand[str]) -> Self:
        # The property is always literal, so a defaulted collection is checked
        # statically and never rebuilt.
        if not isinstance(left, Reference):
            raise RuleDefinitionError("unique_by requires a model reference")
        return type(self)(left, self.projection)

    def values(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> tuple[Data, str]:
        return self.collection._data(handler, schema), self.projection.dump(handler)

    def constraint(self, left: Data, right: str) -> Schema:
        return left.constrain({"type": "array", "uniqueItemProperties": [right]})


def settled[T](operand: Operand[T], handler: GetJsonSchemaHandler) -> Operand[T] | None:
    """A value from outside the item as its own scope has it, or None if missing.

    That scope's dump decides whether the value is there or which omitted field
    leaves it a default, which becomes a literal.
    """
    level = operand._level() if isinstance(operand, Reference) else None
    if level is None:
        return operand
    with enclosing(level) as outer:
        condition = operand._condition(handler, outer)
        defaults = operand._defaults(handler, outer)
    if holds(level, condition):
        return operand
    return next((literal(d) for d in defaults if holds(level, d.condition)), None)


def distinct(values: LiteralCollection) -> list[Primitive]:
    """Values for an enum, whose uniqueness tells booleans from numbers, unlike Python."""
    return [
        item
        for index, item in enumerate(values)
        if not any(
            isinstance(item, bool) == isinstance(prior, bool) and item == prior
            for prior in values[:index]
        )
    ]


def static[T](operand: Operand[T], case: Default[T] | None) -> T:
    if case is not None:
        return case.value
    assert isinstance(operand, LiteralValue)
    return operand.value


def literal[T](case: Default[T]) -> LiteralValue[T]:
    # Ajv compares JSON, so enum members and other Python values are dumped first.
    return LiteralValue(cast(T, to_jsonable_python(case.value)))


def comparison_operands[T](
    left: Operand[T], right: Operand[T]
) -> tuple[Reference[T], Operand[T]]:
    if isinstance(left, Reference):
        return left, right
    if isinstance(right, Reference):
        return right, left
    raise RuleDefinitionError("A comparison requires a model reference")


@definition("Comparison operands must be JSON primitives")
def equality_inputs(
    operator: EqualityOperator, left: ScalarOperand, right: ScalarOperand
) -> None:
    # Any value can be null, so a model or array compares with None.
    if not any(isinstance(o, LiteralValue) and o.value is None for o in (left, right)):
        scalar_operand(left)
        scalar_operand(right)


@definition("Numeric comparisons require numeric operands; narrow unions with .when()")
def ordering_inputs(
    operator: OrderingOperator, left: NumericOperand, right: NumericOperand
) -> None:
    pass


@definition("disjoint requires two arrays of primitive elements")
def disjoint_inputs(left: ArrayOperand, right: ArrayOperand) -> None:
    pass


@definition("Membership requires an array of primitive elements")
def membership_inputs(subject: MembershipSubject, collection: ArrayOperand) -> None:
    pass


@dataclass(frozen=True, slots=True)
class Logical(Node):
    operator: LogicalOperator
    left: Node
    right: Node

    def __post_init__(self) -> None:
        logical_inputs(self.operator, self.left, self.right)

    def resolve(self, instance: BaseModel) -> bool:
        if self.operator is LogicalOperator.AND:
            return self.left.resolve(instance) and self.right.resolve(instance)
        return self.left.resolve(instance) or self.right.resolve(instance)

    def dump(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> JsonSchemaValue:
        return {
            "allOf" if self.operator is LogicalOperator.AND else "anyOf": [
                self.left.dump(handler, schema),
                self.right.dump(handler, schema),
            ]
        }


@dataclass(frozen=True, slots=True)
class Every(Node):
    """A node, built from an item reference, that holds for every item of an array."""

    collection: Reference[PrimitiveArray | ObjectCollection]
    scope: Scope
    node: Node

    def __post_init__(self) -> None:
        every_inputs(self.collection, self.scope, self.node)

    def holds(self, items: PrimitiveArray | ObjectCollection) -> bool:
        for item in items:
            with bound(self.scope, item):
                # The item node reads each item as its root, whatever its type.
                if not self.node.resolve(cast(BaseModel, item)):
                    return False
        return True

    def resolve(self, instance: BaseModel) -> bool:
        items = self.collection._resolve(instance)
        return isinstance(items, PydanticUndefinedType) or self.holds(items)

    def dump(
        self, handler: GetJsonSchemaHandler, schema: JsonSchemaValue
    ) -> JsonSchemaValue:
        data, nodes = self.collection._located(handler, schema)
        items = SchemaScope(handler, schema).items(nodes)
        with entered(self.scope, items, schema, data.path):
            item = deciding(lambda: self.node.dump(handler, items))
        branches: list[JsonSchemaValue] = []
        # An item rule that only reads missing outside values checks nothing.
        if item:
            branches.append({
                "if": self.collection._condition(handler, schema),
                "then": data.constrain({"type": "array", "items": item}),
            })
        for case in self.collection._defaults(handler, schema):
            # A default checked against an outer value isn't known until validation.
            with suppress(UnboundReference):
                if not self.holds(case.value):
                    branches.append({"if": case.condition, "then": False})
        return (
            branches[0]
            if len(branches) == 1
            else {"allOf": branches}
            if branches
            else {}
        )


@definition("every requires an array reference, a scope, and a node")
def every_inputs(
    collection: InstanceOf[Reference[object]],
    scope: InstanceOf[Scope],
    node: InstanceOf[Node],
) -> None:
    collection._shape.item()


@definition("Logical operations require an operator and two nodes")
def logical_inputs(
    operator: LogicalOperator, left: InstanceOf[Node], right: InstanceOf[Node]
) -> None:
    pass
