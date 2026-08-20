from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import NoReturn, TypeAlias, TypeVar, assert_never

from .errors import MalformedContractError, NonFiniteNumberError, UnknownFieldError

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
EnumValue = TypeVar("EnumValue", bound=StrEnum)


def _reject_constant(value: str) -> JsonValue:
    raise NonFiniteNumberError("$", value)


def _malformed(detail: str) -> NoReturn:
    raise MalformedContractError(detail)


def parse_json(document: str | bytes) -> JsonValue:
    try:
        return json.loads(document, parse_constant=_reject_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise MalformedContractError(str(error)) from None


@dataclass(frozen=True, slots=True)
class Reader:
    values: Mapping[str, JsonValue]
    path: str

    @classmethod
    def exact(cls, value: JsonValue, path: str, fields: tuple[str, ...]) -> Reader:
        match value:
            case dict() as values:
                unknown = tuple(sorted(set(values) - set(fields)))
                if unknown:
                    raise UnknownFieldError(path, unknown)
                missing = tuple(field for field in fields if field not in values)
                if missing:
                    raise MalformedContractError(f"missing fields at {path}: {', '.join(missing)}")
                return cls(values, path)
            case unreachable:
                _malformed(f"expected object at {path}")
                assert_never(unreachable)

    def value(self, name: str) -> JsonValue:
        return self.values[name]

    def string(self, name: str) -> str:
        value = self.value(name)
        match value:
            case str():
                return value
            case unreachable:
                _malformed(f"expected string at {self.path}.{name}")
                assert_never(unreachable)

    def optional_string(self, name: str) -> str | None:
        value = self.value(name)
        match value:
            case None:
                return None
            case str():
                return value
            case unreachable:
                _malformed(f"expected string or null at {self.path}.{name}")
                assert_never(unreachable)

    def integer(self, name: str) -> int:
        value = self.value(name)
        match value:
            case bool():
                raise MalformedContractError(f"expected integer at {self.path}.{name}")
            case int():
                return value
            case unreachable:
                _malformed(f"expected integer at {self.path}.{name}")
                assert_never(unreachable)

    def number(self, name: str) -> float:
        value = self.value(name)
        match value:
            case float():
                return value
            case unreachable:
                _malformed(f"expected floating-point number at {self.path}.{name}")
                assert_never(unreachable)

    def boolean(self, name: str) -> bool:
        value = self.value(name)
        match value:
            case bool():
                return value
            case unreachable:
                _malformed(f"expected boolean at {self.path}.{name}")
                assert_never(unreachable)

    def array(self, name: str) -> list[JsonValue]:
        value = self.value(name)
        match value:
            case list():
                return value
            case unreachable:
                _malformed(f"expected array at {self.path}.{name}")
                assert_never(unreachable)

    def enum(self, name: str, enum_type: type[EnumValue]) -> EnumValue:
        value = self.string(name)
        try:
            return enum_type(value)
        except ValueError:
            raise MalformedContractError(f"unknown {self.path}.{name} value {value!r}") from None


def string_value(value: JsonValue, path: str) -> str:
    match value:
        case str():
            return value
        case unreachable:
            _malformed(f"expected string at {path}")
            assert_never(unreachable)


def integer_value(value: JsonValue, path: str) -> int:
    match value:
        case bool():
            raise MalformedContractError(f"expected integer at {path}")
        case int():
            return value
        case unreachable:
            _malformed(f"expected integer at {path}")
            assert_never(unreachable)


def attribute_value(value: JsonValue, path: str) -> str | int | float | bool:
    match value:
        case None | list() | dict():
            raise MalformedContractError(f"expected scalar at {path}")
        case bool() | int() | float() | str():
            return value
        case unreachable:
            assert_never(unreachable)
