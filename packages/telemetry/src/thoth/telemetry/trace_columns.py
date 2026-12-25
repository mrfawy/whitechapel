"""A row class's columns in Arrow's types, from its fields' annotations, so a
column is declared once, on its row class (GameRow, DecisionRow): a str, int
or float is a scalar, a Mapping of them a map."""

from collections.abc import Mapping
from dataclasses import fields
from typing import Any, get_args, get_origin, get_type_hints

import pyarrow as pa

SCALARS: dict[Any, pa.DataType] = {str: pa.string(), int: pa.int64(), float: pa.float64()}


def schemaOf(rowClass: type, metadata: Mapping[str, str]) -> pa.Schema:
    """The row class's columns, in the order of its fields, with `metadata`."""
    hints = get_type_hints(rowClass)
    return pa.schema([(f.name, arrowType(hints[f.name])) for f in fields(rowClass)], metadata=dict(metadata))


def arrowType(annotation: Any) -> pa.DataType:
    """A field's column type."""
    if get_origin(annotation) is Mapping:
        key, value = get_args(annotation)
        return pa.map_(SCALARS[key], SCALARS[value])
    return SCALARS[annotation]


def rowsOf(rowClass: type, table: pa.Table) -> list[Any]:
    """The table's rows as `rowClass`'s, a map back as a dict."""
    hints = get_type_hints(rowClass)
    readers = {f.name: _reader(hints[f.name]) for f in fields(rowClass)}
    return [_row(rowClass, readers, values) for values in table.to_pylist()]


def _row(rowClass: type, readers: Mapping[str, Any], values: Mapping[str, Any]) -> Any:
    """One row of the table as a `rowClass`."""
    return rowClass(**{name: readers[name](value) for name, value in values.items()})


def _reader(annotation: Any) -> Any:
    """How a column's value becomes the field's: Arrow gives (key, value) pairs for a map."""
    return dict if get_origin(annotation) is Mapping else _same


def _same(value: Any) -> Any:
    return value
