"""Tool registry: the schemas the model sees and the dispatcher that runs the calls.

Schemas are derived from each function's signature and docstring, so the docstring is
the prompt. The summary (text before "Args:") becomes the tool description, and each
"name: text" line under Args becomes that parameter's description.
"""

import inspect
import logging
import re
import types
import typing
from collections.abc import Callable
from typing import Any

from devaccess.tools.data import (
    get_climate_monthly,
    get_sdg_data,
    lookup_place,
    search_sdg_series,
)

logger = logging.getLogger(__name__)

DATA_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    fn.__name__: fn for fn in (lookup_place, search_sdg_series, get_sdg_data, get_climate_monthly)
}
_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    dict: "object",
    list: "array",
}


def _json_type(
    annotation: Any,
) -> str:
    """Map a Python annotation to a JSON schema type, ignoring Optional."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(options[0])
    return _JSON_TYPES.get(origin or annotation, "string")


def _parse_docstring(
    doc: str,
) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into its summary and per-parameter text."""
    summary, _, rest = inspect.cleandoc(doc).partition("\nArgs:")
    args_block = rest.partition("\nReturns:")[0]
    params = {
        match.group(1): " ".join(match.group(2).split())
        for match in re.finditer(r"^\s+(\w+): (.+(?:\n\s{8,}.+)*)", args_block, re.MULTILINE)
    }
    return " ".join(summary.split()), params


def tool_schema(
    fn: Callable[..., Any],
) -> dict[str, Any]:
    """Build an OpenAI-style function schema from a function.

    Args:
        fn: A typed function with a Google-style docstring.

    Returns:
        A schema dict accepted by LiteLLM's tools argument.
    """
    summary, descriptions = _parse_docstring(fn.__doc__ or "")
    hints = typing.get_type_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        properties[name] = {
            "type": _json_type(hints[name]),
            "description": descriptions.get(name, ""),
        }
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": summary,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def data_tool_schemas() -> list[dict[str, Any]]:
    """Return the schemas for every data tool."""
    return [tool_schema(fn) for fn in DATA_TOOLS.values()]


def call_tool(
    name: str,
    arguments: dict[str, Any],
    tools: dict[str, Callable[..., dict[str, Any]]] = DATA_TOOLS,
) -> dict[str, Any]:
    """Run one tool call and return its result, or an error the model can read.

    Args:
        name: Tool name the model asked for.
        arguments: Parsed arguments.
        tools: The tools this agent may call.

    Returns:
        The tool's dict result, or {"error": ...} for an unknown tool or bad arguments.
    """
    fn = tools.get(name)
    if fn is None:
        return {"error": f"unknown tool '{name}'", "available": sorted(tools)}
    try:
        return fn(**arguments)
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
