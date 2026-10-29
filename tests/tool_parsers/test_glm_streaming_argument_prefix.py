# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streamed arguments must be append-only JSON, including unknown/typed values."""

import json
from unittest.mock import Mock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.tool_parsers.glm4_moe_tool_parser import Glm4MoeModelToolParser
from vllm.tool_parsers.glm47_moe_tool_parser import Glm47MoeModelToolParser


def make_parser(parser_cls, value_schema):
    tokenizer = Mock()
    tokenizer.get_vocab.return_value = {"<tool_call>": 1, "</tool_call>": 2}
    properties = {"input": {"type": "string"}}
    if value_schema is not None:
        properties["path"] = value_schema
    tools = [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="edit", parameters={"type": "object", "properties": properties}
            )
        )
    ]
    return parser_cls(tokenizer, tools=tools), ChatCompletionRequest(
        model="glm-test", messages=[], tools=tools
    )


@pytest.mark.parametrize(
    "parser_cls", [Glm4MoeModelToolParser, Glm47MoeModelToolParser]
)
@pytest.mark.parametrize("chunk_size", [1, 3, 5, 17, 4096])
@pytest.mark.parametrize(
    "raw,schema,expected",
    [
        (
            "C:/Users/zhang/AppData/Local/Temp/bench_qwen_20261028.py",
            None,
            "C:/Users/zhang/AppData/Local/Temp/bench_qwen_20261028.py",
        ),
        (
            "Unexpected token C in JSON at position 138",
            None,
            "Unexpected token C in JSON at position 138",
        ),
        ("1e3", {"type": "number"}, 1000.0),
        (" 42 ", {"type": "integer"}, 42),
        ("True", {"type": "boolean"}, True),
        (
            '{"first":1,"second":[2,3]}',
            {"type": "object"},
            {"first": 1, "second": [2, 3]},
        ),
        ("['a', 'b']", {"type": "array"}, ["a", "b"]),
        ("[1,2]", {"type": ["array", "string"]}, [1, 2]),
        ("**/*glmm*", {"type": ["string", "array"]}, "**/*glmm*"),
        (
            "{tool,work,tmp,c}/**/*{vllm,,glm}*",
            None,
            "{tool,work,tmp,c}/**/*{vllm,,glm}*",
        ),
        ('"quoted"', None, "quoted"),
        (" 中文\n尾行\\path ", {"type": "string"}, " 中文\n尾行\\path "),
    ],
)
def test_streamed_json_matches_nonstreaming(
    parser_cls, chunk_size, raw, schema, expected
):
    parser, request = make_parser(parser_cls, schema)
    edit_input = 'PUT 8.=8:\n+MODEL = "glm5.3-flash-nvfp4-mtp4"'
    xml = (
        "<tool_call>edit\n<arg_key>input</arg_key><arg_value>"
        + edit_input
        + "</arg_value><arg_key>path</arg_key><arg_value>"
        + raw
        + "</arg_value></tool_call>"
    )
    complete = parser.extract_tool_calls(xml, request).tool_calls[0].function.arguments
    assert json.loads(complete) == {"input": edit_input, "path": expected}
    current = ""
    emitted = ""
    for offset in range(0, len(xml), chunk_size):
        chunk = xml[offset : offset + chunk_size]
        previous = current
        current += chunk
        delta = parser.extract_tool_calls_streaming(
            previous, current, chunk, [], [], [], request
        )
        if delta is not None:
            for call in delta.tool_calls or []:
                if call.function:
                    emitted += call.function.arguments or ""
        assert complete.startswith(emitted), (current, emitted, complete)
    assert json.loads(emitted) == json.loads(complete)


@pytest.mark.parametrize(
    "parser_cls", [Glm4MoeModelToolParser, Glm47MoeModelToolParser]
)
def test_declared_string_keeps_incremental_delivery(parser_cls):
    parser, request = make_parser(parser_cls, {"type": "string"})
    start = "<tool_call>edit\n<arg_key>path</arg_key><arg_value>"
    first = start + "C:/Users/"
    delta = parser.extract_tool_calls_streaming("", first, first, [], [], [], request)
    assert delta is not None
    emitted = "".join(
        call.function.arguments or ""
        for call in delta.tool_calls or []
        if call.function
    )
    assert emitted == '{"path": "C:/Users/'


@pytest.mark.parametrize("chunk_size", [1, 3, 5, 17, 4096])
@pytest.mark.parametrize("union_key", ["anyOf", "oneOf"])
def test_parallel_glob_union_strings_are_valid_json(chunk_size, union_key):
    tokenizer = Mock()
    tokenizer.get_vocab.return_value = {"<tool_call>": 1, "</tool_call>": 2}
    schema = {
        "type": "object",
        "properties": {
            "i": {"type": "string"},
            "path": {"type": "string"},
            "pattern": {
                union_key: [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ]
            },
        },
    }
    tools = [
        ChatCompletionToolsParam(
            function=FunctionDefinition(name="glob", parameters=schema)
        )
    ]
    parser = Glm47MoeModelToolParser(tokenizer, tools=tools)
    request = ChatCompletionRequest(model="glm-test", messages=[], tools=tools)
    patterns = ["**/*glmm*", "{tool,work,tmp,c}/**/*{vllm,,glm}*"]
    xml = "".join(
        "<tool_call>glob<arg_key>i</arg_key><arg_value>Find files</arg_value>"
        "<arg_key>path</arg_key><arg_value>C:/Users/zhang</arg_value>"
        "<arg_key>pattern</arg_key><arg_value>" + value + "</arg_value></tool_call>"
        for value in patterns
    )
    complete = parser.extract_tool_calls(xml, request).tool_calls
    emitted = ["", ""]
    current = ""
    for offset in range(0, len(xml), chunk_size):
        chunk = xml[offset : offset + chunk_size]
        previous, current = current, current + chunk
        delta = parser.extract_tool_calls_streaming(
            previous, current, chunk, [], [], [], request
        )
        for call in delta.tool_calls or [] if delta else []:
            if call.function:
                emitted[call.index] += call.function.arguments or ""
        for i, value in enumerate(emitted):
            assert complete[i].function.arguments.startswith(value)
    assert [json.loads(value)["pattern"] for value in emitted] == patterns
