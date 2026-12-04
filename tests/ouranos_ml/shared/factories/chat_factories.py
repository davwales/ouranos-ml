"""Factory functions for creating chat completion test data."""

from typing import Literal
from unittest.mock import MagicMock

from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_chunk import (
    Choice as OpenAIChunkChoice,
)
from openai.types.completion_usage import CompletionUsage

from ouranos_ml.features.chat.completions.schemas import (
    ChatCompletionRole,
    ChatCompletionsRequest,
    ChatCompletionsResponse,
    Choice,
    ChoiceMessage,
    ContentPart,
    FunctionDefinition,
    FunctionTool,
    ImageContentPart,
    ImageUrl,
    JSONSchemaConfig,
    RequestMessage,
    ResponseFormat,
    ResponseFormatJSONSchema,
    ToolCall,
    ToolCallFunction,
    Usage,
)


def make_request_message(
    *,
    role: ChatCompletionRole = ChatCompletionRole.USER,
    content: str | list[ContentPart] = "Hello, world",
) -> RequestMessage:
    """Create a RequestMessage with sensible defaults."""
    return RequestMessage(role=role, content=content)


def make_image_part(
    *,
    url: str = "data:image/png;base64,iVBORw0KGgo=",
    detail: Literal["auto", "low", "high"] | None = None,
) -> ImageContentPart:
    """Create an image content part with sensible defaults."""
    return ImageContentPart(type="image_url", image_url=ImageUrl(url=url, detail=detail))


def make_tool_call(
    *,
    call_id: str = "call_1",
    name: str = "get_weather",
    arguments: str = '{"city":"Paris"}',
) -> ToolCall:
    """Create a ToolCall with sensible defaults."""
    return ToolCall(id=call_id, function=ToolCallFunction(name=name, arguments=arguments))


def make_function_tool(
    *,
    name: str = "get_weather",
    description: str | None = "Get the current weather for a city.",
    parameters: dict | None = None,
) -> FunctionTool:
    """Create a FunctionTool with sensible defaults."""
    if parameters is None:
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    return FunctionTool(function=FunctionDefinition(name=name, description=description, parameters=parameters))


def make_delta_tool_call(
    *,
    index: int = 0,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> ChoiceDeltaToolCall:
    """Create one streamed tool call piece using real openai library types."""
    return ChoiceDeltaToolCall(
        index=index,
        id=call_id,
        type="function" if call_id is not None else None,
        function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
    )


def make_json_schema_response_format(
    *,
    name: str = "test_schema",
    description: str | None = "A test JSON schema",
    schema: dict | None = None,
    strict: bool | None = True,
) -> ResponseFormatJSONSchema:
    """Create a json_schema response format with sensible defaults."""
    if schema is None:
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    return ResponseFormatJSONSchema(
        type="json_schema",
        json_schema=JSONSchemaConfig(name=name, description=description, schema=schema, strict=strict),
    )


def make_chat_request(
    *,
    model: str = "test-model",
    messages: list[RequestMessage] | None = None,
    stream: bool = False,
    temperature: float | None = None,
    max_completion_tokens: int | None = None,
    response_format: ResponseFormat | None = None,
    tools: list[FunctionTool] | None = None,
) -> ChatCompletionsRequest:
    """Create a ChatCompletionsRequest with sensible defaults."""
    return ChatCompletionsRequest(
        model=model,
        messages=messages if messages is not None else [make_request_message()],
        stream=stream,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        response_format=response_format,
        tools=tools,
    )


def make_chunk(
    *,
    chunk_id: str = "chatcmpl-001",
    model: str = "test-model",
    created: int = 1700000000,
    delta_content: str | None = "Hello",
    delta_reasoning_content: str | None = None,
    delta_tool_calls: list[ChoiceDeltaToolCall] | None = None,
    finish_reason: str | None = None,
    system_fingerprint: str | None = "fp_abc123",
    usage: object | None = None,
) -> ChatCompletionChunk:
    """Create a synthetic ChatCompletionChunk using real openai library types.

    ``delta_reasoning_content`` is set as an extra field on the delta, as the SDK parses llama.cpp's
    ``reasoning_content``; it is left out entirely when ``None``.
    """
    extra = {} if delta_reasoning_content is None else {"reasoning_content": delta_reasoning_content}
    choice = OpenAIChunkChoice(
        index=0,
        delta=ChoiceDelta(content=delta_content, tool_calls=delta_tool_calls, **extra),
        finish_reason=finish_reason,
    )

    chunk_usage = None
    if usage is not None:
        if isinstance(usage, MagicMock):
            chunk_usage = CompletionUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
        else:
            chunk_usage = usage

    return ChatCompletionChunk(
        id=chunk_id,
        model=model,
        created=created,
        choices=[choice],
        system_fingerprint=system_fingerprint,
        usage=chunk_usage,
        object="chat.completion.chunk",
    )


def make_usage_only_chunk(
    *,
    chunk_id: str = "chatcmpl-001",
    model: str = "test-model",
    created: int = 1700000000,
    system_fingerprint: str | None = "fp_abc123",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    total_tokens: int = 15,
) -> ChatCompletionChunk:
    """Create a synthetic usage-only ChatCompletionChunk with no choices.

    Matches the final chunk OpenAI emits when stream_options.include_usage is
    set: it carries token usage but no choices.
    """
    return ChatCompletionChunk(
        id=chunk_id,
        model=model,
        created=created,
        choices=[],
        system_fingerprint=system_fingerprint,
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        object="chat.completion.chunk",
    )


def make_chat_response(
    *,
    response_id: str = "chatcmpl-001",
    model: str = "test-model",
    created: int = 1700000000,
    content: str = "Hello, world",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    total_tokens: int = 15,
    system_fingerprint: str | None = "fp_abc123",
) -> ChatCompletionsResponse:
    """Create a ChatCompletionsResponse with sensible defaults."""
    return ChatCompletionsResponse(
        id=response_id,
        object="chat.completion",
        created=created,
        model=model,
        choices=[
            Choice(
                finish_reason=finish_reason,
                index=0,
                message=ChoiceMessage(
                    role=ChatCompletionRole.ASSISTANT,
                    content=content,
                ),
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        system_fingerprint=system_fingerprint,
    )
