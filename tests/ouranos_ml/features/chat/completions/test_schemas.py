import pytest

from ouranos_ml.features.chat.completions.schemas import (
    ChatCompletionChunkResponse,
    ChatCompletionRole,
    ChatCompletionsRequest,
    ChunkDelta,
    ChunkToolCall,
    JSONSchemaConfig,
    RequestMessage,
    ResponseFormatJSONObject,
    ResponseFormatJSONSchema,
    ResponseFormatText,
    StreamOptions,
    TextContentPart,
    Usage,
)
from pydantic import ValidationError
from tests.ouranos_ml.shared.factories.chat_factories import make_image_part, make_json_schema_response_format


def test_request_message_serialization_when_populated_should_use_camel_case():
    # Arrange
    message = RequestMessage(role=ChatCompletionRole.USER, content="Hello")

    # Act
    data = message.model_dump(by_alias=True)

    # Assert
    assert data == {"role": "user", "content": "Hello", "tool_calls": None, "tool_call_id": None}


def test_request_message_deserialization_when_camel_case_input_should_populate():
    # Arrange
    input_data = {"role": "user", "content": "Hello"}

    # Act
    message = RequestMessage.model_validate(input_data)

    # Assert
    assert message.role == ChatCompletionRole.USER
    assert message.content == "Hello"


def test_request_message_when_role_is_system_should_serialize_as_system():
    # Arrange
    message = RequestMessage(role=ChatCompletionRole.SYSTEM, content="You are helpful")

    # Act
    data = message.model_dump(by_alias=True)

    # Assert
    assert data["role"] == "system"


def test_chat_completions_request_when_messages_missing_should_raise_validation_error():
    # Arrange
    input_data = {"model": "test-model"}

    # Act
    with pytest.raises(ValueError):
        ChatCompletionsRequest.model_validate(input_data)


def test_chat_completions_request_when_messages_empty_should_raise_validation_error():
    # Arrange
    input_data = {"model": "test-model", "messages": []}

    # Act & Assert
    with pytest.raises(ValidationError, match="messages"):
        ChatCompletionsRequest.model_validate(input_data)


def test_chat_completions_request_when_optional_fields_omitted_should_use_defaults():
    # Arrange
    input_data = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    # Act
    request = ChatCompletionsRequest.model_validate(input_data)

    # Assert
    assert request.temperature is None
    assert request.top_p is None
    assert request.presence_penalty is None
    assert request.frequency_penalty is None
    assert request.stream is False
    assert request.max_completion_tokens is None


def test_chat_completions_request_when_stream_options_provided_should_serialize():
    # Arrange
    request = ChatCompletionsRequest(
        model="test-model",
        messages=[RequestMessage(role=ChatCompletionRole.USER, content="Hi")],
        stream=True,
        stream_options=StreamOptions(include_usage=True),
    )

    # Act
    data = request.model_dump(by_alias=True)

    # Assert
    assert data["stream_options"] == {"include_usage": True}


def test_stream_options_when_default_should_have_include_usage_false():
    # Arrange
    options = StreamOptions()

    # Act
    data = options.model_dump(by_alias=True)

    # Assert
    assert data["include_usage"] is False


def test_usage_when_created_should_serialize_all_token_counts():
    # Arrange
    usage = Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8)

    # Act
    data = usage.model_dump(by_alias=True)

    # Assert
    assert data == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}


def test_chat_completions_request_when_response_format_omitted_should_default_to_none():
    # Arrange
    input_data = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    # Act
    request = ChatCompletionsRequest.model_validate(input_data)

    # Assert
    assert request.response_format is None


def test_chat_completions_request_when_response_format_json_schema_should_parse():
    # Arrange
    input_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "test_schema",
                "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
                "strict": True,
            },
        },
    }

    # Act
    request = ChatCompletionsRequest.model_validate(input_data)

    # Assert
    assert isinstance(request.response_format, ResponseFormatJSONSchema)
    assert request.response_format.type == "json_schema"
    assert request.response_format.json_schema.name == "test_schema"
    assert request.response_format.json_schema.strict is True


def test_chat_completions_request_when_response_format_camel_case_should_parse():
    # Arrange
    input_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "responseFormat": {
            "type": "json_schema",
            "jsonSchema": {
                "name": "test_schema",
                "description": "A test schema",
                "schema": {"type": "object"},
                "strict": True,
            },
        },
    }

    # Act
    request = ChatCompletionsRequest.model_validate(input_data)

    # Assert
    assert isinstance(request.response_format, ResponseFormatJSONSchema)
    assert request.response_format.json_schema.description == "A test schema"


def test_chat_completions_request_when_response_format_text_should_parse():
    # Arrange
    input_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "response_format": {"type": "text"},
    }

    # Act
    request = ChatCompletionsRequest.model_validate(input_data)

    # Assert
    assert isinstance(request.response_format, ResponseFormatText)
    assert request.response_format.type == "text"


def test_chat_completions_request_when_response_format_json_object_should_parse():
    # Arrange
    input_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "response_format": {"type": "json_object"},
    }

    # Act
    request = ChatCompletionsRequest.model_validate(input_data)

    # Assert
    assert isinstance(request.response_format, ResponseFormatJSONObject)
    assert request.response_format.type == "json_object"


def test_chat_completions_request_when_invalid_response_format_type_should_raise_validation_error():
    # Arrange
    input_data = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "response_format": {"type": "yaml"},
    }

    # Act
    with pytest.raises(ValueError):
        ChatCompletionsRequest.model_validate(input_data)


def test_response_format_json_schema_when_serialized_should_match_openai_wire_format():
    # Arrange
    response_format = make_json_schema_response_format(name="test_schema")

    # Act
    data = response_format.model_dump(exclude_none=True, by_alias=True)

    # Assert
    assert data == {
        "type": "json_schema",
        "json_schema": {
            "name": "test_schema",
            "description": "A test JSON schema",
            "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
            "strict": True,
        },
    }


def test_chat_completions_request_when_response_format_provided_should_serialize_openai_wire_format():
    # Arrange
    request = ChatCompletionsRequest(
        model="test-model",
        messages=[RequestMessage(role=ChatCompletionRole.USER, content="Hi")],
        response_format=make_json_schema_response_format(name="test_schema"),
    )

    # Act
    data = request.model_dump(by_alias=True)

    # Assert
    assert data["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "test_schema",
            "description": "A test JSON schema",
            "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
            "strict": True,
        },
    }


def test_response_format_json_object_when_serialized_should_emit_type_only():
    # Arrange
    response_format = ResponseFormatJSONObject(type="json_object")

    # Act
    data = response_format.model_dump(exclude_none=True, by_alias=True)

    # Assert
    assert data == {"type": "json_object"}


def test_response_format_text_when_serialized_should_emit_type_only():
    # Arrange
    response_format = ResponseFormatText()

    # Act
    data = response_format.model_dump(exclude_none=True, by_alias=True)

    # Assert
    assert data == {"type": "text"}


def test_json_schema_config_when_optional_fields_omitted_should_use_defaults():
    # Arrange
    config = JSONSchemaConfig(name="test_schema")

    # Act
    data = config.model_dump(by_alias=True)

    # Assert
    assert data == {"name": "test_schema", "description": None, "schema": None, "strict": None}


def test_json_schema_config_when_nested_schema_dict_should_preserve_verbatim():
    # Arrange
    nested = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}
    config = JSONSchemaConfig(name="test_schema", schema=nested, strict=True)

    # Act
    data = config.model_dump(by_alias=True)

    # Assert
    assert data["schema"] == nested
    assert data["strict"] is True


def test_chunk_response_when_no_usage_should_serialize_with_null_usage():
    # Arrange
    response = ChatCompletionChunkResponse(
        id="chatcmpl-001",
        created=1700000000,
        model="test-model",
        system_fingerprint="fp_abc",
        choices=[],
        usage=None,
    )

    # Act
    data = response.model_dump(by_alias=True)

    # Assert
    assert data["usage"] is None


def test_request_message_when_assistant_has_tool_calls_and_no_content_should_validate():
    # Arrange
    data = {
        "role": "assistant",
        "toolCalls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    }

    # Act
    message = RequestMessage.model_validate(data)

    # Assert
    assert message.content is None
    assert message.tool_calls is not None
    assert message.tool_calls[0].function.name == "f"


def test_request_message_when_tool_role_has_tool_call_id_should_validate():
    # Act
    message = RequestMessage.model_validate({"role": "tool", "content": "18C", "tool_call_id": "call_1"})

    # Assert
    assert message.role == ChatCompletionRole.TOOL
    assert message.tool_call_id == "call_1"


@pytest.mark.parametrize(
    "data",
    [
        {"role": "tool", "content": "18C"},
        {"role": "user", "content": "Hi", "tool_call_id": "call_1"},
        {"role": "user", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "user"},
        {"role": "assistant"},
    ],
)
def test_request_message_when_role_fields_inconsistent_should_raise_validation_error(data):
    # Act & Assert
    with pytest.raises(ValidationError):
        RequestMessage.model_validate(data)


@pytest.mark.parametrize("tool_choice", ["none", "auto", "required", {"type": "function", "function": {"name": "f"}}])
def test_chat_completions_request_when_tool_choice_valid_should_validate(tool_choice):
    # Arrange
    data = {"model": "m", "messages": [{"role": "user", "content": "Hi"}], "toolChoice": tool_choice}

    # Act
    request = ChatCompletionsRequest.model_validate(data)

    # Assert
    assert request.tool_choice is not None


def test_chat_completions_request_when_tool_choice_unknown_should_raise_validation_error():
    # Arrange
    data = {"model": "m", "messages": [{"role": "user", "content": "Hi"}], "tool_choice": "sometimes"}

    # Act & Assert
    with pytest.raises(ValidationError):
        ChatCompletionsRequest.model_validate(data)


def test_chunk_delta_when_tool_call_piece_has_unset_fields_should_omit_them():
    # Arrange
    piece = ChunkToolCall.model_validate({"index": 0, "function": {"arguments": "}"}})
    delta = ChunkDelta(content=None, tool_calls=[piece])

    # Act
    data = delta.model_dump(by_alias=True)

    # Assert
    assert data["tool_calls"] == [{"index": 0, "function": {"arguments": "}"}}]


def test_request_message_when_role_is_developer_should_validate():
    # Act
    message = RequestMessage.model_validate({"role": "developer", "content": "Answer briefly."})

    # Assert
    assert message.role == ChatCompletionRole.DEVELOPER


@pytest.mark.parametrize("image_key", ["image_url", "imageUrl"])
def test_request_message_when_user_content_has_text_and_image_parts_should_validate(image_key: str):
    # Arrange
    data = {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", image_key: {"url": "https://example.com/cat.png", "detail": "low"}},
        ],
    }

    # Act
    message = RequestMessage.model_validate(data)

    # Assert
    assert message.content == [
        TextContentPart(text="What is in this image?"),
        make_image_part(url="https://example.com/cat.png", detail="low"),
    ]


@pytest.mark.parametrize("role", ["system", "developer", "assistant"])
def test_request_message_when_other_role_has_text_parts_should_validate(role: str):
    # Act
    message = RequestMessage.model_validate({"role": role, "content": [{"type": "text", "text": "Hi"}]})

    # Assert
    assert message.content == [TextContentPart(text="Hi")]


@pytest.mark.parametrize("role", ["system", "developer", "assistant"])
def test_request_message_when_other_role_has_image_part_should_raise_validation_error(role: str):
    # Arrange
    data = {"role": role, "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]}

    # Act & Assert
    with pytest.raises(ValidationError, match="Only user messages can have 'image_url' content parts"):
        RequestMessage.model_validate(data)


def test_request_message_when_content_part_type_unknown_should_raise_validation_error():
    # Arrange
    data = {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}

    # Act & Assert
    with pytest.raises(ValidationError):
        RequestMessage.model_validate(data)
