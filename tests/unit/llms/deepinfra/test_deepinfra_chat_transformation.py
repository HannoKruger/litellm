import asyncio
import copy
import json
import os
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add litellm to path
import litellm
from litellm.llms.deepinfra.chat.transformation import DEEPINFRA_MAX_OUTPUT_TOKENS


def test_deepseek_supported_openai_params(monkeypatch):
    """
    Test "reasoning_effort" is an openai param supported for the DeepSeek model on deepinfra
    """
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    # Ensure we're using the local model cost map
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")

    supported_openai_params = DeepInfraConfig().get_supported_openai_params(model="deepinfra/deepseek-ai/DeepSeek-V3.1")
    print(supported_openai_params)
    assert "reasoning_effort" in supported_openai_params


def test_deepinfra_tool_message_content_transformation():
    """
    Test that DeepInfra transforms tool message content from array to string.

    This fixes the issue where LibreChat sends tool messages with content as an array:
    {"role": "tool", "content": [{"type": "text", "text": "20"}]}

    DeepInfra requires content to be a string, so we transform it to:
    {"role": "tool", "content": "20"}

    Related to issue #13982
    """
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config = DeepInfraConfig()

    # Test case 1: Simple single text item in array (common case from LibreChat)
    messages_with_array_content = [
        {"role": "user", "content": "Calculate 10 + 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"input": "10 + 10"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "name": "calculator",
            "content": [{"type": "text", "text": "20"}],  # Array format from LibreChat
        },
    ]

    transformed_messages = config.transform_messages(
        messages=messages_with_array_content, model="deepinfra/Qwen/Qwen3-235B-A22B"
    )

    # Verify the tool message content was converted to string
    tool_message = transformed_messages[2]
    assert tool_message["role"] == "tool"
    assert isinstance(tool_message["content"], str)
    assert tool_message["content"] == "20"
    print(f"✓ Test case 1 passed: {tool_message['content']}")

    # Test case 2: Complex content array (multiple items)
    messages_with_complex_content = [
        {"role": "user", "content": "Test"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_456",
                    "type": "function",
                    "function": {"name": "test", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_456",
            "content": [
                {"type": "text", "text": "Result 1"},
                {"type": "text", "text": "Result 2"},
            ],
        },
    ]

    transformed_messages_complex = config.transform_messages(
        messages=messages_with_complex_content, model="deepinfra/Qwen/Qwen3-235B-A22B"
    )

    tool_message_complex = transformed_messages_complex[2]
    assert tool_message_complex["role"] == "tool"
    assert isinstance(tool_message_complex["content"], str)
    # For complex content, it should be JSON stringified
    parsed_content = json.loads(tool_message_complex["content"])
    assert len(parsed_content) == 2
    assert parsed_content[0]["text"] == "Result 1"
    print(f"✓ Test case 2 passed: {tool_message_complex['content']}")

    # Test case 3: Tool message with string content (should remain unchanged)
    messages_with_string_content = [
        {"role": "user", "content": "Test"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_789",
                    "type": "function",
                    "function": {"name": "test", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_789",
            "content": "Simple string result",  # Already a string
        },
    ]

    transformed_messages_string = config.transform_messages(
        messages=messages_with_string_content, model="deepinfra/Qwen/Qwen3-235B-A22B"
    )

    tool_message_string = transformed_messages_string[2]
    assert tool_message_string["role"] == "tool"
    assert isinstance(tool_message_string["content"], str)
    assert tool_message_string["content"] == "Simple string result"
    print(f"✓ Test case 3 passed: {tool_message_string['content']}")

    print("\n✅ All DeepInfra tool message transformation tests passed!")


@pytest.mark.asyncio
async def test_deepinfra_tool_message_content_transformation_async():
    """
    Test that DeepInfra transforms tool message content from array to string in async mode.

    This ensures the async path works correctly when is_async=True.

    Related to issue #13982
    """
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config = DeepInfraConfig()

    # Test async transformation with tool message containing array content
    messages_with_array_content = [
        {"role": "user", "content": "Calculate 10 + 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"input": "10 + 10"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "name": "calculator",
            "content": [{"type": "text", "text": "20"}],  # Array format from LibreChat
        },
    ]

    # Call with is_async=True
    transformed_messages = await config.transform_messages(
        messages=messages_with_array_content,
        model="deepinfra/Qwen/Qwen3-235B-A22B",
        is_async=True,
    )

    # Verify the tool message content was converted to string
    tool_message = transformed_messages[2]
    assert tool_message["role"] == "tool"
    assert isinstance(tool_message["content"], str)
    assert tool_message["content"] == "20"
    print(f"✓ Async test passed: {tool_message['content']}")

    print("\n✅ DeepInfra async tool message transformation test passed!")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_deepinfra_request_stringifies_tool_content_without_touching_the_callers_message(is_async: bool) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config: Final = DeepInfraConfig()
    messages: Final = [
        {"role": "user", "content": "Calculate 10 + 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "20"}]},
    ]
    messages_before: Final = copy.deepcopy(messages)
    request_kwargs: Final = {
        "model": "deepseek-ai/DeepSeek-V3.2",
        "messages": messages,
        "optional_params": {},
        "litellm_params": {},
        "headers": {},
    }

    body: Final = (
        await config.async_transform_request(**request_kwargs)
        if is_async
        else config.transform_request(**request_kwargs)
    )

    assert body["messages"][2]["content"] == "20"
    assert messages == messages_before


@pytest.mark.parametrize(
    "model",
    (
        "deepseek-ai/DeepSeek-V4-Pro",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "moonshotai/Kimi-K3",
    ),
)
def test_deepinfra_reasoning_models_support_and_forward_reasoning_effort(
    model: str, local_model_cost_map: None
) -> None:
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    config: Final = DeepInfraConfig()
    assert litellm.supports_reasoning(model=model, custom_llm_provider="deepinfra") is True
    assert "reasoning_effort" in config.get_supported_openai_params(model=model)
    mapped: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "low"},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert mapped == {"reasoning_effort": "low", "max_tokens": DEEPINFRA_MAX_OUTPUT_TOKENS}


MODELS_PAYLOAD = {
    "object": "list",
    "data": [
        {"id": "Qwen/Qwen3.8-27B", "object": "model", "owned_by": "deepinfra"},
        {"id": "moonshotai/Kimi-K2-Instruct", "object": "model", "owned_by": "deepinfra"},
        {"object": "model", "owned_by": "deepinfra"},
    ],
}


class _FakeResponse:
    def __init__(self, json_data, status_code=200, text=""):
        self._json = json_data
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("error", request=httpx.Request("GET", "https://x"), response=None)

    def json(self):
        return self._json


class _RecordingClient:
    def __init__(self, response):
        self._response = response
        self.requests = []

    def get(self, url, headers=None, **kwargs):
        self.requests.append((url, headers))
        return self._response


def test_get_models_returns_live_provider_catalogue_namespaced():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    client = _RecordingClient(_FakeResponse(MODELS_PAYLOAD))

    models = DeepInfraConfig().get_models(api_key="sk-test", client=client)

    assert models == ["deepinfra/Qwen/Qwen3.8-27B", "deepinfra/moonshotai/Kimi-K2-Instruct"]


def test_get_models_queries_openai_compatible_endpoint_with_bearer_key():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    client = _RecordingClient(_FakeResponse(MODELS_PAYLOAD))

    DeepInfraConfig().get_models(api_key="sk-test", client=client)

    assert client.requests == [("https://api.deepinfra.com/v1/openai/models", {"Authorization": "Bearer sk-test"})]


def test_get_models_honours_custom_api_base():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    client = _RecordingClient(_FakeResponse(MODELS_PAYLOAD))

    DeepInfraConfig().get_models(api_key="sk-test", api_base="https://proxy.internal/v1/openai/", client=client)

    assert client.requests[0][0] == "https://proxy.internal/v1/openai/models"


def test_get_models_raises_on_http_error_instead_of_returning_a_list():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    client = _RecordingClient(_FakeResponse(None, status_code=503, text="upstream down"))

    with pytest.raises(Exception, match="503"):
        DeepInfraConfig().get_models(api_key="sk-test", client=client)


def test_get_valid_models_uses_provider_api_not_static_cost_map(monkeypatch):
    from litellm.utils import _model_cache, get_valid_models

    monkeypatch.setattr(litellm, "module_level_client", _RecordingClient(_FakeResponse(MODELS_PAYLOAD)))
    _model_cache.flush_cache()

    models = get_valid_models(check_provider_endpoint=True, custom_llm_provider="deepinfra", api_key="sk-test")

    assert "deepinfra/Qwen/Qwen3.8-27B" in models
    assert "deepinfra/Qwen/Qwen3-32B" not in models


class _SequenceClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []

    def get(self, url, headers=None, **kwargs):
        self.requests.append((url, headers))
        return self._responses.pop(0)


def test_get_models_retries_unauthenticated_when_the_key_is_rejected():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    client = _SequenceClient([_FakeResponse(None, status_code=401, text="unauthorized"), _FakeResponse(MODELS_PAYLOAD)])

    models = DeepInfraConfig().get_models(api_key="sk-stale", client=client)

    assert models == ["deepinfra/Qwen/Qwen3.8-27B", "deepinfra/moonshotai/Kimi-K2-Instruct"]
    assert [headers for _, headers in client.requests] == [{"Authorization": "Bearer sk-stale"}, None]


def test_get_models_still_raises_on_non_auth_errors():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig

    client = _SequenceClient([_FakeResponse(None, status_code=503, text="upstream down")])

    with pytest.raises(Exception, match="503"):
        DeepInfraConfig().get_models(api_key="sk-test", client=client)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ({}, DEEPINFRA_MAX_OUTPUT_TOKENS),
        ({"max_tokens": DEEPINFRA_MAX_OUTPUT_TOKENS * 2}, DEEPINFRA_MAX_OUTPUT_TOKENS),
        ({"max_completion_tokens": DEEPINFRA_MAX_OUTPUT_TOKENS + 1}, DEEPINFRA_MAX_OUTPUT_TOKENS),
        ({"max_tokens": 500}, 500),
        ({"max_completion_tokens": 700}, 700),
    ],
)
def test_deepinfra_output_is_capped_so_runaway_generations_cannot_outlive_the_request(requested, expected):
    optional_params = litellm.utils.get_optional_params(
        model="deepseek-ai/DeepSeek-V4-Flash-0731",
        custom_llm_provider="deepinfra",
        **requested,
    )

    assert optional_params["max_tokens"] == expected
    assert "max_completion_tokens" not in optional_params


def test_provider_config_manager_resolves_deepinfra_model_info_for_live_listing():
    from litellm.llms.deepinfra.chat.transformation import DeepInfraConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    model_info = ProviderConfigManager.get_provider_model_info(model=None, provider=LlmProviders.DEEPINFRA)

    assert isinstance(model_info, DeepInfraConfig)
