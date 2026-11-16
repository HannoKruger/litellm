import json
from collections.abc import Coroutine, Mapping
from typing import Final, Literal, cast, overload

import httpx
from pydantic import BaseModel

import litellm
from litellm.constants import MIN_NON_ZERO_TEMPERATURE
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues

DEEPINFRA_DEFAULT_API_BASE: Final = "https://api.deepinfra.com/v1/openai"
# Uncapped, a looping model runs to 384,000 tokens (over an hour) past the request timeout, and DeepInfra bills
# the abandoned attempt that LiteLLM never logs. 16k tokens took 228 s in testing; 32k took up to ~600 s.
DEEPINFRA_MAX_OUTPUT_TOKENS: Final = 16_384


def _capped_max_tokens(requested: object) -> int:
    if isinstance(requested, int):
        return min(requested, DEEPINFRA_MAX_OUTPUT_TOKENS)
    return DEEPINFRA_MAX_OUTPUT_TOKENS


class _DeepInfraModelEntry(BaseModel):
    id: str | None = None


class _DeepInfraModelList(BaseModel):
    data: tuple[_DeepInfraModelEntry, ...] = ()


class DeepInfraConfig(OpenAIGPTConfig):
    """
    Reference: https://deepinfra.com/docs/advanced/openai_api

    The class `DeepInfra` provides configuration for the DeepInfra's Chat Completions API interface. Below are the parameters:
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "deepinfra"

    frequency_penalty: int | None = None
    function_call: str | dict | None = None
    functions: list | None = None
    logit_bias: dict | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: int | None = None
    stop: str | list | None = None
    temperature: int | None = None
    top_p: int | None = None
    response_format: dict | None = None
    tools: list | None = None
    tool_choice: str | dict | None = None

    def __init__(
        self,
        frequency_penalty: int | None = None,
        function_call: str | dict | None = None,
        functions: list | None = None,
        logit_bias: dict | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        presence_penalty: int | None = None,
        stop: str | list | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        response_format: dict | None = None,
        tools: list | None = None,
        tool_choice: str | dict | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str):
        supported_openai_params: Final = [
            "stream",
            "frequency_penalty",
            "function_call",
            "functions",
            "logit_bias",
            "max_tokens",
            "max_completion_tokens",
            "n",
            "presence_penalty",
            "stop",
            "temperature",
            "top_p",
            "response_format",
            "tools",
            "tool_choice",
        ]

        if litellm.supports_reasoning(
            model=model,
            custom_llm_provider=self.custom_llm_provider,
        ):
            supported_openai_params.append("reasoning_effort")
        return supported_openai_params

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        supported_openai_params: Final = self.get_supported_openai_params(model=model)
        for param, value in non_default_params.items():
            if (
                param == "temperature" and value == 0 and model == "mistralai/Mistral-7B-Instruct-v0.1"
            ):  # this model does no support temperature == 0
                value = MIN_NON_ZERO_TEMPERATURE  # close to 0
            if param == "tool_choice":
                if value != "auto" and value != "none":  # https://deepinfra.com/docs/advanced/function_calling
                    ## UNSUPPORTED TOOL CHOICE VALUE
                    if litellm.drop_params is True or drop_params is True:
                        value = None
                    else:
                        raise litellm.utils.UnsupportedParamsError(
                            message=f"Deepinfra doesn't support tool_choice={value}. To drop unsupported openai params from the call, set `litellm.drop_params = True`",
                            status_code=400,
                        )
            elif param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param in supported_openai_params:
                if value is not None:
                    optional_params[param] = value
        optional_params["max_tokens"] = _capped_max_tokens(
            cast(Mapping[str, object], optional_params).get("max_tokens")
        )
        return optional_params

    def _transform_tool_message_content(self, messages: list[AllMessageValues]) -> list[AllMessageValues]:
        """
        Transform tool message content from array to string format for DeepInfra compatibility.

        DeepInfra requires tool message content to be a string, not an array.
        This method converts tool message content from array format to string format.

        Example transformation:
        - Input:  {"role": "tool", "content": [{"type": "text", "text": "20"}]}
        - Output: {"role": "tool", "content": "20"}

        Or if content is complex:
        - Input:  {"role": "tool", "content": [{"type": "text", "text": "result"}]}
        - Output: {"role": "tool", "content": "[{\"type\": \"text\", \"text\": \"result\"}]"}
        """
        copied_messages: Final = [message.copy() for message in messages]
        for message in copied_messages:
            if message.get("role") == "tool":
                content = message.get("content")

                # If content is a list/array, convert it to string
                if isinstance(content, list):
                    # Check if it's a simple single text item
                    if (
                        len(content) == 1
                        and isinstance(content[0], dict)
                        and content[0].get("type") == "text"
                        and "text" in content[0]
                    ):
                        # Extract just the text value for simple cases
                        message["content"] = content[0]["text"]
                    else:
                        # For complex content, serialize the entire array as JSON string
                        message["content"] = json.dumps(content)

        return copied_messages

    @overload
    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...

    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: bool = False
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        """
        Transform messages for DeepInfra compatibility.
        Handles both sync and async transformations.
        """
        if is_async:
            # For async case, create an async function that awaits parent and applies our transformation
            async def _async_transform():
                # Call parent with is_async=True (literal) for async case
                parent_result: Final = super(DeepInfraConfig, self)._transform_messages(
                    messages=messages, model=model, is_async=cast(Literal[True], True)
                )
                transformed_messages: Final = await parent_result
                return self._transform_tool_message_content(transformed_messages)

            return _async_transform()
        else:
            # Call parent with is_async=False (literal) for sync case
            parent_result: Final = super()._transform_messages(
                messages=messages, model=model, is_async=cast(Literal[False], False)
            )
            # For sync case, parent_result is already the transformed messages
            return self._transform_tool_message_content(parent_result)

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        # deepinfra is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.endpoints.anyscale.com/v1
        api_base = api_base or get_secret_str("DEEPINFRA_API_BASE") or DEEPINFRA_DEFAULT_API_BASE
        dynamic_api_key: Final = api_key or get_secret_str("DEEPINFRA_API_KEY")
        return api_base, dynamic_api_key

    def get_models(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        client: HTTPHandler | None = None,
    ) -> list[str]:  # mutable-ok: BaseLLMModelInfo.get_models fixes this return type
        resolved_base, resolved_key = self._get_openai_compatible_provider_info(api_base, api_key)
        base: Final = (resolved_base or DEEPINFRA_DEFAULT_API_BASE).rstrip("/")
        http: Final = client or litellm.module_level_client
        url: Final = f"{base}/models"
        auth: Final = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else None  # mutable-ok: httpx arg
        attempt: Final = http.get(url=url, headers=auth)  # pyright: ignore[reportUnknownMemberType]  # HTTPHandler.get takes bare dict params
        response: Final = (
            http.get(url=url, headers=None)  # pyright: ignore[reportUnknownMemberType]  # HTTPHandler.get takes bare dict params
            if auth is not None and attempt.status_code in (401, 403)
            else attempt
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            raise Exception(
                f"Failed to fetch models from DeepInfra. Status code: {response.status_code}, Response: {response.text}"
            )

        listing: Final = _DeepInfraModelList.model_validate(response.json())
        return [f"deepinfra/{entry.id}" for entry in listing.data if entry.id]  # mutable-ok: list[str] contract

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)
