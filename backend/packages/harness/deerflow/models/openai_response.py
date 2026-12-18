"""OpenAI-compatible adapters that preserve structured response failures."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from deerflow.models.response_errors import STREAM_TRUNCATED_METADATA_KEY, EmptyModelResponseError


class OpenAIEmptyChoicesMixin:
    """Raise a typed error before LangChain indexes an empty choices list."""

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
        if isinstance(choices, (list, tuple)) and not choices:
            raise EmptyModelResponseError("Model returned an HTTP-success response with an empty choices list")
        return super()._create_chat_result(response, generation_info=generation_info)


class _StreamEndTracker:
    """Track whether a streamed reply carried tool calls and whether it finished."""

    def __init__(self) -> None:
        self.saw_tool_call = False
        self.saw_finish_reason = False

    def observe(self, chunk: ChatGenerationChunk) -> None:
        message = chunk.message
        if getattr(message, "tool_call_chunks", None):
            self.saw_tool_call = True
        for metadata in (chunk.generation_info, getattr(message, "response_metadata", None)):
            if not isinstance(metadata, dict):
                continue
            # Chat Completions ends a reply with ``finish_reason``; the Responses
            # API ends it with a terminal event (``response.completed`` /
            # ``response.incomplete``) that LangChain surfaces as ``status``.
            if metadata.get("finish_reason") or metadata.get("status"):
                self.saw_finish_reason = True

    def marker(self) -> ChatGenerationChunk | None:
        if not self.saw_tool_call or self.saw_finish_reason:
            return None
        return ChatGenerationChunk(message=AIMessageChunk(content="", response_metadata={STREAM_TRUNCATED_METADATA_KEY: True}))


class OpenAIStreamTruncationMixin:
    """Mark a streamed reply that ended mid tool call.

    OpenAI-compatible streams close a reply with a chunk that carries
    ``finish_reason`` (Chat Completions) or with a terminal ``response.*`` event
    (Responses API). If the body ends without either (dropped connection, proxy
    timeout, provider crash), the SDK ends iteration silently and LangChain
    completes the partial tool-call JSON while merging the chunks, so the
    truncated call looks complete once it reaches graph state. The marker is
    added here, where the stream is consumed, and
    ``ModelLengthFinishReasonMiddleware`` then drops the tool calls instead of
    running them with partial arguments. See bytedance/deer-flow#8900.
    """

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        tracker = _StreamEndTracker()
        for chunk in super()._stream(*args, **kwargs):
            tracker.observe(chunk)
            yield chunk
        if (marker := tracker.marker()) is not None:
            yield marker

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        tracker = _StreamEndTracker()
        async for chunk in super()._astream(*args, **kwargs):
            tracker.observe(chunk)
            yield chunk
        if (marker := tracker.marker()) is not None:
            yield marker


_UNSUPPORTED_OPENAI_TOP_LEVEL_SCHEMA_KEYS = ("oneOf", "anyOf", "allOf", "enum", "const", "not")


def _sanitize_openai_parameters(parameters: Any) -> Any:
    """Strip root-level schema keywords rejected by OpenAI-compatible providers.

    Providers reject a tool parameter schema with ``oneOf`` / ``anyOf`` /
    ``allOf`` / ``enum`` / ``const`` / ``not`` at the top level (HTTP 400,
    ``invalid_function_parameters``), while nested property schemas stay.
    Copies are returned so caller-owned tool dicts remain untouched.
    """
    if not isinstance(parameters, Mapping):
        return parameters
    if parameters.get("type") != "object" and "properties" not in parameters:
        return parameters
    if not any(key in parameters for key in _UNSUPPORTED_OPENAI_TOP_LEVEL_SCHEMA_KEYS):
        return parameters
    return {key: value for key, value in parameters.items() if key not in _UNSUPPORTED_OPENAI_TOP_LEVEL_SCHEMA_KEYS}


def _sanitize_openai_tool(tool: Any) -> Any:
    if not isinstance(tool, Mapping):
        return tool
    function = tool.get("function")
    if isinstance(function, Mapping) and "parameters" in function:
        parameters = _sanitize_openai_parameters(function["parameters"])
        if parameters is function["parameters"]:
            return tool
        return {**tool, "function": {**function, "parameters": parameters}}
    if "parameters" in tool:
        parameters = _sanitize_openai_parameters(tool["parameters"])
        if parameters is tool["parameters"]:
            return tool
        return {**tool, "parameters": parameters}
    return tool


def _sanitize_openai_tools(tools: list[Any]) -> list[Any]:
    changed = False
    sanitized: list[Any] = []
    for tool in tools:
        cleaned = _sanitize_openai_tool(tool)
        if cleaned is not tool:
            changed = True
        sanitized.append(cleaned)
    return sanitized if changed else tools


class GuardedChatOpenAI(OpenAIEmptyChoicesMixin, OpenAIStreamTruncationMixin, ChatOpenAI):
    """ChatOpenAI with typed handling for empty choices, truncated tool-call streams and tool schemas."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        binding = super().bind_tools(tools, **kwargs)
        bound_tools = binding.kwargs.get("tools")
        if isinstance(bound_tools, list):
            sanitized = _sanitize_openai_tools(bound_tools)
            if sanitized is not bound_tools:
                return binding.bind(tools=sanitized)
        return binding

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        tools = payload.get("tools")
        if isinstance(tools, list):
            payload["tools"] = _sanitize_openai_tools(tools)
        return payload
