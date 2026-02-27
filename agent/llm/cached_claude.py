from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from agno.exceptions import ModelProviderError, ModelRateLimitError
from agno.models.anthropic import Claude
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.run.agent import RunOutput
from agno.utils.log import log_error, log_warning
from agno.utils.models.claude import format_messages
from anthropic import APIConnectionError, APIStatusError, RateLimitError
from pydantic import BaseModel


@dataclass
class CachedClaude(Claude):
    """
    Custom Claude model with enhanced conversation caching.

    Adds cache_control breakpoints to conversation messages to enable
    incremental prefix caching across successive tool calls.

    This reduces costs (cache reads are 10% of input token price) and
    improves latency for multi-turn agent interactions.
    """

    # Enable conversation message caching (in addition to system prompt)
    # Default: True for immediate caching benefit
    cache_conversation_messages: bool = True

    def _add_cache_control_to_messages(
        self,
        messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Add cache_control to the last user message for incremental caching.

        According to Anthropic docs: "During each turn, mark the final block
        of the final message with cache_control so the conversation can be
        incrementally cached."
        """
        if not messages or not self.cache_conversation_messages:
            return messages

        # Find the last user message and add cache_control to its last content block
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if msg.get("role") == "user":
                content = msg.get("content", [])
                if isinstance(content, list) and content:
                    # Add cache_control to the last content block
                    if isinstance(content[-1], dict):
                        content[-1]["cache_control"] = {"type": "ephemeral"}
                    else:
                        # If content is a string in the list, convert to block format
                        messages[i]["content"] = content[:-1] + [{
                            "type": "text",
                            "text": content[-1],
                            "cache_control": {"type": "ephemeral"}
                        }]
                elif isinstance(content, str):
                    # Convert string content to block with cache_control
                    messages[i]["content"] = [{
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"}
                    }]
                break

        return messages

    def _prepare_cached_messages(
        self, messages: List[Message], compress_tool_results: bool
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Format messages and add cache control in one step."""
        chat_messages, system_message = format_messages(
            messages, compress_tool_results=compress_tool_results
        )
        return self._add_cache_control_to_messages(chat_messages), system_message

    def _handle_api_error(self, e: Exception) -> None:
        """Unified error handling for all API calls."""
        if isinstance(e, APIConnectionError):
            log_error(f"Connection error while calling Claude API: {str(e)}")
            raise ModelProviderError(
                message=e.message, model_name=self.name, model_id=self.id
            ) from e
        elif isinstance(e, RateLimitError):
            log_warning(f"Rate limit exceeded: {str(e)}")
            raise ModelRateLimitError(
                message=e.message, model_name=self.name, model_id=self.id
            ) from e
        elif isinstance(e, APIStatusError):
            log_error(f"Claude API error (status {e.status_code}): {str(e)}")
            raise ModelProviderError(
                message=e.message,
                status_code=e.status_code,
                model_name=self.name,
                model_id=self.id,
            ) from e
        else:
            log_error(f"Unexpected error calling Claude API: {str(e)}")
            raise ModelProviderError(
                message=str(e), model_name=self.name, model_id=self.id
            ) from e

    def invoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[RunOutput] = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        """Override sync invoke to add cache_control to conversation messages."""
        chat_messages, system_message = self._prepare_cached_messages(
            messages, compress_tool_results
        )

        try:
            if run_response and run_response.metrics:
                run_response.metrics.set_time_to_first_token()

            request_kwargs = self._prepare_request_kwargs(
                system_message, tools=tools, response_format=response_format
            )

            assistant_message.metrics.start_timer()
            if self._has_beta_features(response_format=response_format, tools=tools):
                provider_response = self.get_client().beta.messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                )
            else:
                provider_response = self.get_client().messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                )
            assistant_message.metrics.stop_timer()

            return self._parse_provider_response(
                provider_response, response_format=response_format
            )

        except Exception as e:
            self._handle_api_error(e)

    def invoke_stream(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[RunOutput] = None,
        compress_tool_results: bool = False,
    ):
        """Override sync streaming to add cache_control to conversation messages."""
        chat_messages, system_message = self._prepare_cached_messages(
            messages, compress_tool_results
        )

        try:
            if run_response and run_response.metrics:
                run_response.metrics.set_time_to_first_token()

            request_kwargs = self._prepare_request_kwargs(
                system_message, tools=tools, response_format=response_format
            )

            assistant_message.metrics.start_timer()
            if self._has_beta_features(response_format=response_format, tools=tools):
                with self.get_client().beta.messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                ) as stream:
                    for chunk in stream:
                        yield self._parse_provider_response_delta(
                            chunk, response_format=response_format
                        )
            else:
                with self.get_client().messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                ) as stream:
                    for chunk in stream:
                        yield self._parse_provider_response_delta(
                            chunk, response_format=response_format
                        )
            assistant_message.metrics.stop_timer()

        except Exception as e:
            self._handle_api_error(e)

    async def ainvoke(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[RunOutput] = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        """Override async invoke to add cache_control to conversation messages."""
        chat_messages, system_message = self._prepare_cached_messages(
            messages, compress_tool_results
        )

        try:
            if run_response and run_response.metrics:
                run_response.metrics.set_time_to_first_token()

            request_kwargs = self._prepare_request_kwargs(
                system_message, tools=tools, response_format=response_format
            )

            assistant_message.metrics.start_timer()
            if self._has_beta_features(response_format=response_format, tools=tools):
                provider_response = await self.get_async_client().beta.messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                )
            else:
                provider_response = await self.get_async_client().messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                )
            assistant_message.metrics.stop_timer()

            return self._parse_provider_response(
                provider_response, response_format=response_format
            )

        except Exception as e:
            self._handle_api_error(e)

    async def ainvoke_stream(
        self,
        messages: List[Message],
        assistant_message: Message,
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        run_response: Optional[RunOutput] = None,
        compress_tool_results: bool = False,
    ):
        """Override async streaming to add cache_control to conversation messages."""
        chat_messages, system_message = self._prepare_cached_messages(
            messages, compress_tool_results
        )

        try:
            if run_response and run_response.metrics:
                run_response.metrics.set_time_to_first_token()

            request_kwargs = self._prepare_request_kwargs(
                system_message, tools=tools, response_format=response_format
            )

            assistant_message.metrics.start_timer()
            if self._has_beta_features(response_format=response_format, tools=tools):
                async with self.get_async_client().beta.messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                ) as stream:
                    async for chunk in stream:
                        yield self._parse_provider_response_delta(
                            chunk, response_format=response_format
                        )
            else:
                async with self.get_async_client().messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                ) as stream:
                    async for chunk in stream:
                        yield self._parse_provider_response_delta(
                            chunk, response_format=response_format
                        )
            assistant_message.metrics.stop_timer()

        except Exception as e:
            self._handle_api_error(e)
