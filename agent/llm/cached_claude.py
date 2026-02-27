from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, Union

from agno.models.anthropic import Claude
from agno.models.message import Message
from agno.utils.log import log_error, log_warning
from agno.utils.models.claude import format_messages
from anthropic import APIConnectionError, APIStatusError, RateLimitError
from agno.exceptions import ModelProviderError, ModelRateLimitError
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

    cache_conversation_messages: bool = True

    def _add_cache_control_to_messages(
        self,
        messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Add cache_control to the last user message for incremental caching."""
        if not messages or not self.cache_conversation_messages:
            return messages

        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if msg.get("role") == "user":
                content = msg.get("content", [])
                if isinstance(content, list) and content:
                    if isinstance(content[-1], dict):
                        content[-1]["cache_control"] = {"type": "ephemeral"}
                    else:
                        messages[i]["content"] = content[:-1] + [{
                            "type": "text",
                            "text": content[-1],
                            "cache_control": {"type": "ephemeral"}
                        }]
                elif isinstance(content, str):
                    messages[i]["content"] = [{
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"}
                    }]
                break

        return messages

    def invoke(
        self,
        messages: List[Message],
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        """Override invoke to add cache_control to conversation messages."""
        try:
            chat_messages, system_message = format_messages(messages)
            chat_messages = self._add_cache_control_to_messages(chat_messages)
            request_kwargs = self._prepare_request_kwargs(system_message, tools)

            if self.mcp_servers is not None:
                return self.get_client().beta.messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **self.get_request_params(),
                )
            else:
                return self.get_client().messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                )
        except APIConnectionError as e:
            log_error(f"Connection error while calling Claude API: {str(e)}")
            raise ModelProviderError(message=e.message, model_name=self.name, model_id=self.id) from e
        except RateLimitError as e:
            log_warning(f"Rate limit exceeded: {str(e)}")
            raise ModelRateLimitError(message=e.message, model_name=self.name, model_id=self.id) from e
        except APIStatusError as e:
            log_error(f"Claude API error (status {e.status_code}): {str(e)}")
            raise ModelProviderError(
                message=e.message, status_code=e.status_code, model_name=self.name, model_id=self.id
            ) from e
        except Exception as e:
            log_error(f"Unexpected error calling Claude API: {str(e)}")
            raise ModelProviderError(message=str(e), model_name=self.name, model_id=self.id) from e

    def invoke_stream(
        self,
        messages: List[Message],
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        """Override invoke_stream to add cache_control to conversation messages."""
        try:
            chat_messages, system_message = format_messages(messages)
            chat_messages = self._add_cache_control_to_messages(chat_messages)
            request_kwargs = self._prepare_request_kwargs(system_message, tools)

            if self.mcp_servers is not None:
                with self.get_client().beta.messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **self.get_request_params(),
                ) as stream:
                    yield from stream
            else:
                with self.get_client().messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                ) as stream:
                    yield from stream
        except APIConnectionError as e:
            log_error(f"Connection error while calling Claude API: {str(e)}")
            raise ModelProviderError(message=e.message, model_name=self.name, model_id=self.id) from e
        except RateLimitError as e:
            log_warning(f"Rate limit exceeded: {str(e)}")
            raise ModelRateLimitError(message=e.message, model_name=self.name, model_id=self.id) from e
        except APIStatusError as e:
            log_error(f"Claude API error (status {e.status_code}): {str(e)}")
            raise ModelProviderError(
                message=e.message, status_code=e.status_code, model_name=self.name, model_id=self.id
            ) from e
        except Exception as e:
            log_error(f"Unexpected error calling Claude API: {str(e)}")
            raise ModelProviderError(message=str(e), model_name=self.name, model_id=self.id) from e

    async def ainvoke(
        self,
        messages: List[Message],
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        """Override async invoke to add cache_control to conversation messages."""
        try:
            chat_messages, system_message = format_messages(messages)
            chat_messages = self._add_cache_control_to_messages(chat_messages)
            request_kwargs = self._prepare_request_kwargs(system_message, tools)

            if self.mcp_servers is not None:
                return await self.get_async_client().beta.messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **self.get_request_params(),
                )
            else:
                return await self.get_async_client().messages.create(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                )
        except APIConnectionError as e:
            log_error(f"Connection error while calling Claude API: {str(e)}")
            raise ModelProviderError(message=e.message, model_name=self.name, model_id=self.id) from e
        except RateLimitError as e:
            log_warning(f"Rate limit exceeded: {str(e)}")
            raise ModelRateLimitError(message=e.message, model_name=self.name, model_id=self.id) from e
        except APIStatusError as e:
            log_error(f"Claude API error (status {e.status_code}): {str(e)}")
            raise ModelProviderError(
                message=e.message, status_code=e.status_code, model_name=self.name, model_id=self.id
            ) from e
        except Exception as e:
            log_error(f"Unexpected error calling Claude API: {str(e)}")
            raise ModelProviderError(message=str(e), model_name=self.name, model_id=self.id) from e

    async def ainvoke_stream(
        self,
        messages: List[Message],
        response_format: Optional[Union[Dict, Type[BaseModel]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        """Override async streaming to add cache_control to conversation messages."""
        try:
            chat_messages, system_message = format_messages(messages)
            chat_messages = self._add_cache_control_to_messages(chat_messages)
            request_kwargs = self._prepare_request_kwargs(system_message, tools)

            if self.mcp_servers is not None:
                async with self.get_async_client().beta.messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **self.get_request_params(),
                ) as stream:
                    async for chunk in stream:
                        yield chunk
            else:
                async with self.get_async_client().messages.stream(
                    model=self.id,
                    messages=chat_messages,
                    **request_kwargs,
                ) as stream:
                    async for chunk in stream:
                        yield chunk
        except APIConnectionError as e:
            log_error(f"Connection error while calling Claude API: {str(e)}")
            raise ModelProviderError(message=e.message, model_name=self.name, model_id=self.id) from e
        except RateLimitError as e:
            log_warning(f"Rate limit exceeded: {str(e)}")
            raise ModelRateLimitError(message=e.message, model_name=self.name, model_id=self.id) from e
        except APIStatusError as e:
            log_error(f"Claude API error (status {e.status_code}): {str(e)}")
            raise ModelProviderError(
                message=e.message, status_code=e.status_code, model_name=self.name, model_id=self.id
            ) from e
        except Exception as e:
            log_error(f"Unexpected error calling Claude API: {str(e)}")
            raise ModelProviderError(message=str(e), model_name=self.name, model_id=self.id) from e
