"""OpenAI-compatible chat model access through LangChain, with validated structured output."""
import logging
from typing import TypeVar

import httpx
import openai
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.core.exceptions import LLMError, LLMOutputError, LLMTimeoutError, LLMUnavailableError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def get_chat_model() -> BaseChatModel | None:
    """Return the configured chat model, or None when no API key is set (fallback mode)."""
    settings = get_settings()
    if not settings.llm_enabled:
        return None
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_retries=1,
    )


def invoke_structured(prompt: ChatPromptTemplate, variables: dict, schema: type[T]) -> T:
    """Run `prompt | llm | parser` and return a validated `schema` instance.

    The prompt must contain a `{format_instructions}` placeholder. Raises an LLMError
    subclass on any failure; callers are expected to fall back.
    """
    model = get_chat_model()
    if model is None:
        raise LLMUnavailableError("No LLM API key configured")

    parser = PydanticOutputParser(pydantic_object=schema)
    chain = prompt.partial(format_instructions=parser.get_format_instructions()) | model | parser
    try:
        result = chain.invoke(variables)
    except (OutputParserException, ValidationError) as exc:
        logger.warning("LLM returned invalid structured output", extra={"schema": schema.__name__})
        raise LLMOutputError(f"LLM output did not match {schema.__name__}") from exc
    except (openai.APITimeoutError, httpx.TimeoutException, TimeoutError) as exc:
        logger.warning("LLM request timed out", extra={"schema": schema.__name__})
        raise LLMTimeoutError("LLM request timed out") from exc
    except Exception as exc:
        logger.warning("LLM request failed", extra={"error_type": type(exc).__name__})
        raise LLMError(f"LLM request failed ({type(exc).__name__})") from exc
    if not isinstance(result, schema):
        raise LLMOutputError(f"LLM output did not match {schema.__name__}")
    return result
