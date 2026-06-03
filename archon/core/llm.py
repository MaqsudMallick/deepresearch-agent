"""Provider-agnostic LLM interface via LangChain."""

from abc import ABC, abstractmethod
from enum import Enum
from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from ..infrastructure.config import Settings, get_settings, LLMProvider as LLMProviderEnum
from ..infrastructure.observability import get_logger

logger = get_logger("llm")


class LLMConfig(BaseModel):
    """Configuration for LLM instantiation."""

    provider: LLMProviderEnum
    model: str
    temperature: float = 0.0
    max_tokens: int = 4096
    api_key: str | None = None


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def get_chat_model(self, config: LLMConfig) -> BaseChatModel:
        """Get a chat model instance."""
        pass

    @abstractmethod
    def get_embeddings(self, model: str, api_key: str | None = None) -> Embeddings:
        """Get an embeddings model instance."""
        pass


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""

    def get_chat_model(self, config: LLMConfig) -> BaseChatModel:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=config.api_key,
        )

    def get_embeddings(self, model: str, api_key: str | None = None) -> Embeddings:
        # Anthropic doesn't have embeddings, fall back to OpenAI
        from langchain_openai import OpenAIEmbeddings

        settings = get_settings()
        return OpenAIEmbeddings(
            model=model or settings.embedding_model,
            api_key=api_key or settings.openai_api_key,
        )


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""

    def get_chat_model(self, config: LLMConfig) -> BaseChatModel:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=config.api_key,
        )

    def get_embeddings(self, model: str, api_key: str | None = None) -> Embeddings:
        from langchain_openai import OpenAIEmbeddings

        settings = get_settings()
        return OpenAIEmbeddings(
            model=model or settings.embedding_model,
            api_key=api_key or settings.openai_api_key,
        )


class OllamaProvider(LLMProvider):
    """Ollama local model provider."""

    def get_chat_model(self, config: LLMConfig) -> BaseChatModel:
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            model=config.model,
            temperature=config.temperature,
        )

    def get_embeddings(self, model: str, api_key: str | None = None) -> Embeddings:
        from langchain_community.embeddings import OllamaEmbeddings

        return OllamaEmbeddings(model=model or "nomic-embed-text")


class LLMFactory:
    """Factory for creating LLM instances."""

    _providers: dict[LLMProviderEnum, LLMProvider] = {
        LLMProviderEnum.ANTHROPIC: AnthropicProvider(),
        LLMProviderEnum.OPENAI: OpenAIProvider(),
        LLMProviderEnum.OLLAMA: OllamaProvider(),
    }

    @classmethod
    def get_provider(cls, provider: LLMProviderEnum) -> LLMProvider:
        """Get the provider implementation."""
        if provider not in cls._providers:
            raise ValueError(f"Unknown LLM provider: {provider}")
        return cls._providers[provider]

    @classmethod
    def create_chat_model(
        cls,
        provider: LLMProviderEnum | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        api_key: str | None = None,
    ) -> BaseChatModel:
        """Create a chat model with the given configuration."""
        settings = get_settings()

        config = LLMConfig(
            provider=provider or settings.llm_provider,
            model=model or settings.llm_model,
            temperature=temperature if temperature is not None else settings.llm_temperature,
            max_tokens=max_tokens or settings.llm_max_tokens,
            api_key=api_key or cls._get_api_key(provider or settings.llm_provider, settings),
        )

        llm_provider = cls.get_provider(config.provider)
        llm = llm_provider.get_chat_model(config)

        logger.info(
            "llm_created",
            provider=config.provider.value,
            model=config.model,
            temperature=config.temperature,
        )

        return llm

    @classmethod
    def create_embeddings(
        cls,
        provider: LLMProviderEnum | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> Embeddings:
        """Create an embeddings model."""
        settings = get_settings()
        provider = provider or settings.llm_provider

        # For embeddings, prefer OpenAI if available (better quality)
        if provider == LLMProviderEnum.ANTHROPIC and settings.openai_api_key:
            provider = LLMProviderEnum.OPENAI

        llm_provider = cls.get_provider(provider)
        return llm_provider.get_embeddings(
            model=model or settings.embedding_model,
            api_key=api_key or cls._get_api_key(provider, settings),
        )

    @classmethod
    def _get_api_key(cls, provider: LLMProviderEnum, settings: Settings) -> str | None:
        """Get the API key for a provider."""
        key_map = {
            LLMProviderEnum.ANTHROPIC: settings.anthropic_api_key,
            LLMProviderEnum.OPENAI: settings.openai_api_key,
            LLMProviderEnum.OLLAMA: None,
        }
        return key_map.get(provider)


def get_llm(
    provider: LLMProviderEnum | None = None,
    model: str | None = None,
    temperature: float | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Convenience function to get an LLM instance."""
    return LLMFactory.create_chat_model(
        provider=provider,
        model=model,
        temperature=temperature,
        **kwargs,
    )


def get_embeddings(
    provider: LLMProviderEnum | None = None,
    model: str | None = None,
) -> Embeddings:
    """Convenience function to get an embeddings model."""
    return LLMFactory.create_embeddings(provider=provider, model=model)


@lru_cache
def get_default_llm() -> BaseChatModel:
    """Get the default LLM instance (cached)."""
    return get_llm()


@lru_cache
def get_default_embeddings() -> Embeddings:
    """Get the default embeddings model (cached)."""
    return get_embeddings()
