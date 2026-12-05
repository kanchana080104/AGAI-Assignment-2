import os
from typing import Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from crewai import LLM as CrewAILLM

load_dotenv(override=True)

AgentRole = Literal["default", "enquiry", "policy", "reviewer", "specialist"]


class LLMConfigurationError(Exception):
    """Raised when required LLM configuration is missing or invalid."""


def get_model_for_role(role: AgentRole = "default") -> str:
    """Resolve model name from environment variables without hardcoding obsolete models."""
    default_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    if not default_model:
        raise LLMConfigurationError("GROQ_MODEL must be set in .env.")

    if role == "default":
        return default_model

    role_override = os.getenv(f"GROQ_MODEL_{role.upper()}", "").strip()
    return role_override or default_model


def _get_validated_groq_credentials() -> tuple[str, str]:
    """Validate provider and API key without exposing secret values."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider != "groq":
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER='{provider}'. Active provider must be 'groq'."
        )

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise LLMConfigurationError("GROQ_API_KEY is missing or still set to placeholder in .env.")

    base_url = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1").strip()
    return api_key, base_url


def get_langchain_llm(
    role: AgentRole = "default",
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> ChatGroq:
    """Return a LangChain ChatGroq instance (used by A2A Specialist and LangChain nodes)."""
    api_key, base_url = _get_validated_groq_credentials()
    model_name = get_model_for_role(role)
    # Strip LiteLLM's 'groq/' prefix if a user included it in GROQ_MODEL
    clean_model = model_name.removeprefix("groq/")
    groq_root_url = base_url.replace("/openai/v1", "")

    return ChatGroq(
        api_key=api_key,
        model=clean_model,
        base_url=groq_root_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_crewai_llm(
    role: AgentRole = "default",
    temperature: float = 0.1,
) -> CrewAILLM:
    """Return a CrewAI LLM instance routed to Groq via LiteLLM ('groq/openai/gpt-oss-20b')."""
    api_key, base_url = _get_validated_groq_credentials()
    model_name = get_model_for_role(role)
    prefixed_model = model_name if model_name.startswith("groq/") else f"groq/{model_name}"

    return CrewAILLM(
        model=prefixed_model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )