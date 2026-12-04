"""Read provider and model settings for the browser and standalone demos."""

import os

from dotenv import load_dotenv
from pydantic import SecretStr

from provider_setup import EXAMPLES, Connection, make_client


KEY_VARIABLES = {
    "Google GenAI": "GOOGLE_API_KEY",
    "OpenAI": "OPENAI_API_KEY",
    "Anthropic": "ANTHROPIC_API_KEY",
    "AWS Bedrock": "AWS_BEARER_TOKEN_BEDROCK",
}

DEFAULT_MODELS = {
    "chat": "gemini-4-hydrogen",
    "embedding": "models/gemini-embedding-001",
}


class ProviderConfigError(ValueError):
    """A missing or unsupported demo setting."""


def make_configured_client(role):
    """Build a client for the requested role from environment settings."""
    load_dotenv()
    prefix = f"RAG_{role.upper()}"
    provider = os.getenv(f"{prefix}_PROVIDER", "").strip() or "Google GenAI"
    supported = [name for name, roles in EXAMPLES.items() if role in roles]
    if provider not in supported:
        raise ProviderConfigError(f"Set {prefix}_PROVIDER to one of: {', '.join(supported)}.")

    model = os.getenv(f"{prefix}_MODEL", "").strip()
    if not model:
        if provider != "Google GenAI":
            raise ProviderConfigError(f"Set {prefix}_MODEL to a model ID for {provider}.")
        model = DEFAULT_MODELS[role]

    key_variable = KEY_VARIABLES[provider]
    key = os.getenv(key_variable, "").strip()
    if provider == "Google GenAI" and not key:
        key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ProviderConfigError(f"Set {key_variable} for {provider}.")

    region = None
    if provider == "AWS Bedrock":
        region = os.getenv("AWS_REGION", "").strip()
        if not region:
            raise ProviderConfigError("Set AWS_REGION for AWS Bedrock.")

    return make_client(Connection(provider, SecretStr(key), region), model, role)
