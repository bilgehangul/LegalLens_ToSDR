"""Model registry — routes to the correct provider by config.

Functions:
    get_model: Create a model provider instance from a config dict.

Protocol:
    ModelProvider: Any object with a ``generate(prompt, **kwargs) -> str`` method.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ModelProvider(Protocol):
    """Protocol for model providers. All must implement ``generate``."""

    def generate(self, prompt: str, **kwargs) -> str: ...


def get_model(model_cfg: dict) -> ModelProvider:
    """Return the appropriate model provider for *model_cfg*.

    Routing:
    - ``provider: local``      -> :class:`LocalHFModel`
    - ``provider: openai``     -> :class:`OpenAIModel`
    - ``provider: anthropic``  -> :class:`AnthropicModel`
    - ``provider: gemini``     -> :class:`GeminiModel`
    - ``provider: xai``        -> :class:`XAIModel`
    - ``provider: mock``       -> :class:`MockModel` (no API calls, for testing)

    Raises :class:`ValueError` for unknown providers.
    """
    provider = model_cfg.get("provider", "").lower()

    if provider == "local":
        from src.models.local_models import LocalHFModel
        return LocalHFModel(model_cfg)
    elif provider == "openai":
        from src.models.api_models import OpenAIModel
        return OpenAIModel(model_cfg)
    elif provider == "anthropic":
        from src.models.api_models import AnthropicModel
        return AnthropicModel(model_cfg)
    elif provider == "gemini":
        from src.models.api_models import GeminiModel
        return GeminiModel(model_cfg)
    elif provider == "xai":
        from src.models.api_models import XAIModel
        return XAIModel(model_cfg)
    elif provider == "gateway":
        # v4: GPT 5.4 behind the Gateway AI Azure APIM gateway (api-key header).
        from src.models.api_models import GatewayOpenAIModel
        return GatewayOpenAIModel(model_cfg)
    elif provider == "mock":
        # src.models.mock_model, not the one-canned-finding stub in api_models. See
        # that module's docstring for why the difference matters to the gates.
        from src.models.mock_model import MockModel
        return MockModel(model_cfg)
    elif provider == "vllm":
        # In-process vLLM. This is the path gate V15 validated (+0.4% findings, 0.6pp
        # judgment mix against the campaign HF engine on 200 paired prompts); the
        # benchmarks behind #71/#73 drove the same API.
        from src.models.vllm_local import LocalVLLMModel
        return LocalVLLMModel(model_cfg)
    elif provider == "vllm_server":
        # The v1 HTTP client against a separate `vllm serve` process. Kept because v1
        # configs name it and v1 must keep working, but it is NOT interchangeable with
        # `vllm` above: it applies its own Alpaca stop sequence and <think> stripper,
        # and no measurement in this campaign has ever gone through it. A v2 arm that
        # lands here is outside gate V15.
        from src.models.api_models import VLLMModel
        return VLLMModel(model_cfg)
    else:
        raise ValueError(
            f"Unknown model provider: '{provider}'. "
            f"Supported: local, openai, anthropic, gemini, xai, gateway, mock, vllm, "
            f"vllm_server."
        )
