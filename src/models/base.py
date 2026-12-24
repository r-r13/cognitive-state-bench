"""The interface every model backend implements."""

from dataclasses import dataclass
from typing import Protocol

# Short names for the command line. Logs use the full names.
HF_MODELS = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
}


@dataclass(frozen=True)
class Request:
    """One chat completion. The same seed and messages should give the same reply."""

    messages: tuple[dict, ...]
    seed: int
    temperature: float
    max_new_tokens: int


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    # The text of each output token, and the log-probability the model gave it.
    tokens: tuple[str, ...] = ()
    logprobs: tuple[float, ...] = ()


class Model(Protocol):
    name: str
    info: dict  # versions and hardware, saved with every result

    def generate(self, requests: list[Request]) -> list[Generation]:
        """Reply to a batch of requests, in order."""
        ...


def load_model(name: str) -> Model:
    # Imported here so that local runs never load GPU dependencies.
    if name == "mock":
        from src.models.mock import MockModel

        return MockModel()
    from src.models.hf import HFModel

    return HFModel.load(HF_MODELS[name])
