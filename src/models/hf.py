"""Qwen and Llama through transformers, in float16 on one or more GPUs.

Needs requirements-gpu.txt. Nothing outside this file imports torch or transformers.
"""

import gc
from pathlib import Path

import torch
import transformers
from huggingface_hub import HfApi
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
)

from src.models.base import Generation, Request

# Llama's chat template puts today's date in the prompt, which would change it from day to
# day. This is the date the template itself falls back to.
PROMPT_DATE = "26 Jul 2024"

# Read prompts this many tokens at a time. Read in one go, attention can need memory that grows
# with the square of the prompt length, and one long conversation filled a T4 in the second pilot.
PROMPT_CHUNK = 512


class HFModel:
    def __init__(self, name: str, model, tokenizer, revision: str | None = None) -> None:
        self.name = name
        self._model = model.eval()
        self._tokenizer = tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        eos = model.generation_config.eos_token_id
        self._eos_ids = set(eos if isinstance(eos, list) else [eos])
        # Replace the published defaults. Qwen's include a repetition penalty, which would
        # punish the model for repeating block names and cells, and top-p and top-k.
        # Greedy search simply takes the token that _SeededSampler has already chosen.
        model.generation_config = GenerationConfig(
            do_sample=False,
            eos_token_id=sorted(self._eos_ids),
            pad_token_id=tokenizer.pad_token_id,
            prefill_chunk_size=PROMPT_CHUNK,
        )
        self.info = {
            "revision": revision,
            "dtype": str(model.dtype).removeprefix("torch."),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }

    @classmethod
    def load(cls, name: str) -> "HFModel":
        """Download the model if needed and load it onto the available GPUs."""
        if not torch.cuda.is_available():
            raise RuntimeError(f"{name} needs a GPU; use --model mock without one")
        # Look the revision up first, so the log names exactly the files that were loaded.
        # transformers does not reliably report it afterwards. Local folders have none.
        revision = None if Path(name).is_dir() else HfApi().model_info(name).sha
        pinned = {"revision": revision} if revision else {}
        tokenizer = AutoTokenizer.from_pretrained(name, **pinned)
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, device_map="auto", **pinned
        )
        # Weights that do not fit are left on the CPU or disk, which is far too slow to use.
        if any(parameter.device.type != "cuda" for parameter in model.parameters()):
            raise RuntimeError(f"{name} does not fit on the GPU; on Kaggle, choose GPU T4 x2")
        return cls(name, model, tokenizer, revision)

    def generate(self, requests: list[Request]) -> list[Generation]:
        limits = {(request.temperature, request.max_new_tokens) for request in requests}
        if len(limits) != 1:
            raise ValueError("all requests in a batch need the same temperature and token limit")
        try:
            return self._generate_batch(requests)
        except torch.OutOfMemoryError:
            if len(requests) == 1:
                raise
        # Retry in halves, outside the except block so that the failed attempt's memory is freed.
        # Each request has its own seed, so its random draws stay the same.
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Out of GPU memory with {len(requests)} conversations; splitting them", flush=True)
        middle = len(requests) // 2
        return self.generate(requests[:middle]) + self.generate(requests[middle:])

    def _generate_batch(self, requests: list[Request]) -> list[Generation]:
        temperature, max_new_tokens = requests[0].temperature, requests[0].max_new_tokens

        inputs = self._tokenizer(
            [self.prompt_text(request) for request in requests],
            add_special_tokens=False,  # the chat template already adds them
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)
        prompt_length = inputs["input_ids"].shape[1]
        seeds = [request.seed for request in requests]
        sampler = _SeededSampler(seeds, temperature, max_new_tokens, prompt_length)
        with torch.inference_mode():
            output = self._model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_new_tokens,
                logits_processor=LogitsProcessorList([sampler]),
            )
        replies = output[:, prompt_length:].tolist()
        logprobs = torch.stack(sampler.logprobs, dim=1).tolist()
        prompt_tokens = inputs["attention_mask"].sum(dim=1).tolist()
        return [
            self._generation(*row) for row in zip(replies, logprobs, prompt_tokens, strict=True)
        ]

    def prompt_text(self, request: Request) -> str:
        return self._tokenizer.apply_chat_template(
            list(request.messages),
            tokenize=False,
            add_generation_prompt=True,
            date_string=PROMPT_DATE,
        )

    def _generation(self, ids: list[int], logprobs: list[float], prompt_tokens: int) -> Generation:
        # Drop the padding after the end-of-reply token, but count that token itself.
        end = next((i + 1 for i, token in enumerate(ids) if token in self._eos_ids), len(ids))
        ids, logprobs = ids[:end], logprobs[:end]
        if not torch.isfinite(torch.tensor(logprobs)).all():
            raise RuntimeError(f"{self.name} produced invalid numbers, so its reply is not usable")
        options = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        return Generation(
            text=self._tokenizer.decode(ids, **options),
            prompt_tokens=prompt_tokens,
            output_tokens=len(ids),
            tokens=tuple(self._tokenizer.batch_decode([[i] for i in ids], **options)),
            logprobs=tuple(logprobs),
        )


class _SeededSampler(LogitsProcessor):
    """Sample each row of a batch with its own seed.

    transformers uses one random stream for the whole batch, so a reply would depend on the
    other requests in it. Here each row draws its own number per token, on the CPU so that it
    is the same on every GPU, and that number picks a token from the row's distribution.
    """

    def __init__(
        self, seeds: list[int], temperature: float, max_new_tokens: int, prompt_length: int
    ) -> None:
        self.logprobs = []  # one tensor per step, with one value per row
        self._draws = torch.stack(
            [
                torch.rand(
                    max_new_tokens,
                    generator=torch.Generator().manual_seed(seed),
                    dtype=torch.float64,
                )
                for seed in seeds
            ]
        )
        self._temperature = temperature
        self._prompt_length = prompt_length

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        self._draws = self._draws.to(scores.device)
        # transformers may compute one step past the limit and discard it.
        step = min(input_ids.shape[1] - self._prompt_length, self._draws.shape[1] - 1)
        cumulative = torch.softmax(scores.double() / self._temperature, dim=-1).cumsum(dim=-1)
        draws = self._draws[:, step : step + 1] * cumulative[:, -1:]
        tokens = torch.searchsorted(cumulative, draws, right=True)
        tokens = tokens.clamp(max=scores.shape[-1] - 1)
        # Logged at temperature 1: how likely the model itself finds the token.
        self.logprobs.append(torch.log_softmax(scores, dim=-1).gather(1, tokens).squeeze(1))
        return torch.full_like(scores, float("-inf")).scatter(1, tokens, 0.0)
