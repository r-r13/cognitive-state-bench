"""Tests for the transformers backend, on the CPU with tiny random models.

Skipped unless requirements-gpu.txt is installed. Nothing is downloaded.
"""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from src.envs.tasks import TASKS_DIR, load_tasks, world_from_task  # noqa: E402
from src.models import hf  # noqa: E402
from src.models.base import Request  # noqa: E402
from src.models.hf import PROMPT_CHUNK, PROMPT_DATE, HFModel, _SeededSampler  # noqa: E402
from src.runner.conditions import Settings, action_logprob  # noqa: E402
from src.runner.log import recover_log  # noqa: E402
from src.runner.prompts import first_prompt  # noqa: E402
from src.runner.run import run  # noqa: E402

TASKS = [t for name in ("blocksworld", "gridworld") for t in load_tasks(TASKS_DIR / f"{name}.jsonl")]
PROMPTS = [first_prompt(t, world_from_task(t).initial_state(), True) for t in TASKS[::60]]

# Puts the date in the prompt unless one is given, like Llama's template.
TEMPLATE = (
    "{% if date_string is not defined %}{% set date_string = strftime_now('%d %b %Y') %}{% endif %}"
    "<|im_start|>date {{ date_string }}<|im_end|>"
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def make_tokenizer():
    """A small byte-level tokenizer, the same kind that Qwen and Llama 3 use."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(PROMPTS, trainer)
    # No padding token, as in Llama.
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|im_end|>")
    fast.chat_template = TEMPLATE
    return fast


def make_model(kind="qwen", eos=None, **defaults):
    tokenizer = make_tokenizer()
    sizes = {
        "vocab_size": len(tokenizer),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 8192,
    }
    torch.manual_seed(0)
    if kind == "qwen":
        network = Qwen2ForCausalLM(Qwen2Config(**sizes))
    else:
        network = LlamaForCausalLM(LlamaConfig(**sizes))
    with torch.no_grad():
        network.lm_head.weight *= 20  # far from uniform, so that mistakes show up
    network.generation_config.eos_token_id = eos or tokenizer.eos_token_id
    for name, value in defaults.items():
        setattr(network.generation_config, name, value)
    return HFModel(f"tiny-{kind}", network, tokenizer)


def requests(max_new_tokens=40):
    """Prompts of different lengths, so that a batch needs padding."""
    chats = [[{"role": "user", "content": prompt}] for prompt in PROMPTS[:4]]
    chats[1] += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Next."}]
    chats.append([{"role": "user", "content": "Hi"}])
    return [Request(tuple(c), seed, 0.7, max_new_tokens) for seed, c in enumerate(chats)]


@pytest.mark.parametrize("kind", ["qwen", "llama"])
def test_replies_do_not_depend_on_the_batch(kind):
    model = make_model(kind)
    batch = model.generate(requests())
    alone = [model.generate([request])[0] for request in requests()]
    reversed_batch = model.generate(requests()[::-1])[::-1]
    for a, b, c in zip(batch, alone, reversed_batch, strict=True):
        assert a.text == b.text == c.text
        assert a.prompt_tokens == b.prompt_tokens == c.prompt_tokens
        assert a.logprobs == pytest.approx(b.logprobs, abs=1e-3)
    assert len({generation.text for generation in batch}) == len(batch)
    assert len({generation.prompt_tokens for generation in batch}) > 1


@pytest.mark.parametrize("kind", ["qwen", "llama"])
def test_reading_the_prompt_in_chunks_changes_nothing(kind):
    whole, chunked = make_model(kind), make_model(kind)
    whole._model.generation_config.prefill_chunk_size = None
    chunked._model.generation_config.prefill_chunk_size = 16
    lengths = []
    chunked._model.model.register_forward_pre_hook(
        lambda module, args, kwargs: lengths.append(kwargs["input_ids"].shape[1]), with_kwargs=True
    )
    for a, b in zip(whole.generate(requests()), chunked.generate(requests()), strict=True):
        assert a.text == b.text
        assert a.prompt_tokens == b.prompt_tokens
        assert a.logprobs == pytest.approx(b.logprobs, abs=1e-3)
    assert max(lengths) == 16


def test_long_prompts_are_read_in_chunks_by_default():
    assert make_model()._model.generation_config.prefill_chunk_size == PROMPT_CHUNK


def test_a_batch_that_does_not_fit_is_split(monkeypatch):
    model = make_model()
    expected = model.generate(requests())
    sizes = []
    generate_batch = model._generate_batch

    def small_gpu(batch):
        sizes.append(len(batch))
        if len(batch) > 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return generate_batch(batch)

    monkeypatch.setattr(model, "_generate_batch", small_gpu)
    assert [g.text for g in model.generate(requests())] == [g.text for g in expected]
    assert sizes == [5, 2, 3, 1, 2]


def test_one_conversation_that_does_not_fit_stops_the_run(monkeypatch):
    model = make_model()

    def no_memory(batch):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(model, "_generate_batch", no_memory)
    with pytest.raises(torch.OutOfMemoryError):
        model.generate(requests())


def test_replies_depend_on_the_seed():
    model = make_model()
    first = requests()[0]
    other = Request(first.messages, 99, 0.7, 40)
    assert model.generate([first])[0].text == model.generate([first])[0].text
    assert model.generate([first])[0].text != model.generate([other])[0].text


def test_sampling_follows_the_temperature_and_logs_untempered_probabilities():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0, float("-inf")])
    rows = 20_000
    sampler = _SeededSampler(list(range(rows)), 0.7, max_new_tokens=1, prompt_length=3)
    scores = sampler(torch.zeros(rows, 3, dtype=torch.long), logits.repeat(rows, 1))
    chosen = scores.argmax(dim=-1)
    frequency = torch.bincount(chosen, minlength=5) / rows
    expected = torch.softmax(logits / 0.7, dim=-1)
    assert torch.allclose(frequency, expected, atol=0.015)
    assert frequency[4] == 0
    [logprobs] = sampler.logprobs
    assert torch.allclose(logprobs, torch.log_softmax(logits, dim=-1)[chosen])


def test_logprobs_match_a_separate_forward_pass():
    model = make_model()
    request = requests()[0]
    [generation] = model.generate([request])
    tokenizer, network = model._tokenizer, model._model
    prompt = tokenizer(model.prompt_text(request), add_special_tokens=False)["input_ids"]
    # Recover the token ids from the logged log-probabilities by replaying the reply.
    ids = list(prompt)
    for token, logprob in zip(generation.tokens, generation.logprobs, strict=True):
        with torch.inference_mode():
            step = torch.log_softmax(network(torch.tensor([ids])).logits[0, -1].float(), dim=-1)
        matches = (step - logprob).abs().argsort()[:3].tolist()
        chosen = [i for i in matches if tokenizer.decode([i], skip_special_tokens=True) == token]
        assert chosen and abs(step[chosen[0]].item() - logprob) < 1e-3
        ids.append(chosen[0])


def test_replies_stop_at_an_end_token():
    ends = list(range(3, 103))
    replies = make_model(eos=ends).generate(requests())
    decode = make_tokenizer().decode
    lengths = [generation.output_tokens for generation in replies]
    assert min(lengths) < 40
    for generation in replies:
        assert len(generation.tokens) == len(generation.logprobs) == generation.output_tokens
        if generation.output_tokens < 40:
            assert generation.tokens[-1] in {decode([i]) for i in ends}


def test_published_sampling_defaults_are_ignored():
    # The defaults in Qwen's generation_config.json.
    qwen = {"do_sample": True, "repetition_penalty": 1.05, "top_p": 0.8, "top_k": 20}
    plain = make_model().generate(requests())
    with_defaults = make_model(temperature=0.7, **qwen).generate(requests())
    assert [g.text for g in with_defaults] == [g.text for g in plain]


def test_prompt_uses_a_fixed_date_and_one_set_of_special_tokens():
    model = make_model()
    text = model.prompt_text(requests()[-1])
    assert text == (
        f"<|im_start|>date {PROMPT_DATE}<|im_end|>"
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    )
    [generation] = model.generate([requests()[-1]])
    ids = model._tokenizer(text, add_special_tokens=False)["input_ids"]
    assert generation.prompt_tokens == len(ids)


def test_tokens_line_up_with_the_text_for_action_logprobs():
    model = make_model()
    text = 'So é. {"step": 1, "action": "unstack(B, A)", "state": {}, "confidence": 0.9}'
    ids = model._tokenizer(text, add_special_tokens=False)["input_ids"]
    generation = model._generation(ids, [-1.0] * len(ids), 1)
    assert generation.text == text
    total, count = action_logprob(generation)
    assert total == -count
    assert 1 <= count < len(ids) / 2


def test_invalid_numbers_stop_the_run():
    model = make_model()
    with torch.no_grad():
        model._model.lm_head.weight.fill_(math.nan)
    with pytest.raises(RuntimeError, match="invalid numbers"):
        model.generate(requests())


def test_a_batch_must_share_its_limits():
    first, second, *_ = requests()
    with pytest.raises(ValueError, match="same temperature"):
        make_model().generate([first, Request(second.messages, 1, 0.7, 41)])


def test_the_runner_works_with_a_real_backend(tmp_path):
    tasks = [task for task in TASKS if task["k"] == 2][::25]
    settings = Settings(max_new_tokens={"direct": 12, "reasoning": 12})
    conditions = ["direct", "cot", "verifier_binary", "best_of_n"]
    model = make_model("llama")
    run(tasks, conditions, model, tmp_path / "log.jsonl", settings, batch_size=3)
    records = recover_log(tmp_path / "log.jsonl")
    assert len(records) == len(tasks) * len(conditions)
    assert {r["model"] for r in records} == {"tiny-llama"}
    assert all(r["model_info"]["transformers"] and r["output_tokens"] > 0 for r in records)


def test_float16_weights_load_and_generate(tmp_path):
    save_tiny_model(tmp_path)
    network = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float16, device_map="auto"
    )
    model = HFModel("tiny", network, AutoTokenizer.from_pretrained(tmp_path))
    assert model.info["dtype"] == "float16"
    assert [g.output_tokens for g in model.generate(requests(8))] == [8] * 5


def test_loading_pins_and_logs_the_revision(monkeypatch):
    # Pretends to be on a GPU, which the loader insists on.
    network = SimpleNamespace(
        parameters=lambda: [SimpleNamespace(device=SimpleNamespace(type="cuda"))],
        generation_config=SimpleNamespace(eos_token_id=2),
        dtype=torch.float16,
    )
    network.eval = lambda: network
    loaded = []

    def fake_load(result):
        def from_pretrained(name, **options):
            loaded.append((name, options["revision"]))
            return result

        return from_pretrained

    class FakeApi:
        def model_info(self, name):
            return SimpleNamespace(sha="abc123")

    monkeypatch.setattr(hf, "HfApi", FakeApi)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", fake_load(make_tokenizer()))
    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", fake_load(network))
    model = HFModel.load("some/model")
    assert loaded == [("some/model", "abc123")] * 2
    assert model.info["revision"] == "abc123"


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a GPU")
def test_a_model_left_on_the_cpu_is_refused(tmp_path, monkeypatch):
    save_tiny_model(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError, match="does not fit"):
        HFModel.load(str(tmp_path))


def save_tiny_model(path):
    model = make_model()
    model._model.save_pretrained(path)
    model._tokenizer.save_pretrained(path)


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a GPU")
def test_loading_without_a_gpu_fails_before_downloading():
    with pytest.raises(RuntimeError, match="needs a GPU"):
        HFModel.load("Qwen/Qwen2.5-7B-Instruct")
