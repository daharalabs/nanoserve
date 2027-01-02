"""A seeded sample of the ShareGPT conversations, following vLLM's ``ShareGPTDataset``.

The order and the filters mirror ``ShareGPTDataset`` and ``is_valid_sequence`` in
``vllm/benchmarks/datasets/datasets.py`` at tag ``v0.34.0``:

1. keep entries that have a ``conversations`` list with at least 2 turns;
2. shuffle with a generator seeded by ``seed`` (vLLM calls ``random.seed(seed)`` then
   ``random.shuffle``; ``random.Random(seed).shuffle`` gives the same order and leaves the global
   generator alone);
3. walk the shuffled list: prompt is turn 0's ``value``, the reference reply is turn 1's, and
   both are tokenized with special tokens (vLLM's ``tokenizer(text).input_ids``);
4. keep the entry when ``is_valid_sequence`` holds (prompt and reply at least 4 tokens, prompt at
   most 1024, prompt plus reply at most 2048);
5. stop at ``num_requests``. vLLM then oversamples with repeats; here too few survivors is an
   error, because a repeated prompt would be a prefix-cache hit on the second send.

``max_tokens`` of an item is the reference reply's token count.

No dataset text is committed: the results JSON records the pinned revision, the file's sha256,
the seed, the filters and ``workload_sha256`` of the sampled list.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from huggingface_hub import hf_hub_download

SHAREGPT_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
SHAREGPT_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"

# The defaults of vLLM's ``is_valid_sequence`` (``vllm/benchmarks/datasets/datasets.py`` at tag
# ``v0.34.0``), themselves copied there from ``benchmark_serving.py``.
MIN_LEN = 4
MAX_PROMPT_LEN = 1024
MAX_TOTAL_LEN = 2048

_CHUNK = 1 << 20


@dataclass(frozen=True)
class WorkItem:
    prompt: str
    prompt_len: int  # client-side count, used only for filtering
    max_tokens: int


def file_sha256(path: str | pathlib.Path) -> str:
    """The sha256 of a file, read in 1 MiB chunks (the dataset file is 673 MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | pathlib.Path, expected: str) -> str:
    """Return the file's sha256 and raise ``ValueError`` when it differs from ``expected``."""
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"sha256 of {path} is {actual}, expected {expected}")
    return actual


def download_sharegpt() -> pathlib.Path:
    """Download the pinned ShareGPT file into the Hugging Face cache and verify its sha256."""
    path = pathlib.Path(
        hf_hub_download(
            repo_id=SHAREGPT_REPO,
            filename=SHAREGPT_FILE,
            revision=SHAREGPT_REVISION,
            repo_type="dataset",
        )
    )
    verify_sha256(path, SHAREGPT_SHA256)
    return path


def tokenizer_encoder(model: str) -> Callable[[str], list[int]]:
    """An encoder that counts tokens as vLLM does: with special tokens, as ``tokenizer(text)``.

    ``nanoserve.tokenizer`` pulls in torch, so it is imported when the encoder is built.
    """
    from nanoserve.tokenizer import Tokenizer

    tokenizer = Tokenizer(model)

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=True)

    return encode


def is_valid_sequence(prompt_len: int, output_len: int) -> bool:
    """vLLM's ``is_valid_sequence`` with its default limits."""
    prompt_too_short = prompt_len < MIN_LEN
    output_too_short = output_len < MIN_LEN
    prompt_too_long = prompt_len > MAX_PROMPT_LEN
    combined_too_long = (prompt_len + output_len) > MAX_TOTAL_LEN
    return not (prompt_too_short or output_too_short or prompt_too_long or combined_too_long)


def iter_sharegpt(
    path: str | pathlib.Path,
    *,
    seed: int,
    encode: Callable[[str], list[int]],
    expected_sha256: str | None = SHAREGPT_SHA256,
) -> Iterator[WorkItem]:
    """Yield the entries of the ShareGPT file that pass the filters, in the seeded order.

    The file is read (and its sha256 checked, unless ``expected_sha256`` is None) when the
    first item is asked for; the JSON stays in memory until the generator is closed or
    exhausted. ``sample_sharegpt`` takes the first ``num_requests`` of these.
    """
    if expected_sha256 is not None:
        verify_sha256(path, expected_sha256)
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    data = [e for e in data if "conversations" in e and len(e["conversations"]) >= 2]
    random.Random(seed).shuffle(data)

    for entry in data:
        prompt = entry["conversations"][0]["value"]
        completion = entry["conversations"][1]["value"]
        prompt_len = len(encode(prompt))
        output_len = len(encode(completion))
        if not is_valid_sequence(prompt_len, output_len):
            continue
        yield WorkItem(prompt=prompt, prompt_len=prompt_len, max_tokens=output_len)


def sample_sharegpt(
    path: str | pathlib.Path,
    *,
    num_requests: int,
    seed: int,
    encode: Callable[[str], list[int]],
    expected_sha256: str | None = SHAREGPT_SHA256,
) -> list[WorkItem]:
    """Sample ``num_requests`` distinct prompts from the ShareGPT file at ``path``.

    Raises ``ValueError`` when ``num_requests`` is below 1, when the file's sha256 differs from
    ``expected_sha256`` (pass ``None`` to skip the check, as the tests do for their fixture) and
    when fewer than ``num_requests`` entries pass the filters.
    """
    if num_requests < 1:
        raise ValueError(f"num_requests must be at least 1, got {num_requests}")
    items: list[WorkItem] = []
    for item in iter_sharegpt(path, seed=seed, encode=encode, expected_sha256=expected_sha256):
        items.append(item)
        if len(items) >= num_requests:
            break
    if len(items) < num_requests:
        raise ValueError(
            f"only {len(items)} entries pass the filters, fewer than the {num_requests} requested"
        )
    return items


def workload_sha256(items: list[WorkItem]) -> str:
    """The sha256 of the canonical JSON of ``[[prompt, max_tokens], ...]``."""
    canonical = json.dumps(
        [[item.prompt, item.max_tokens] for item in items],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dataset_meta(path_sha256: str | None) -> dict:
    """The fields that name the dataset and its filters (shared by every workload drawn from it)."""
    return {
        "dataset": SHAREGPT_REPO,
        "file": SHAREGPT_FILE,
        "revision": SHAREGPT_REVISION,
        "file_sha256": path_sha256,
        "filters": {
            "min_len": MIN_LEN,
            "max_prompt_len": MAX_PROMPT_LEN,
            "max_total_len": MAX_TOTAL_LEN,
        },
    }


def workload_meta(items: list[WorkItem], *, seed: int, path_sha256: str | None) -> dict:
    """The workload fields of the results JSON."""
    return {
        "name": "sharegpt",
        **dataset_meta(path_sha256),
        "seed": seed,
        "num_items": len(items),
        "workload_sha256": workload_sha256(items),
    }
