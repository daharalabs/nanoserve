"""A fixed-length workload: every prompt has exactly ``prompt_tokens`` tokens, every reply asks for
exactly ``output_tokens`` (S11 plan, D5).

The source text is the pinned ShareGPT sample's filtered prompt texts joined with ``"\\n"``, in the
sample's seeded order (``source_from_sharegpt``). ``build_fixed_len`` encodes it once and cuts it
into disjoint consecutive windows of ``prompt_tokens`` token ids, starting at a seeded offset in
``[0, prompt_tokens)``. Each window is decoded to text; the text is encoded again, and a window
whose re-encoded length differs (a window that cuts a multi-byte character in two, or one whose
tokens merge differently when decoded and re-tokenized) is skipped, as is a window whose text was
already used (the sample repeats itself, and a repeated prompt would be a prefix-cache hit). The
walk is bounded by the number of windows in the source, so a source that cannot give ``num_items``
prompts raises ``FixedLenError`` instead of looping.

``max_tokens`` of every item is ``output_tokens``; the request body already sets ``ignore_eos``
(``bench.harness``), so the engine generates exactly that many. ``check_fixed_len_totals`` is the
run-time check that it did: each point's token totals from the server's usage must equal
``num_requests`` times the sizes (Qwen3's tokenizer adds no BOS, so the server's prompt count is
the window's length).

No dataset text is committed: the results JSON records the sizes, the seed, the sha256 of the
source text and ``workload_sha256`` of the items.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable
from typing import Any

from bench.workloads.sharegpt import WorkItem, workload_sha256

WORKLOAD_NAME = "fixed_len"
# The source is read from the sample in steps of this many prompts when the first attempt cannot
# reach ``num_items`` (a chosen value; a step only costs encoding time).
SOURCE_CHUNK = 64
# The first attempt uses this many times the tokens the windows need, so that skipped windows
# rarely force a second read (a chosen margin, not a measurement).
SOURCE_MARGIN = 1.5


class FixedLenError(ValueError):
    """The source cannot give the requested number of exact-length prompts."""


def _positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def build_fixed_len(
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    source_text: str,
    *,
    num_items: int,
    prompt_tokens: int,
    output_tokens: int,
    seed: int,
) -> list[WorkItem]:
    """``num_items`` prompts of exactly ``prompt_tokens`` tokens cut from ``source_text``.

    ``encode`` and ``decode`` are the served model's tokenizer (``encode`` as the sampler counts
    tokens, so the count here is the count the server sees). The windows are disjoint and
    consecutive from a start offset drawn from ``seed``; the same text, sizes and seed give the
    same items. Raises ``ValueError`` for a size below 1 and ``FixedLenError`` when fewer than
    ``num_items`` windows survive the re-encode check, which includes a source too short.
    """
    _positive("num_items", num_items)
    _positive("prompt_tokens", prompt_tokens)
    _positive("output_tokens", output_tokens)
    ids = encode(source_text)
    offset = random.Random(seed).randrange(prompt_tokens)
    windows = (len(ids) - offset) // prompt_tokens

    items: list[WorkItem] = []
    seen: set[str] = set()
    for k in range(windows):
        start = offset + k * prompt_tokens
        text = decode(ids[start : start + prompt_tokens])
        if text in seen or len(encode(text)) != prompt_tokens:
            continue
        seen.add(text)
        items.append(WorkItem(prompt=text, prompt_len=prompt_tokens, max_tokens=output_tokens))
        if len(items) == num_items:
            return items
    raise FixedLenError(
        f"the source text ({len(ids)} tokens, {windows} windows of {prompt_tokens}) cannot reach "
        f"{num_items} prompts of exactly {prompt_tokens} tokens: {len(items)} windows survive "
        f"the re-encode check"
    )


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_from_prompts(
    prompts: Iterable[WorkItem],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    *,
    num_items: int,
    prompt_tokens: int,
    output_tokens: int,
    seed: int,
) -> tuple[list[WorkItem], str]:
    """Build the items from a stream of ShareGPT items, reading no more than needed.

    ``prompts`` yields the sample's items in its seeded order (``iter_sharegpt``). The source is
    their prompt texts joined with ``"\\n"``. It starts at ``SOURCE_MARGIN`` times the tokens the
    windows need and grows by ``SOURCE_CHUNK`` prompts per retry until ``build_fixed_len``
    succeeds or the stream ends. Returns the items and the sha256 of the source text used.
    """
    wanted = num_items * prompt_tokens * SOURCE_MARGIN
    texts: list[str] = []
    tokens = 0
    stream = iter(prompts)
    exhausted = False
    while True:
        while tokens < wanted and not exhausted:
            item = next(stream, None)
            if item is None:
                exhausted = True
                break
            texts.append(item.prompt)
            tokens += item.prompt_len
        source = "\n".join(texts)
        try:
            items = build_fixed_len(
                encode,
                decode,
                source,
                num_items=num_items,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                seed=seed,
            )
        except FixedLenError as error:
            if exhausted:
                raise FixedLenError(
                    f"the whole ShareGPT sample ({len(texts)} prompts) ran out: {error}"
                ) from error
            wanted = tokens + SOURCE_CHUNK * prompt_tokens
            continue
        return items, text_sha256(source)


def fixed_len_meta(
    items: list[WorkItem],
    *,
    prompt_tokens: int,
    output_tokens: int,
    seed: int,
    source_sha256: str,
) -> dict[str, Any]:
    """The workload fields of the results JSON (``run_ours`` adds the dataset's fields)."""
    return {
        "name": WORKLOAD_NAME,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "seed": seed,
        "source_sha256": source_sha256,
        "num_items": len(items),
        "workload_sha256": workload_sha256(items),
    }


def tokenizer_codec(
    model: str,
) -> tuple[Callable[[str], list[int]], Callable[[list[int]], str]]:
    """``(encode, decode)`` of the served model's tokenizer.

    ``encode`` counts as the sampler does (with special tokens), ``decode`` skips them.
    ``nanoserve.tokenizer`` pulls in torch, so it is imported when the codec is built.
    """
    from nanoserve.tokenizer import Tokenizer

    tokenizer = Tokenizer(model)

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=True)

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True)

    return encode, decode


def check_fixed_len_totals(
    point: dict[str, Any], *, num_requests: int, prompt_tokens: int, output_tokens: int
) -> None:
    """Raise ``ValueError`` unless the requests that completed had exactly the workload's sizes.

    The server's usage is summed over the successful requests only (``bench.metrics`` sums
    ``completion_tokens`` and ``prompt_tokens`` over the ok records), so
    ``total_prompt_tokens`` must equal ``num_ok * prompt_tokens`` and ``total_completion_tokens``
    ``num_ok * output_tokens``; the point must hold ``num_requests`` requests, ``num_ok`` of
    them ok and ``num_failed`` not. A saturated point may legitimately lose requests to the
    timeout: it has failures, so the headline already excludes it, and it passes here when what
    did complete was exact. A point where every request failed measured nothing (``0 == 0``
    would pass vacuously), so it raises, naming the failure reasons.
    """
    num_ok, num_failed = point.get("num_ok"), point.get("num_failed")
    rate = point.get("request_rate")
    if num_ok == 0:
        raise ValueError(
            f"fixed_len point at rate {rate}: every request failed "
            f"({point.get('failure_reasons')}); nothing was measured"
        )
    problems: list[str] = []
    if point.get("num_requests") != num_requests:
        problems.append(f"num_requests is {point.get('num_requests')}, expected {num_requests}")
    if not (isinstance(num_ok, int) and isinstance(num_failed, int)) or (
        num_ok + num_failed != num_requests
    ):
        problems.append(f"num_ok {num_ok} + num_failed {num_failed} is not {num_requests}")
    if isinstance(num_ok, int):
        expected = {
            "total_prompt_tokens": num_ok * prompt_tokens,
            "total_completion_tokens": num_ok * output_tokens,
        }
        for key, want in expected.items():
            if point.get(key) != want:
                problems.append(f"{key} is {point.get(key)}, expected {want} (num_ok {num_ok})")
    if problems:
        raise ValueError(f"fixed_len point at rate {rate} is not exact: " + "; ".join(problems))
