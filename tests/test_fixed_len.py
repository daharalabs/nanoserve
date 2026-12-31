"""The fixed-length workload: exact prompt lengths, disjoint windows, determinism (S11, Task 3).

The tokenizer is the real tiny byte-level BPE of ``tests/tiny_tokenizer.py``, so a window can cut
a multi-byte character in two (``café`` is ``[260, 104]`` and 260 ends inside ``é``) and the
re-encode check has something to catch.
"""

import random

import pytest

from bench.workloads.fixed_len import (
    FixedLenError,
    build_fixed_len,
    check_fixed_len_totals,
    fixed_len_meta,
)
from bench.workloads.sharegpt import WorkItem, workload_sha256
from nanoserve.tokenizer import Tokenizer
from tests.tiny_tokenizer import build_tiny_tokenizer

PROMPT_TOKENS = 8
OUTPUT_TOKENS = 5


@pytest.fixture
def codec(tmp_path):
    tok = Tokenizer(str(build_tiny_tokenizer(tmp_path)))

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    def decode(ids: list[int]) -> str:
        return tok.decode(ids)

    return encode, decode


def multibyte_source(words: int = 400) -> str:
    """Varied text with é, ï and CJK (several bytes each), so some windows cut a character."""
    return "\n".join(f"w{i} café déjà naïve 日本語 résumé n{i * 7}" for i in range(words))


def ascii_source(words: int = 400) -> str:
    """Words of random letters (seeded), so no two windows hold the same text."""
    rng = random.Random(5)
    return " ".join(
        "".join(rng.choices("abcdefghijklmnop", k=rng.randint(3, 9))) for _ in range(words)
    )


def build(codec, source, **overrides):
    encode, decode = codec
    args = {
        "num_items": 12,
        "prompt_tokens": PROMPT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "seed": 0,
        **overrides,
    }
    return build_fixed_len(encode, decode, source, **args)


def test_every_prompt_reencodes_to_exactly_prompt_tokens(codec):
    encode, decode = codec
    source = multibyte_source()
    # The test is only meaningful if some raw window does not survive decode and re-encode.
    ids = encode(source)
    raw = [ids[i : i + PROMPT_TOKENS] for i in range(0, len(ids) - PROMPT_TOKENS, PROMPT_TOKENS)]
    assert any(len(encode(decode(window))) != PROMPT_TOKENS for window in raw)

    items = build(codec, source, num_items=30)
    assert len(items) == 30
    for item in items:
        assert len(encode(item.prompt)) == PROMPT_TOKENS
        assert item.prompt_len == PROMPT_TOKENS


def test_max_tokens_is_output_tokens(codec):
    items = build(codec, multibyte_source())
    assert {item.max_tokens for item in items} == {OUTPUT_TOKENS}
    assert all(isinstance(item, WorkItem) for item in items)


def test_windows_are_consecutive_and_disjoint(codec):
    encode, decode = codec
    source = ascii_source()
    items = build(codec, source, num_items=20)
    # Pure ASCII: no window is skipped, so the prompts are the source's consecutive windows.
    joined = "".join(item.prompt for item in items)
    start = source.find(items[0].prompt)
    assert start >= 0
    assert source[start : start + len(joined)] == joined
    ids = encode(source)
    first = next(
        i for i in range(len(ids)) if decode(ids[i : i + PROMPT_TOKENS]) == items[0].prompt
    )
    for k, item in enumerate(items):
        lo = first + k * PROMPT_TOKENS
        assert item.prompt == decode(ids[lo : lo + PROMPT_TOKENS])


def test_prompts_are_all_different_even_when_the_source_repeats(codec):
    items = build(codec, "alpha beta gamma delta epsilon zeta eta theta " * 60, num_items=10)
    assert len({item.prompt for item in items}) == 10


def test_same_seed_same_workload_other_seed_other_workload(codec):
    source = ascii_source()
    first = build(codec, source, seed=1)
    again = build(codec, source, seed=1)
    other = build(codec, source, seed=2)
    assert workload_sha256(first) == workload_sha256(again)
    assert workload_sha256(first) != workload_sha256(other)


def test_a_source_too_short_raises(codec):
    with pytest.raises(FixedLenError, match="cannot reach 12"):
        build(codec, "just a few words", num_items=12)


def test_windows_that_never_survive_raise_instead_of_looping(codec):
    # Every window of 5 over "éééé" cuts a character (2 tokens each), so none survives.
    with pytest.raises(FixedLenError, match="cannot reach"):
        build(codec, "é" * 400, num_items=3, prompt_tokens=5)


@pytest.mark.parametrize(
    "bad", [{"num_items": 0}, {"prompt_tokens": 0}, {"output_tokens": 0}, {"prompt_tokens": -3}]
)
def test_sizes_must_be_positive(codec, bad):
    with pytest.raises(ValueError, match="must be at least 1"):
        build(codec, ascii_source(), **bad)


def test_meta_names_the_workload_and_its_inputs(codec):
    items = build(codec, ascii_source())
    meta = fixed_len_meta(
        items,
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        seed=4,
        source_sha256="ab" * 32,
    )
    assert meta["name"] == "fixed_len"
    assert meta["prompt_tokens"] == PROMPT_TOKENS
    assert meta["output_tokens"] == OUTPUT_TOKENS
    assert meta["seed"] == 4
    assert meta["source_sha256"] == "ab" * 32
    assert meta["num_items"] == len(items)
    assert meta["workload_sha256"] == workload_sha256(items)


# --- the run-time exactness check -----------------------------------------------------------------


def point(**overrides):
    base = {
        "num_requests": 10,
        "num_ok": 10,
        "num_failed": 0,
        "failure_reasons": {},
        "total_prompt_tokens": 10 * PROMPT_TOKENS,
        "total_completion_tokens": 10 * OUTPUT_TOKENS,
    }
    return {**base, **overrides}


def check(p):
    check_fixed_len_totals(
        p, num_requests=10, prompt_tokens=PROMPT_TOKENS, output_tokens=OUTPUT_TOKENS
    )


def test_totals_that_match_pass():
    assert check(point()) is None


def test_prompt_total_off_by_one_raises():
    with pytest.raises(ValueError, match="total_prompt_tokens"):
        check(point(total_prompt_tokens=10 * PROMPT_TOKENS + 1))


def test_completion_total_off_by_one_raises():
    with pytest.raises(ValueError, match="total_completion_tokens"):
        check(point(total_completion_tokens=10 * OUTPUT_TOKENS - 1))


def test_a_point_with_failed_requests_names_the_failures():
    failed = point(
        num_ok=9,
        num_failed=1,
        failure_reasons={"timeout": 1},
        total_prompt_tokens=9 * PROMPT_TOKENS,
        total_completion_tokens=9 * OUTPUT_TOKENS,
    )
    with pytest.raises(ValueError, match="timeout"):
        check(failed)


def test_a_point_of_the_wrong_size_raises():
    with pytest.raises(ValueError, match="num_requests"):
        check(point(num_requests=9))
