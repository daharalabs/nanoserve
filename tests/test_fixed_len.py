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


def failed_point(ok: int, **overrides):
    """A point of 10 requests of which ``ok`` succeeded (tokens are summed over ok requests)."""
    fields = {
        "num_ok": ok,
        "num_failed": 10 - ok,
        "failure_reasons": {"timeout": 10 - ok} if ok < 10 else {},
        "total_prompt_tokens": ok * PROMPT_TOKENS,
        "total_completion_tokens": ok * OUTPUT_TOKENS,
    }
    return point(**{**fields, **overrides})


def test_a_saturated_point_with_failures_and_exact_ok_totals_passes():
    # Some requests timed out; the ones that completed have exact lengths. The point has failures,
    # so it is already excluded from the headline; the exactness check must not abort the run.
    assert check(failed_point(7)) is None


def test_ok_totals_that_are_off_fail_even_when_some_requests_failed():
    bad = failed_point(7, total_prompt_tokens=7 * PROMPT_TOKENS + 1)
    with pytest.raises(ValueError, match="total_prompt_tokens"):
        check(bad)
    bad = failed_point(7, total_completion_tokens=7 * OUTPUT_TOKENS - 1)
    with pytest.raises(ValueError, match="total_completion_tokens"):
        check(bad)


def test_the_totals_are_compared_with_num_ok_not_num_requests():
    # 10 requests, 7 ok: the full-point totals (10 * sizes) would be wrong for this point.
    with pytest.raises(ValueError, match="total_prompt_tokens"):
        check(failed_point(7, total_prompt_tokens=10 * PROMPT_TOKENS))


def test_a_point_where_every_request_failed_raises_instead_of_passing_as_zero():
    # 0 == 0 would pass vacuously; an all-failed point measured nothing, so the run stops and says so.
    with pytest.raises(ValueError, match="every request failed.*timeout"):
        check(failed_point(0))


def test_ok_and_failed_must_add_up_to_num_requests():
    with pytest.raises(ValueError, match="num_ok"):
        check(point(num_ok=9, num_failed=0))


def test_a_point_of_the_wrong_size_raises():
    with pytest.raises(ValueError, match="num_requests"):
        check(point(num_requests=9))


# --- build_from_prompts: reading the ShareGPT stream ----------------------------------------------


class Stream:
    """A stream of ShareGPT-style items that counts how many were pulled."""

    def __init__(self, codec, prompts):
        encode, _ = codec
        self.items = [WorkItem(p, len(encode(p)), 4) for p in prompts]
        self.pulled = 0

    def __iter__(self):
        for item in self.items:
            self.pulled += 1
            yield item


def random_prompts(count, seed=11):
    rng = random.Random(seed)
    return [
        " ".join("".join(rng.choices("abcdefghijklmnop", k=rng.randint(3, 9))) for _ in range(5))
        for _ in range(count)
    ]


def test_build_from_prompts_grows_the_source_when_the_first_read_is_too_short(codec, monkeypatch):
    from bench.workloads import fixed_len

    monkeypatch.setattr(fixed_len, "SOURCE_MARGIN", 0.3)  # the first read cannot reach 10 prompts
    encode, decode = codec
    stream = Stream(codec, random_prompts(200))
    items, source_hash = fixed_len.build_from_prompts(
        stream,
        encode,
        decode,
        num_items=10,
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        seed=0,
    )
    assert len(items) == 10
    assert all(len(encode(item.prompt)) == PROMPT_TOKENS for item in items)
    first_read = 0.3 * 10 * PROMPT_TOKENS / (len(encode(stream.items[0].prompt)))
    assert stream.pulled > first_read + 1  # it retried with a longer source
    assert stream.pulled < 200  # and read no more than it needed
    assert len(source_hash) == 64


def test_build_from_prompts_skips_windows_that_fail_the_reencode_check(codec):
    from bench.workloads import fixed_len

    encode, decode = codec
    prompts = [f"w{i} café déjà naïve 日本語 résumé n{i * 7}" for i in range(80)]
    items, _ = fixed_len.build_from_prompts(
        Stream(codec, prompts),
        encode,
        decode,
        num_items=15,
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        seed=0,
    )
    assert len(items) == 15
    assert all(len(encode(item.prompt)) == PROMPT_TOKENS for item in items)


def test_build_from_prompts_says_when_the_sample_ran_out(codec):
    from bench.workloads import fixed_len

    encode, decode = codec
    stream = Stream(codec, random_prompts(3))
    with pytest.raises(FixedLenError, match="ran out"):
        fixed_len.build_from_prompts(
            stream,
            encode,
            decode,
            num_items=50,
            prompt_tokens=PROMPT_TOKENS,
            output_tokens=OUTPUT_TOKENS,
            seed=0,
        )
    assert stream.pulled == 3  # it read the whole stream and stopped
