"""Batched sampling: greedy, temperature, top-k, top-p, and the checks before any draw.

Every test builds logits whose right answer is known: a distinct maximum for the greedy
and truncation cases, and a closed-form distribution for the statistical ones. The
statistical tests draw many rows of one logit vector as one batch from one seeded
generator, so they run the whole stochastic pipeline once and compare frequencies with
the exact probabilities. Each tolerance carries the measurement it comes from.

The CPU cases run in the fast gate, the MPS cases (marker ``mps``) in the MPS gate and the CUDA
cases (marker ``cuda``) on the Kaggle T4. The ``device`` fixture is duplicated per test file on
purpose.
"""

import dataclasses
import itertools
import math

import pytest
import torch

from nanoserve.config import SamplingParams, default_dtype
from nanoserve.engine import SamplingMetadata, build_sampling_metadata, make_generator, sample
from nanoserve.engine import sampler as sampler_module
from nanoserve.engine.sampler import _truncate_sorted


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("mps", marks=pytest.mark.mps),
        pytest.param("cuda", marks=pytest.mark.cuda),
    ]
)
def device(request):
    return request.param


N_ROWS = 40_000
FP32_MAX = float(torch.finfo(torch.float32).max)
INT64_MAX = 2**63 - 1

# Each tolerance is the larger of ten times the measured deviation and five sigma of the
# binomial, sigma = sqrt(p (1 - p) / N_ROWS) at the most likely token, rounded up to one
# significant digit. The measurement is the largest absolute gap between a frequency and its
# exact probability for the seed the test uses, taken on an Apple M6 with torch 2.15.0 (the
# draws are deterministic there, so the test sees the measured value again). Each test also
# asserts that its wrong variant lies at least SEPARATION tolerances from the right answer.
SEPARATION = 4
# A "cuda" entry that is float("inf") (CUDA_PENDING) bounds nothing: the test records the measured
# deviation (a junit property "measure_sampler_<name>", D9) and a later commit sets the value by
# the rule above. The separation checks need a finite tolerance, so they run for the cuda case
# once it is set.
CUDA_PENDING = float("inf")


def record_deviation(record_property, name, deviations):
    """Record the largest of ``deviations`` as the junit property ``measure_sampler_<name>``.

    Every value must be finite before the maximum is taken (``max`` ignores NaN)."""
    assert all(math.isfinite(d) for d in deviations), deviations
    record_property(f"measure_sampler_{name}", max(deviations))


def assert_separated(wrong, expected, tolerance):
    """The wrong variant lies at least SEPARATION tolerances from the right answer (skipped
    while a measurement commit holds an infinite tolerance)."""
    if math.isinf(tolerance):
        return
    assert deviation(wrong, expected) > SEPARATION * tolerance


# TEMP_TOL. p = 0.506: sigma = sqrt(0.506 * 0.494 / 40000) = 0.00250, five sigma = 0.0125.
#   measured (seed 6151): cpu 0.00257 (ten times is 0.0257), mps 0.00135 (0.0135).
#   The temperature-ignored variant is 0.159 away: 5.3 tolerances on cpu, 7.9 on mps.
# cuda: measured 2.320885717703447e-3 (one run; Kaggle Tesla T4 (7, 5), torch 2.15.0+cu132,
#   Triton 3.9.0, driver 580.178.04); ten times is 0.0232..., so by the rule above 0.03; 4 *
#   0.03 = 0.12 is below the 0.159 distance of the temperature-ignored variant.
TEMP_TOL = {"cpu": 0.03, "mps": 0.02, "cuda": 0.03}
TEMP_ROW = [2.0, 1.0, 0.0, -50.0]
TEMP_SEED = 6151

# TOPK_TOL. Worst p = 0.668 for k = 2 (sigma 0.00235, five sigma 0.0118) and 0.423 for the
#   full vector (sigma 0.00247, five sigma 0.0123), over k = 2 and the four keep-everything
#   cases. measured (seed 7283): cpu 0.00176 (ten times is 0.0176), mps 0.00287 (0.0287).
#   The cut-ignored variant is 0.246 away: 12.3 tolerances on cpu, 8.2 on mps.
# cuda: measured 3.3186553143081388e-3 (one run; Kaggle Tesla T4 (7, 5), torch 2.15.0+cu132,
#   Triton 3.9.0, driver 580.178.04); ten times is 0.0332..., so by the rule above 0.04; 4 *
#   0.04 = 0.16 is below the 0.246 distance of the cut-ignored variant.
TOPK_TOL = {"cpu": 0.02, "mps": 0.03, "cuda": 0.04}
TOPK_ROW = [1.5, 0.3, 2.2, -0.4, 0.9, 1.1, -1.0]
TOPK_SEED = 7283

# TOPP_TOL. Worst p = 0.6875 for p = 0.6 (sigma 0.00232, five sigma 0.0116) and 0.55 for the
#   full vector (sigma 0.00249, five sigma 0.0124). measured (seed 3917): cpu 0.00248 (ten
#   times is 0.0248), mps 0.00175 (0.0175). The no-nucleus variant is 0.1375 away from the
#   two-token answer: 4.6 tolerances on cpu, 6.9 on mps; the one-token variant is 0.3125 away.
# cuda: measured 3.074999999999939e-3 with N_ROWS draws (one run; Kaggle Tesla T4 (7, 5), torch
#   2.15.0+cu132, Triton 3.9.0, driver 580.178.04), so R11 gave 4e-2, and 4 * 4e-2 = 0.16 is above
#   the 0.1375 distance of the no-nucleus variant. D9's fix is more samples, not a smaller
#   SEPARATION: the cuda case now draws TOPP_CUDA_DRAWS (4 times N_ROWS), which should roughly
#   halve the deviation. The value awaits the next T4 run (measurement form: inf), and
#   tests/test_tolerance_tables.py lists the table until then.
TOPP_TOL = {"cpu": 0.03, "mps": 0.02, "cuda": CUDA_PENDING}
TOPP_CUDA_DRAWS = 4 * N_ROWS
TOPP_ROW = [math.log(p) for p in (0.12, 0.55, 0.08, 0.25)]
TOPP_SEED = 3917

# THIRDS_TOL. p = 1/3: sigma = sqrt((1/3) (2/3) / 40000) = 0.00236, five sigma = 0.0118.
#   measured (seed 5501): cpu 0.00172 (ten times is 0.0172), mps 0.00457 (0.0457).
#   Dividing by the temperature of 1.0 instead of the huge one would give 0.598, 0.269 and
#   0.133 over the three kept ids (softmax of 2.0, 1.2 and 0.5), whose largest distance from
#   a third is 0.265: 13.2 tolerances on cpu, 5.3 on mps. Leaving the cut off would draw the
#   fourth id a quarter of the time, and the test asserts it is never drawn.
# cuda: measured 3.8416666666666877e-3 (one run; Kaggle Tesla T4 (7, 5), torch 2.15.0+cu132,
#   Triton 3.9.0, driver 580.178.04); ten times is 0.0384..., so by the rule above 0.04; 4 *
#   0.04 = 0.16 is below the 0.265 distance of the wrong temperature.
THIRDS_TOL = {"cpu": 0.02, "mps": 0.05, "cuda": 0.04}
THIRDS_ROW = [0.5, 2.0, -1.0, 1.2]
THIRDS_SEED = 5501


def rows_of(row, n, device, dtype=torch.float32):
    return torch.tensor(row, dtype=dtype).repeat(n, 1).to(device)


def draw_many(row, params, device, seed, n=N_ROWS):
    """Draw ``n`` tokens from one logit vector, as one batch from one seeded generator."""
    meta = build_sampling_metadata([params] * n, device)
    return sample(rows_of(row, n, device), meta, [make_generator(seed, device)] * n)


def frequencies(tokens, vocab):
    return torch.bincount(tokens.cpu(), minlength=vocab).double() / tokens.numel()


def exact_probs(row, temperature=1.0, keep=None):
    """The exact distribution: softmax of the scaled logits over the kept ids."""
    logits = torch.tensor(row, dtype=torch.float64) / temperature
    ids = list(range(len(row))) if keep is None else list(keep)
    probs = torch.zeros(len(row), dtype=torch.float64)
    probs[ids] = torch.softmax(logits[ids], dim=-1)
    return probs


def deviation(freq, expected):
    return (freq - expected).abs().max().item()


def state(generator_):
    return generator_.get_state().clone()


# Greedy ----------------------------------------------------------------------------------


def test_greedy_is_argmax_and_ignores_top_k_top_p_and_generator(device):
    logits = torch.tensor(
        [
            [0.3, 2.9, -1.0, 0.8, 1.7],
            [4.5, 0.1, 0.2, 3.9, 4.4],
            [-2.0, -3.0, -0.5, -4.0, -2.5],
        ],
        device=device,
    )
    params = [
        SamplingParams(temperature=0.0, top_k=1, top_p=0.01),
        SamplingParams(temperature=0.0, top_k=3, top_p=0.5),
        SamplingParams(temperature=0.0),
    ]
    meta = build_sampling_metadata(params, device)
    expected = [1, 0, 2]
    assert sample(logits, meta, [None, None, None]).tolist() == expected
    # A greedy row's generator is ignored, and it is not advanced either.
    g = make_generator(11, device)
    before = state(g)
    assert sample(logits, meta, [g, None, g]).tolist() == expected
    assert torch.equal(state(g), before)


def test_greedy_is_decided_by_is_greedy_alone(device):
    """A hand-built metadata with a positive temperature and ``is_greedy`` set is greedy.

    The logits are nearly flat, so a sampler that looked at the temperature would draw
    other tokens within a few rows.
    """
    n = 64
    logits = rows_of([0.10, 0.12, 0.11, 0.09, 0.13, 0.08], n, device)
    meta = SamplingMetadata(
        temperatures=torch.ones(n, dtype=torch.float32, device=device),
        top_k=torch.full((n,), -1, dtype=torch.int64, device=device),
        top_p=torch.ones(n, dtype=torch.float32, device=device),
        is_greedy=torch.ones(n, dtype=torch.bool, device=device),
    )
    assert sample(logits, meta, [None] * n).tolist() == [4] * n


# Temperature -----------------------------------------------------------------------------


def test_temperature_scales_the_distribution(device, record_property):
    freq = frequencies(
        draw_many(TEMP_ROW, SamplingParams(temperature=2.0), device, TEMP_SEED), len(TEMP_ROW)
    )
    expected = exact_probs(TEMP_ROW, temperature=2.0)
    measured = deviation(freq, expected)
    record_deviation(record_property, "temp", [measured])
    assert measured <= TEMP_TOL[device]
    # The temperature-ignored variant draws from softmax(TEMP_ROW), which is further from
    # the right answer than the tolerance by the factor asserted here.
    ignored = exact_probs(TEMP_ROW, temperature=1.0)
    assert_separated(ignored, expected, TEMP_TOL[device])


# Top-k and top-p -------------------------------------------------------------------------


def test_top_k_keeps_exactly_k_and_renormalizes(device, record_property):
    vocab = len(TOPK_ROW)
    freq = frequencies(draw_many(TOPK_ROW, SamplingParams(top_k=2), device, TOPK_SEED), vocab)
    expected = exact_probs(TOPK_ROW, keep=[2, 0])
    assert (freq[[1, 3, 4, 5, 6]] == 0).all()
    measured = [deviation(freq, expected)]
    assert measured[0] <= TOPK_TOL[device]
    # Ignoring the cut would give the full softmax, which is further away than the tolerance.
    assert_separated(exact_probs(TOPK_ROW), expected, TOPK_TOL[device])

    everything = exact_probs(TOPK_ROW)
    for k in (vocab, vocab + 1, 2**40, INT64_MAX):
        freq = frequencies(draw_many(TOPK_ROW, SamplingParams(top_k=k), device, TOPK_SEED), vocab)
        measured.append(deviation(freq, everything))
        assert measured[-1] <= TOPK_TOL[device], k
    record_deviation(record_property, "topk", measured)


def test_top_p_keeps_the_smallest_set_reaching_p(device, record_property):
    # The probabilities are 0.12, 0.55, 0.08, 0.25 for ids 0 to 3, so the descending
    # order is ids 1, 3, 0, 2.
    vocab = len(TOPP_ROW)
    cases = {
        0.6: exact_probs(TOPP_ROW, keep=[1, 3]),  # 0.55 is below 0.6, 0.80 reaches it
        0.5: exact_probs(TOPP_ROW, keep=[1]),  # 0.55 alone reaches 0.5
        1.0: exact_probs(TOPP_ROW),
        1e-9: exact_probs(TOPP_ROW, keep=[1]),
    }
    measured = []
    draws = TOPP_CUDA_DRAWS if device == "cuda" else N_ROWS
    for top_p, expected in cases.items():
        freq = frequencies(
            draw_many(TOPP_ROW, SamplingParams(top_p=top_p), device, TOPP_SEED, n=draws), vocab
        )
        measured.append(deviation(freq, expected))
        assert measured[-1] <= TOPP_TOL[device], top_p
        if top_p in (0.5, 1e-9):
            assert freq[1] == 1.0
    record_deviation(record_property, "topp", measured)
    # Keeping the nucleus matters: the full distribution is further from the two-token
    # answer than the tolerance.
    assert_separated(cases[1.0], cases[0.6], TOPP_TOL[device])
    assert_separated(cases[0.5], cases[0.6], TOPP_TOL[device])


def test_top_k_and_top_p_combine(device):
    """The nucleus is taken over the top-k survivors, not over the full distribution.

    The probabilities are 0.3, 0.4, 0.3. Top-k 2 keeps the 0.4 token and one 0.3 token,
    which renormalize to about 0.57 and 0.43. The 0.57 already reaches ``top_p`` 0.5, so
    only the 0.4 token survives. On the full distribution 0.4 is below 0.5 and a second
    token would stay.
    """
    row = [math.log(p) for p in (0.3, 0.4, 0.3)]
    tokens = draw_many(row, SamplingParams(top_k=2, top_p=0.5), device, 2087, n=2000)
    assert set(tokens.tolist()) == {1}


def test_temperature_is_applied_before_top_p(device):
    """Top-p cuts the tempered distribution, the order Hugging Face and vLLM use.

    ``TOPP_ROW`` has probabilities 0.55, 0.25, 0.12, 0.08 (ids 1, 3, 0, 2 in descending
    order). At temperature 0.5 the squared probabilities are 0.3025, 0.0625, 0.0144 and
    0.0064, which sum to 0.3858, so the top token has mass 0.784, already at least ``top_p``
    0.6, and only id 1 may be drawn. If the cut were made on the untempered distribution
    first (0.55 is below 0.6, so ids 1 and 3 stay) and the division came after, id 3 would be
    drawn with probability 0.0625 / (0.3025 + 0.0625) = 0.171 per row, and the untempered
    chance of id 3 is 0.25 / 0.80 = 0.3125. Over 2000 rows, never seeing id 3 under that
    order has probability 0.829 ** 2000, which is below 1e-160.
    """
    params = SamplingParams(temperature=0.5, top_p=0.6)
    tokens = draw_many(TOPP_ROW, params, device, TOPP_SEED, n=2000)
    assert set(tokens.tolist()) == {1}


def test_truncate_sorted_masks(device):
    def run(logits, top_k, top_p):
        logits = torch.tensor(logits, dtype=torch.float32, device=device)
        k = torch.tensor(top_k, dtype=torch.int64, device=device)
        p = torch.tensor(top_p, dtype=torch.float32, device=device)
        return torch.isfinite(_truncate_sorted(logits, k, p)).tolist()

    # Probabilities 0.5, 0.5 - 1e-9 and 1e-9: the exclusive cumulative sum reaches 1.0 at the
    # tail in float32, so the cut would drop it, and top_p of 1.0 skips the cut.
    tail = [[math.log(0.5), math.log(0.5 - 1e-9), math.log(1e-9)]]
    assert run(tail, [-1], [1.0]) == [[True, True, True]]
    assert run(tail, [-1], [1e-9]) == [[True, False, False]]

    # Two exact halves: the exclusive cumulative sum before the second is exactly 0.5, so
    # top_p of 0.5 is reached (the comparison is "at least") and one token stays, while a
    # hair above 0.5 keeps both.
    halves = [[0.0, 0.0, -50.0]]
    assert run(halves, [-1], [0.5]) == [[True, False, False]]
    assert run(halves, [-1], [0.51]) == [[True, True, False]]

    # The first entry survives even a top_p of zero, so a row never becomes empty.
    assert run(halves, [-1], [0.0]) == [[True, False, False]]

    # Top-k keeps k entries by rank, and ties do not change the count. Zero and negative
    # values disable the cut.
    ties = [[1.0, 1.0, 1.0, 1.0, 0.0]]
    assert sum(run(ties, [2], [1.0])[0]) == 2
    assert sum(run(ties, [4], [1.0])[0]) == 4
    assert sum(run(ties, [0], [1.0])[0]) == 5
    assert sum(run(ties, [-3], [1.0])[0]) == 5

    # Rows are independent, and the first entry is never removed.
    rows = [[2.0, 1.0, 0.0, -1.0]] * 3
    assert run(rows, [1, 3, -1], [1.0, 1.0, 1e-9]) == [
        [True, False, False, False],
        [True, True, True, False],
        [True, False, False, False],
    ]


# Overflow and temperature extremes -------------------------------------------------------


def test_scaling_overflow_is_clamped_not_nan(device):
    n = 64
    params = [SamplingParams(temperature=1e-5)] * n
    meta = build_sampling_metadata(params, device)
    logits = rows_of([1e34, 0.0, -1e34, 5.0], n, device)
    tokens = sample(logits, meta, [make_generator(41, device)] * n)
    assert tokens.tolist() == [0] * n


def test_negative_scaling_overflow_keeps_masked_entries_masked(device):
    """Dividing by a tiny temperature never draws an entry far below the maximum or masked.

    Row ``[1e34, 9e33, 0]`` at temperature 1e-5: each row's maximum is subtracted first, so
    the entries become 0, -1e33 and -1e34, and dividing by 1e-5 gives 0, -1e38 (finite) and
    -1e39 (overflows to -inf). The softmax of ``[0, -1e38, -inf]`` is ``[1, 0, 0]``, so
    token 0 is drawn every time.

    Row ``[-1e34, -1e34, -inf, -2e34]``: the two maxima tie at 0, the masked entry stays
    ``-inf``, and ``-2e34`` becomes -1e34 and then -inf. Only the tied tokens 0 and 1 can be
    drawn, and 600 draws show both.
    """
    n = 600
    meta = build_sampling_metadata([SamplingParams(temperature=1e-5)] * n, device)
    gens = [make_generator(43, device)] * n
    tokens = sample(rows_of([1e34, 9e33, 0.0], n, device), meta, gens)
    assert tokens.tolist() == [0] * n

    tokens = sample(rows_of([-1e34, -1e34, -math.inf, -2e34], n, device), meta, gens)
    assert set(tokens.tolist()) == {0, 1}


def test_temperature_below_float32_range_acts_as_the_minimum(device):
    """A temperature of 1e-50 is stored as 0.0, and the sampler clamps it before dividing.

    Without the clamp the logit 0.0 would turn into 0 / 0, which is NaN.
    """
    n = 64
    meta = build_sampling_metadata([SamplingParams(temperature=1e-50)] * n, device)
    assert meta.temperatures.tolist() == [0.0] * n
    logits = rows_of([0.0, 0.7, -0.4, 0.3], n, device)
    tokens = sample(logits, meta, [make_generator(45, device)] * n)
    assert tokens.tolist() == [1] * n


def test_huge_temperature_is_uniform_not_nan(device, record_property):
    params = SamplingParams(temperature=1e300, top_k=3)
    meta = build_sampling_metadata([params], device)
    assert meta.temperatures.dtype is torch.float32
    assert torch.isfinite(meta.temperatures).all()
    assert meta.temperatures.item() == FP32_MAX

    freq = frequencies(draw_many(THIRDS_ROW, params, device, THIRDS_SEED), len(THIRDS_ROW))
    # The three highest logits are ids 1, 3 and 0, each drawn about a third of the time.
    expected = exact_probs([0.0] * 4, keep=[1, 3, 0])
    assert freq[2] == 0
    measured = deviation(freq, expected)
    record_deviation(record_property, "thirds", [measured])
    assert measured <= THIRDS_TOL[device]
    # Dividing by the temperature of 1.0 instead would be further away than the tolerance.
    wrong = exact_probs(THIRDS_ROW, keep=[1, 3, 0])
    assert_separated(wrong, expected, THIRDS_TOL[device])


def test_tiny_temperature_is_nearly_greedy(device):
    n = 200
    meta = build_sampling_metadata([SamplingParams(temperature=1e-7)] * n, device)
    logits = rows_of([0.2, 1.2, 0.7, -0.3, 0.9], n, device)
    tokens = sample(logits, meta, [make_generator(53, device)] * n)
    assert tokens.tolist() == [1] * n


# Batches and shapes ----------------------------------------------------------------------


def test_mixed_batch_rows_use_their_own_parameters(device):
    """Each row gets its own parameters, and top-k and top-p cannot be swapped unnoticed.

    Rows 2 and 3 have four close logits and two far below, so a draw is spread evenly over
    the kept ids. Row 2 has top-k 2 and keeps ids 0 and 1. Row 3 has top-p 0.6: the four
    probabilities are about 0.29, 0.26, 0.24 and 0.21, the mass before the third is about
    0.55 and before the fourth about 0.79, so it keeps ids 0, 1 and 2. If the two rows
    exchanged their top-k and top-p, row 2 would draw three ids and row 3 two, and the sets
    of drawn ids over the steps below would differ.
    """
    logits = torch.tensor(
        [
            [0.1, 0.2, 0.0, 0.3, 2.0, 0.4],  # greedy: argmax 4 whatever top-k and top-p say
            [0.0, 60.0, 0.5, 0.2, 0.1, 0.3],  # pure temperature, gap far above the noise
            [1.0, 0.9, 0.8, 0.7, -9.0, -9.5],  # top-k 2: ids 0 and 1
            [0.5, 0.4, 0.3, 0.2, -9.0, -9.5],  # top-p 0.6: ids 0, 1 and 2
            [3.0, 0.1, 0.2, 0.3, 0.0, 0.4],  # greedy: argmax 0
        ],
        device=device,
    )
    params = [
        SamplingParams(temperature=0.0, top_k=3, top_p=0.4),
        SamplingParams(temperature=0.5),
        SamplingParams(temperature=1.0, top_k=2),
        SamplingParams(temperature=1.0, top_p=0.6),
        SamplingParams(temperature=0.0),
    ]
    meta = build_sampling_metadata(params, device)
    shared = make_generator(59, device)
    other = make_generator(61, device)
    for gens in ([None, shared, shared, shared, None], [None, shared, other, shared, None]):
        drawn = {2: set(), 3: set()}
        for _ in range(60):
            tokens = sample(logits, meta, gens).tolist()
            assert [tokens[i] for i in (0, 1, 4)] == [4, 1, 0]
            drawn[2].add(tokens[2])
            drawn[3].add(tokens[3])
        assert drawn == {2: {0, 1}, 3: {0, 1, 2}}


def test_zero_rows_returns_empty_long_tensor(device):
    logits = torch.empty(0, 5, device=device)
    meta = build_sampling_metadata([], device)
    out = sample(logits, meta, [])
    assert out.shape == (0,)
    assert out.dtype is torch.int64
    assert out.device.type == device


def test_output_dtype_and_device(device):
    logits = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.5, 0.2, 0.9]], device=device)
    params = [SamplingParams(temperature=0.0), SamplingParams(), SamplingParams(top_k=2)]
    g = make_generator(67, device)
    out = sample(logits, build_sampling_metadata(params, device), [None, g, g])
    assert out.dtype is torch.int64
    assert out.shape == (3,)
    assert out.device == logits.device


def test_bf16_logits_equal_their_float32_upcast(device):
    if device == "cuda":
        pytest.skip("BF16 is not tested on the T4 (no native BF16); the A100 run of S11 covers it")
    if device == "mps" and default_dtype("mps") is not torch.bfloat16:
        pytest.skip("BF16 is not available on this MPS build")
    n = 64
    cpu = torch.Generator().manual_seed(5)
    # Distinct multiples of 0.25, exact in BF16, so the greedy rows have no ties.
    values = torch.stack([torch.randperm(9, generator=cpu) for _ in range(n)]).float() * 0.25 - 1.0
    bf16 = values.to(torch.bfloat16).to(device)
    assert torch.equal(bf16.float(), values.to(device))
    params = [SamplingParams(temperature=0.0)] * 16 + [
        SamplingParams(temperature=0.7, top_k=5, top_p=0.9)
    ] * (n - 16)
    meta = build_sampling_metadata(params, device)
    low = sample(bf16, meta, [None] * 16 + [make_generator(71, device)] * (n - 16))
    high = sample(bf16.float(), meta, [None] * 16 + [make_generator(71, device)] * (n - 16))
    assert torch.equal(low, high)


@pytest.mark.cuda
def test_sampler_fp16_logits_on_cuda():
    """FP16 logits on the T4 come back as an int64 vector on the same device; the sampler works
    on their float32 upcast, so a seeded draw equals the draw on the upcast and repeats."""
    n, vocab = 32, 257
    cpu = torch.Generator().manual_seed(17)
    # Distinct multiples of 0.125 in a range that FP16 holds exactly, so greedy rows have no ties.
    values = torch.stack([torch.randperm(vocab, generator=cpu) for _ in range(n)]).float()
    logits = (values * 0.125 - 16.0).half().to("cuda")
    assert logits.dtype is torch.float16
    params = [SamplingParams(temperature=0.0)] * 8 + [
        SamplingParams(temperature=0.7, top_k=20, top_p=0.9)
    ] * (n - 8)
    meta = build_sampling_metadata(params, "cuda")

    def draw(rows):
        return sample(rows, meta, [None] * 8 + [make_generator(77, "cuda")] * (n - 8))

    first = draw(logits)
    assert first.dtype is torch.int64
    assert first.shape == (n,)
    assert first.device.type == "cuda"
    assert torch.equal(first[:8], logits[:8].argmax(dim=-1))
    assert torch.equal(draw(logits), first)  # a fresh generator with the same seed repeats
    assert torch.equal(draw(logits.float()), first)  # the upcast is what the sampler draws from
    top20 = torch.topk(logits.float(), 20, dim=-1).indices
    assert (top20[8:] == first[8:].unsqueeze(1)).any(dim=1).all()  # top_k=20 was honoured


def test_realistic_vocab_size(device):
    vocab = 151936
    cpu = torch.Generator().manual_seed(9)
    logits = torch.randn(3, vocab, generator=cpu).to(device)
    top5 = torch.topk(logits, 5, dim=-1).indices.cpu()
    meta = build_sampling_metadata([SamplingParams(top_k=5)] * 3, device)
    g = make_generator(73, device)
    for _ in range(10):
        tokens = sample(logits, meta, [g] * 3).cpu()
        for row in range(3):
            assert tokens[row].item() in top5[row].tolist()


# Validation before any draw --------------------------------------------------------------


@pytest.mark.parametrize("bad", ["nan", "inf", "all_neg_inf"])
@pytest.mark.parametrize("greedy_bad", [True, False], ids=["greedy-row", "stochastic-row"])
def test_non_finite_logits_raise_without_consuming_generators(device, bad, greedy_bad):
    good = [0.2, 1.1, 0.4, 0.9]
    bad_row = {
        "nan": [0.2, math.nan, 0.4, 0.9],
        "inf": [0.2, math.inf, 0.4, 0.9],
        "all_neg_inf": [-math.inf] * 4,
    }[bad]
    logits = torch.tensor([good, bad_row, good], device=device)
    params = [
        SamplingParams(),
        SamplingParams(temperature=0.0) if greedy_bad else SamplingParams(),
        SamplingParams(),
    ]
    meta = build_sampling_metadata(params, device)
    g = make_generator(79, device)
    other = make_generator(83, device)
    gens = [g, None if greedy_bad else g, other]
    before = state(g), state(other)
    with pytest.raises(ValueError, match="row 1"):
        sample(logits, meta, gens)
    assert torch.equal(state(g), before[0])
    assert torch.equal(state(other), before[1])


def test_some_negative_infinity_with_a_finite_maximum_is_accepted(device):
    logits = torch.tensor(
        [[-math.inf, 1.0, -math.inf, 0.5], [0.0, -math.inf, -math.inf, -math.inf]]
    )
    meta = build_sampling_metadata([SamplingParams(), SamplingParams(temperature=0.0)], device)
    out = sample(logits.to(device), meta, [make_generator(89, device), None])
    assert out[0].item() in (1, 3)
    assert out[1].item() == 0


@pytest.mark.parametrize("field", ["temperatures", "top_p"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("greedy_bad", [True, False], ids=["greedy-row", "stochastic-row"])
def test_non_finite_temperature_or_top_p_raises_without_consuming_generators(
    device, field, value, greedy_bad
):
    """A hand-built metadata can hold NaN or infinity; ``sample`` rejects it before any draw.

    Only NaN and infinity are rejected here (negative temperatures have their own case): a greedy row's temperature of 0.0 and a stochastic
    row's clamped float32 temperature are accepted (see the tests for those). An infinite
    temperature in a stochastic row used to be clamped to the float32 maximum; it is now an
    error, because it can only come from a hand-built metadata.
    """
    params = [SamplingParams(), SamplingParams(temperature=0.0) if greedy_bad else SamplingParams()]
    base = build_sampling_metadata(params + [SamplingParams()], device)
    column = getattr(base, field).clone()
    column[1] = value
    meta = dataclasses.replace(base, **{field: column})
    logits = rows_of([0.2, 1.1, 0.4, 0.9], 3, device)
    g, other = make_generator(101, device), make_generator(103, device)
    before = state(g), state(other)
    with pytest.raises(ValueError, match="row 1"):
        sample(logits, meta, [g, None if greedy_bad else g, other])
    assert torch.equal(state(g), before[0])
    assert torch.equal(state(other), before[1])


def bad_cases(device):
    """Each case is ``(logits, meta, generators)`` that must be rejected, plus the live generators."""
    g, g2 = make_generator(97, device), make_generator(98, device)
    logits = torch.tensor([[0.2, 1.1, 0.4, 0.9, 0.0]] * 3, device=device)
    meta = build_sampling_metadata([SamplingParams(temperature=0.8)] * 3, device)
    gens = [g] * 3
    elsewhere = "meta" if device == "cpu" else "cpu"
    wrong_place = SamplingMetadata(
        temperatures=torch.empty(3, dtype=torch.float32, device=elsewhere),
        top_k=torch.empty(3, dtype=torch.int64, device=elsewhere),
        top_p=torch.empty(3, dtype=torch.float32, device=elsewhere),
        is_greedy=torch.empty(3, dtype=torch.bool, device=elsewhere),
    )
    negative = meta.temperatures.clone()
    negative[1] = -1.0
    mixed = build_sampling_metadata(
        [SamplingParams(temperature=0.0), SamplingParams(), SamplingParams()], device
    )
    cases = {
        "logits-1d": (logits[0], meta, gens),
        "logits-3d": (logits.unsqueeze(0), meta, gens),
        "logits-integer": (logits.long(), meta, gens),
        "no-vocabulary": (logits[:, :0], meta, gens),
        "temperatures-length": (
            logits,
            dataclasses.replace(meta, temperatures=meta.temperatures[:2]),
            gens,
        ),
        "top-k-length": (logits, dataclasses.replace(meta, top_k=meta.top_k[:2]), gens),
        "top-p-2d": (logits, dataclasses.replace(meta, top_p=meta.top_p.unsqueeze(1)), gens),
        "is-greedy-length": (
            logits,
            dataclasses.replace(meta, is_greedy=torch.cat([meta.is_greedy, meta.is_greedy])),
            gens,
        ),
        "temperatures-dtype": (
            logits,
            dataclasses.replace(meta, temperatures=meta.temperatures.half()),
            gens,
        ),
        "top-k-dtype": (logits, dataclasses.replace(meta, top_k=meta.top_k.int()), gens),
        "top-p-dtype": (logits, dataclasses.replace(meta, top_p=meta.top_p.half()), gens),
        "is-greedy-dtype": (
            logits,
            dataclasses.replace(meta, is_greedy=meta.is_greedy.to(torch.uint8)),
            gens,
        ),
        "temperatures-negative": (
            logits,
            dataclasses.replace(meta, temperatures=negative),
            gens,
        ),
        "meta-device": (logits, wrong_place, gens),
        "generators-short": (logits, meta, [g, g]),
        "generators-long": (logits, meta, [g, g, g, g]),
        "stochastic-row-without-generator": (logits, mixed, [None, g, None]),
        "generator-not-a-generator": (logits, meta, [g, g, 7]),
    }
    if device == "cpu":
        # A finite float64 value outside the float32 range becomes infinity after the upcast,
        # and an earlier generator group would already have drawn when the second row fails.
        # MPS has no float64, so this case exists on the CPU only.
        wide = torch.tensor([[0.1, 0.5, 0.2], [1e300, 0.0, -1.0]], dtype=torch.float64)
        two = build_sampling_metadata([SamplingParams(), SamplingParams()], device)
        cases["logits-float64"] = (wide, two, [g, g2])
    if device in ("mps", "cuda"):  # a CPU generator with logits on the accelerator
        cases["generator-on-the-wrong-device"] = (logits, meta, [g, torch.Generator("cpu"), g])
    return [g, g2], cases


def bad_case_ids():
    return [*bad_cases("cpu")[1], "generator-on-the-wrong-device"]


@pytest.mark.parametrize("case", bad_case_ids())
def test_bad_inputs_rejected_before_any_draw(device, case):
    live, cases = bad_cases(device)
    if case not in cases:
        pytest.skip("this case cannot be built on this device")
    logits, meta, gens = cases[case]
    before = [state(g) for g in live]
    with pytest.raises(ValueError):
        sample(logits, meta, gens)
    for g, was in zip(live, before, strict=True):
        assert torch.equal(state(g), was)


# Packing ---------------------------------------------------------------------------------


def test_build_sampling_metadata_packs_in_row_order(device):
    params = [
        SamplingParams(temperature=0.75, top_k=40, top_p=0.9),
        SamplingParams(temperature=0.0, top_k=-1, top_p=1.0),
        SamplingParams(temperature=1.5, top_k=INT64_MAX, top_p=0.25),
        SamplingParams(temperature=1e-7),
        SamplingParams(temperature=1e-50),
    ]
    meta = build_sampling_metadata(params, device)
    assert meta.temperatures.dtype is torch.float32
    assert meta.top_k.dtype is torch.int64
    assert meta.top_p.dtype is torch.float32
    assert meta.is_greedy.dtype is torch.bool
    for tensor in (meta.temperatures, meta.top_k, meta.top_p, meta.is_greedy):
        assert tensor.shape == (5,)
        assert tensor.device.type == device
    assert meta.temperatures[:3].tolist() == pytest.approx([0.75, 0.0, 1.5])
    assert meta.top_k.tolist() == [40, -1, INT64_MAX, -1, -1]
    assert meta.top_p[:3].tolist() == pytest.approx([0.9, 1.0, 0.25])
    # Only a temperature of exactly zero is greedy; 1e-7 and 1e-50 are stochastic.
    assert meta.is_greedy.tolist() == [False, True, False, False, False]
    # A temperature too small for float32 is stored as 0.0, and the sampler clamps it.
    assert meta.temperatures[4].item() == 0.0

    empty = build_sampling_metadata([], device)
    assert empty.temperatures.shape == (0,)
    assert empty.temperatures.dtype is torch.float32
    assert empty.top_k.dtype is torch.int64
    assert empty.top_p.dtype is torch.float32
    assert empty.is_greedy.dtype is torch.bool


# Seeds and generators --------------------------------------------------------------------
#
# A stream is the whole sequence of 12 tokens a generator produces over 12 sampling steps. The
# tests below compare whole streams, never one draw, so that a wrong generator cannot pass by
# luck. The logits row of every step has 64 distinct values (checked in
# test_seed_stream_data_is_distinct_and_spread). The seeded request draws with SEEDED
# (temperature 0.9, top_k 48, top_p 0.85) in every test except the 151936-column test, which
# uses temperature 0.9, top_k -1 and top_p 0.9. The engine-wiring test gives its seeded
# requests SEEDED's temperature, top_k and top_p, and its unseeded requests their own.
# COLLISION_BOUND is the largest probability any single token has in any of the seeded
# request's distributions after truncation; two streams from different generators agree at
# one step with probability at most that value (the sum over tokens of p_i * q_i is at most
# the largest p_i), so they agree over all 12 steps with probability at most
# COLLISION_BOUND ** 12, which is 1e-12 for a bound of 0.1. The bound is measured, not
# assumed: test_seed_stream_data_is_distinct_and_spread checks it for the 12 rows every
# 64-column stream uses and for the rows of the wiring test's seeded requests, and the
# 151936-column test checks it for its own 12 rows with its own parameters. The comments
# below quote the arithmetic.

STEPS = 12
SEEDED_SEED = 7
SEEDED = SamplingParams(temperature=0.9, top_k=48, top_p=0.85)
COLLISION_BOUND = 0.1


def step_row(step, vocab=64, scale=0.5):
    """The seeded request's logits at ``step``: a fresh row each step, the same for any layout."""
    g = torch.Generator().manual_seed(5000 + step)
    return torch.randn(vocab, generator=g) * scale


def seeded_stream(gen, device, params=SEEDED, steps=STEPS, vocab=64):
    meta = build_sampling_metadata([params], device)
    return [
        sample(step_row(step, vocab).unsqueeze(0).to(device), meta, [gen]).item()
        for step in range(steps)
    ]


def max_token_probability(row, params):
    """The largest probability of any token in the distribution ``sample`` draws from."""
    sorted_row = torch.sort(row, descending=True).values
    scaled = (sorted_row / params.temperature).unsqueeze(0)
    top_k = torch.tensor([params.top_k])
    top_p = torch.tensor([params.top_p], dtype=torch.float32)
    return torch.softmax(_truncate_sorted(scaled, top_k, top_p), dim=-1).max().item()


WIRING_STEPS = 6
WIRING_SEEDED_IDS = ("seven", "zero")


def wiring_row(request_id, step):
    """The engine-wiring test's logits row for ``request_id`` at ``step``."""
    return step_row(sum(map(ord, request_id)) * 31 + step)


def test_seed_stream_data_is_distinct_and_spread():
    for step in range(STEPS):
        row = step_row(step)
        assert row.unique().numel() == 64
        assert max_token_probability(row, SEEDED) <= COLLISION_BOUND
    # The rows of the wiring test's seeded requests.
    for request_id in WIRING_SEEDED_IDS:
        for step in range(WIRING_STEPS):
            row = wiring_row(request_id, step)
            assert row.unique().numel() == 64
            assert max_token_probability(row, SEEDED) <= COLLISION_BOUND
    # The real-vocabulary rows are spread much thinner than that.
    assert max_token_probability(step_row(0, vocab=151936), SEEDED) <= COLLISION_BOUND


def test_seed_zero_is_honored(device):
    # The reference skipped `if config.seed:` for seed 0 and left the generator on its
    # default state; a fresh generator's initial seed is not 0, so its stream differs.
    # Two streams agree over all 12 steps with probability at most COLLISION_BOUND ** 12,
    # which is 1e-12 with a bound of 0.1.
    zero = make_generator(0, device)
    assert zero.initial_seed() == 0
    assert torch.equal(zero.get_state(), torch.Generator(device).manual_seed(0).get_state())
    expected = seeded_stream(torch.Generator(device).manual_seed(0), device)
    assert seeded_stream(zero, device) == expected
    assert seeded_stream(make_generator(0, device), device) == expected

    assert torch.Generator(device).initial_seed() != 0
    assert seeded_stream(make_generator(0, device), device) != seeded_stream(
        torch.Generator(device), device
    )
    assert seeded_stream(make_generator(0, device), device) != seeded_stream(
        make_generator(1, device), device
    )

    params = SamplingParams(seed=0)
    assert params.seed is not None
    assert params.seed == 0


@pytest.mark.parametrize(
    ("negative", "wrapped"), [(-1, 2**64 - 1), (-5, 2**64 - 5), (-(2**63), 2**63)]
)
def test_negative_seeds_equal_wrapped_seeds(device, negative, wrapped):
    # abs(seed) would seed with 1 or 5 instead of the wrapped value. For -2**63 the absolute
    # value is the wrapped value, so that case cannot tell the two apart and is skipped here.
    gen = make_generator(negative, device)
    assert gen.initial_seed() == wrapped
    assert torch.equal(gen.get_state(), make_generator(wrapped, device).get_state())
    assert seeded_stream(gen, device) == seeded_stream(make_generator(wrapped, device), device)
    if abs(negative) != wrapped:
        assert seeded_stream(make_generator(negative, device), device) != seeded_stream(
            make_generator(abs(negative), device), device
        )


@pytest.mark.parametrize("bad", [2**64, -(2**63) - 1, True, False, 1.5, 0.0, None, "7"])
def test_make_generator_rejects_bad_seeds(bad):
    with pytest.raises(ValueError, match="seed"):
        make_generator(bad, "cpu")


def test_make_generator_accepts_the_range_edges():
    assert make_generator(2**64 - 1, "cpu").initial_seed() == 2**64 - 1
    assert make_generator(-(2**63), "cpu").initial_seed() == 2**63


# Layouts for the batch-invariance tests. "target" is the seeded request (seed SEEDED_SEED);
# every other entry is a neighbour: a greedy row, a row that shares generator number
# ``gid`` with the other rows of that number, or a row with a seeded generator of its own.
NEIGHBOUR_A = SamplingParams(temperature=1.4, top_k=5, top_p=0.5)
NEIGHBOUR_B = SamplingParams(temperature=0.3)
NEIGHBOUR_C = SamplingParams(temperature=2.0, top_k=-1, top_p=1.0)
NEIGHBOUR_D = SamplingParams(temperature=0.9, top_k=48, top_p=0.85)
GREEDY = SamplingParams(temperature=0.0)

LAYOUTS = {
    "alone": [("target",)],
    "row_0_of_5": [
        ("target",),
        ("own", 11, NEIGHBOUR_A),
        ("own", 12, NEIGHBOUR_B),
        ("own", 13, NEIGHBOUR_C),
        ("own", 14, NEIGHBOUR_D),
    ],
    "last_of_5": [
        ("own", 11, NEIGHBOUR_A),
        ("own", 12, NEIGHBOUR_B),
        ("own", 13, NEIGHBOUR_C),
        ("own", 14, NEIGHBOUR_D),
        ("target",),
    ],
    "among_greedy_rows": [("greedy",), ("greedy",), ("target",), ("greedy",), ("greedy",)],
    "among_rows_sharing_a_generator": [
        ("shared", 1, NEIGHBOUR_A),
        ("shared", 1, NEIGHBOUR_B),
        ("target",),
        ("shared", 1, NEIGHBOUR_C),
        ("shared", 2, NEIGHBOUR_D),
    ],
    "neighbour_with_the_same_params_and_another_seed": [("own", 8, SEEDED), ("target",)],
    "nine_mixed_rows": [
        ("shared", 1, NEIGHBOUR_B),
        ("greedy",),
        ("own", 15, NEIGHBOUR_A),
        ("target",),
        ("shared", 1, NEIGHBOUR_C),
        ("shared", 2, NEIGHBOUR_D),
        ("greedy",),
        ("own", 16, NEIGHBOUR_D),
        ("shared", 2, NEIGHBOUR_A),
    ],
}


def run_layout(layout, device, vocab, target):
    """Sample ``STEPS`` steps of ``layout`` and return the target row's whole token stream.

    The neighbours' logits rows are different tensors at every step and every position, while
    the target's row at a step is the same in every layout. Generators are created once and
    reused across steps, as the engine will.
    """
    params, gens, shared, at = [], [], {}, None
    for i, entry in enumerate(layout):
        if entry[0] == "target":
            at = i
            params.append(target)
            gens.append(make_generator(SEEDED_SEED, device))
        elif entry[0] == "greedy":
            params.append(GREEDY)
            gens.append(None)
        elif entry[0] == "shared":
            if entry[1] not in shared:
                shared[entry[1]] = make_generator(40 + entry[1], device)
            params.append(entry[2])
            gens.append(shared[entry[1]])
        else:
            params.append(entry[2])
            gens.append(make_generator(entry[1], device))
    meta = build_sampling_metadata(params, device)

    stream = []
    for step in range(STEPS):
        rows = []
        for i in range(len(layout)):
            if i == at:
                rows.append(step_row(step, vocab))
            else:
                other = torch.Generator().manual_seed(10_000 + 100 * step + i)
                rows.append(torch.randn(vocab, generator=other) * 0.8)
        logits = torch.stack(rows).to(device)
        stream.append(sample(logits, meta, gens)[at].item())
    return stream


def check_layouts(device, vocab, target):
    alone = run_layout(LAYOUTS["alone"], device, vocab, target)
    # A wrong generator is visible: another seed's stream differs from seed 7's over all 12
    # steps, except with probability at most COLLISION_BOUND ** 12, which is 1e-12 for 0.1.
    wrong = seeded_stream(make_generator(SEEDED_SEED + 1, device), device, target, vocab=vocab)
    assert wrong != alone
    for name, layout in LAYOUTS.items():
        assert run_layout(layout, device, vocab, target) == alone, name


def test_seeded_row_is_batch_invariant(device):
    # top_p is below 1 on the seeded row. At 64 columns the cumulative sums of this row agree
    # between batch sizes on both devices (measured through the 12 steps of every layout); the
    # next test covers the real vocabulary.
    check_layouts(device, 64, SEEDED)


def test_seeded_row_is_batch_invariant_at_real_vocab_size(device):
    # At 151936 columns a cumulative sum of one row inside a batch of rows differs from the
    # row alone on MPS by about 4e-7 (Apple MPS, torch 2.15.0, rows of 151936: the softmax of
    # sorted normal logits of scale 1, one row alone against batches of 2 to 16; rows of another
    # scale were measured at the same order), which is why each generator group runs its own
    # sort and cumulative sum. This test checks the guarantee a
    # request sees at the real size; it does not guard that per-group pipeline, because a
    # flip needs a draw to land on a token whose mass is below that rounding error, which a
    # 12-step stream almost never does. The spy test
    # (test_each_generator_group_runs_the_whole_pipeline_on_its_own_slice) guards it. The cut
    # is over the whole vocabulary here (no top_k) with top_p below 1.
    target = SamplingParams(temperature=0.9, top_k=-1, top_p=0.9)
    for step in range(STEPS):
        assert max_token_probability(step_row(step, vocab=151936), target) <= COLLISION_BOUND
    check_layouts(device, 151936, target)


def test_each_generator_group_runs_the_whole_pipeline_on_its_own_slice(device, monkeypatch):
    # A flip caused by a batch-dependent cumulative sum needs the draw to land on a token
    # whose mass is below that sum's rounding error, so a 12-step stream almost never shows
    # it. This test sees the cause directly: the truncation step receives exactly the rows of
    # one generator at a time, in order of first appearance. It is coupled to
    # ``_truncate_sorted`` being called once per group: skipping truncation for a group would
    # break it on purpose.
    seen = []
    original = sampler_module._truncate_sorted

    def spy(sorted_logits, top_k, top_p):
        seen.append(sorted_logits.shape[0])
        return original(sorted_logits, top_k, top_p)

    monkeypatch.setattr(sampler_module, "_truncate_sorted", spy)
    a, b, c = (make_generator(s, device) for s in (21, 22, 23))
    params = [SEEDED, NEIGHBOUR_A, SEEDED, GREEDY, NEIGHBOUR_B, SEEDED]
    gens = [a, b, a, None, c, b]
    meta = build_sampling_metadata(params, device)
    logits = torch.randn(6, 64, generator=torch.Generator().manual_seed(81)).to(device)
    sample(logits, meta, gens)
    assert seen == [2, 2, 1]


def test_seeded_streams_are_reproducible_and_advance(device):
    # Different seeds agree over 12 steps with probability at most COLLISION_BOUND ** 12,
    # which is 1e-12 for 0.1.
    first = seeded_stream(make_generator(SEEDED_SEED, device), device)
    assert len(first) == STEPS
    assert seeded_stream(make_generator(SEEDED_SEED, device), device) == first
    assert seeded_stream(make_generator(SEEDED_SEED + 1, device), device) != first

    # The same logits row at every step: a stream that does not advance would repeat one
    # token. A constant stream has probability at most COLLISION_BOUND ** 11, 1e-11 for 0.1.
    gen = make_generator(SEEDED_SEED, device)
    meta = build_sampling_metadata([SEEDED], device)
    row = step_row(0).unsqueeze(0).to(device)
    tokens, states = [], [state(gen)]
    for _ in range(STEPS):
        tokens.append(sample(row, meta, [gen]).item())
        states.append(state(gen))
    assert len(set(tokens)) > 1
    for before, after in itertools.pairwise(states):
        assert not torch.equal(before, after)


def check_shared_generator_on_cuda(meta, singles):
    """What CUDA does guarantee for rows that share a generator: the same seed gives the same
    batched draws on every run, the first row of a fresh batched call is the first row of a fresh
    one-row call, and a batched call advances the shared generator."""

    def batched_run():
        gen = make_generator(61, "cuda")
        draws = []
        for step in range(STEPS):
            logits = torch.stack([step_row(step + 100 * i) for i in range(4)]).to("cuda")
            before = state(gen)
            draws.append(sample(logits, meta, [gen] * 4).tolist())
            assert not torch.equal(state(gen), before), step  # the generator was advanced
        return draws

    first = batched_run()
    assert batched_run() == first
    logits = torch.stack([step_row(100 * i) for i in range(4)]).to("cuda")
    serial_gen = make_generator(61, "cuda")
    assert first[0][0] == sample(logits[:1], singles[0], [serial_gen]).item()


def test_unseeded_rows_sharing_a_generator_are_drawn_in_row_order(device):
    # Rows that share a generator are drawn in one multinomial call in row order, which here
    # equals calling the rows one at a time on one generator. Measured: equal on both devices
    # for this scenario (64 columns, 4 rows, 12 steps) on Apple M6 with torch 2.15.0. That
    # equality is not a documented torch guarantee, so a failure on a new torch or device means
    # this assumption needs a new look, not that the sampler is wrong.
    # CUDA is the case in point: its Philox generator advances its offset per call, so the batched
    # draw and the one-row-at-a-time draw can differ (Kaggle T4, torch 2.15.0+cu132, one step:
    # batched [33, 2, 19, 34] against serial [33, 2, 21, 45]). The equality above is a CPU and MPS
    # measurement, not a torch guarantee; CUDA gets its own expectation (Ruling T4a).
    params = [SEEDED, NEIGHBOUR_A, NEIGHBOUR_C, NEIGHBOUR_D]
    meta = build_sampling_metadata(params, device)
    singles = [build_sampling_metadata([p], device) for p in params]
    if device == "cuda":
        check_shared_generator_on_cuda(meta, singles)
        return
    batched_gen, serial_gen = make_generator(61, device), make_generator(61, device)
    for step in range(STEPS):
        logits = torch.stack([step_row(step + 100 * i) for i in range(4)]).to(device)
        batched = sample(logits, meta, [batched_gen] * 4).tolist()
        serial = [sample(logits[i : i + 1], singles[i], [serial_gen]).item() for i in range(4)]
        assert batched == serial
    assert torch.equal(batched_gen.get_state(), serial_gen.get_state())


def test_other_rows_do_not_consume_a_seeded_rows_generator(device):
    # The neighbour's generator is advanced by hand between steps, and the neighbour is also
    # sampled; neither changes the seeded stream. Compared with the stream alone over 12 steps
    # (1e-12 chance of a coincidence if the generator were shared, see COLLISION_BOUND). The
    # neighbour's generator must advance when it is sampled, so the test can tell it was used.
    alone = seeded_stream(make_generator(SEEDED_SEED, device), device)
    mine, theirs = make_generator(SEEDED_SEED, device), make_generator(33, device)
    meta = build_sampling_metadata([SEEDED, NEIGHBOUR_A], device)
    stream = []
    for step in range(STEPS):
        for _ in range(step % 3 + 1):
            torch.rand(5, generator=theirs, device=device)
        rows = torch.stack([step_row(step), step_row(step + 500)]).to(device)
        theirs_before = state(theirs)
        stream.append(sample(rows, meta, [mine, theirs])[0].item())
        assert not torch.equal(state(theirs), theirs_before)
    assert stream == alone


def test_greedy_rows_do_not_advance_any_generator(device):
    meta = build_sampling_metadata([GREEDY, SEEDED, GREEDY], device)
    greedy_gen, live_gen, other_greedy_gen = (make_generator(s, device) for s in (51, 52, 53))
    greedy_before, other_before = state(greedy_gen), state(other_greedy_gen)
    live_before = state(live_gen)
    for step in range(STEPS):
        logits = torch.stack([step_row(step + k) for k in (0, 1, 2)]).to(device)
        tokens = sample(logits, meta, [greedy_gen, live_gen, other_greedy_gen])
        assert tokens[0].item() == logits[0].argmax().item()
        assert tokens[2].item() == logits[2].argmax().item()
        assert torch.equal(state(greedy_gen), greedy_before)
        assert torch.equal(state(other_greedy_gen), other_before)
    # The stochastic row's generator did advance, so the test can tell the two apart.
    assert not torch.equal(state(live_gen), live_before)


class EngineGenerators:
    """What the engine will own: one generator per seeded request, one shared by the rest."""

    def __init__(self, engine_seed, device):
        self.device = device
        self.shared = make_generator(engine_seed, device)
        self.per_request = {}

    def for_rows(self, rows):
        out = []
        for request_id, params in rows:
            if params.seed is None:
                out.append(self.shared)
            else:
                if request_id not in self.per_request:
                    self.per_request[request_id] = make_generator(params.seed, self.device)
                out.append(self.per_request[request_id])
        return out

    def release(self, request_id):
        """Drop a finished or aborted request's generator.

        Request ids are reusable once a request has finished or been aborted (the scheduler
        allows it), so a stale cache entry would hand a new request with the same id the old
        request's generator and continue the old stream instead of starting a fresh one.
        """
        self.per_request.pop(request_id, None)


def test_engine_wiring_example(device):
    # S07's contract in test form: seeded requests get their own generator, created once and
    # cached by request id and dropped when the request finishes or is aborted; everything
    # else shares the engine's generator (engine seed 4242). A request with seed 0 is seeded:
    # the test is `params.seed is not None`, never truthiness.
    seven = SamplingParams(temperature=0.9, top_k=48, top_p=0.85, seed=SEEDED_SEED)
    zero = SamplingParams(temperature=0.9, top_k=48, top_p=0.85, seed=0)
    requests = [
        ("plain", SamplingParams(temperature=0.8)),
        ("seven", seven),
        ("topk", SamplingParams(temperature=1.2, top_k=10)),
        ("zero", zero),
    ]
    assert tuple(rid for rid, p in requests if p.seed is not None) == WIRING_SEEDED_IDS

    def stream(engine, rows):
        meta = build_sampling_metadata([p for _, p in rows], device)
        out = {rid: [] for rid, _ in rows}
        for step in range(WIRING_STEPS):
            logits = torch.stack([wiring_row(rid, step) for rid, _ in rows]).to(device)
            tokens = sample(logits, meta, engine.for_rows(rows)).tolist()
            for (rid, _), token in zip(rows, tokens, strict=True):
                out[rid].append(token)
        return out

    def run(rows):
        return stream(EngineGenerators(4242, device), rows)

    together = run(requests)
    for request_id, params in requests:
        if params.seed is not None:
            assert together[request_id] == run([(request_id, params)])[request_id]
    # The same engine seed gives the same streams to the unseeded requests on a rerun.
    assert run(requests) == together

    # Seed 0 has its own generator: its stream is what make_generator(0, device) gives over
    # the same rows, so a mapping written as `if params.seed:` (which hands it the shared
    # generator) fails here. Six steps agree by luck with probability at most COLLISION_BOUND ** 6, 1e-6
    # for a bound of 0.1.
    zero_meta = build_sampling_metadata([zero], device)
    zero_gen = make_generator(0, device)
    direct = [
        sample(wiring_row("zero", step).unsqueeze(0).to(device), zero_meta, [zero_gen]).item()
        for step in range(WIRING_STEPS)
    ]
    assert together["zero"] == direct
    # It is not seed 1's stream either.
    one = SamplingParams(temperature=0.9, top_k=48, top_p=0.85, seed=1)
    assert together["zero"] != run([("zero", one)])["zero"]

    # A request id is reused with another seed after the first request finished. Released, the
    # id gets a fresh generator and the stream of seed 8 alone; left cached, the new request
    # would continue the stale generator of seed 7 (same chance bound as above).
    reused = SamplingParams(temperature=0.9, top_k=48, top_p=0.85, seed=8)
    fresh = run([("seven", reused)])["seven"]
    engine = EngineGenerators(4242, device)
    stream(engine, [("seven", seven)])
    engine.release("seven")
    assert stream(engine, [("seven", reused)])["seven"] == fresh
    stale = EngineGenerators(4242, device)
    stream(stale, [("seven", seven)])
    assert stream(stale, [("seven", reused)])["seven"] != fresh
    engine.release("never-seen")  # releasing an unknown id is harmless
