"""``bench.modal_helpers``: the pure parts of the Modal benchmark run (S11, Task 5).

No Modal, no GPU, no network: the orchestration is driven with fakes that write an event log, so
each test can say what ran, in what order, and what did not run at all. The $5 cap, the cost
estimate, the function timeout, the GPU check, the ledger and the sweep arguments are tested here;
the Modal app that calls them is Task 6.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import math
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from bench import modal_helpers as mh
from bench import run_ours, run_vllm
from scripts.env_report import PINNED_BANDWIDTH_GBPS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bench" / "modal_helpers.py"

A100_LINE = "NVIDIA A100-SXM4-40GB, 40960, 580.95.05"
# A plan as long as the first provisional "reported" one (60 minutes, 2.82 USD): the cap tests below
# need a run that two of do not fit in 5 USD. The real reported plan was shortened (S11 Task 6 fix
# round) so that the four visits fit the cap together; these tests are about the cap, not the plan.
LONG_REPORTED = dataclasses.replace(mh.sweep_plan("reported"), max_minutes=60.0)
A100_80_LINE = "NVIDIA A100-SXM4-80GB, 81920, 580.95.05"
KINDS = ("dry", "reported")
WORKLOADS = ("sharegpt", "fixed_len")


# --- the rate card, the estimate, the cap, the timeout -----------------------------------------


def test_rates_are_the_card_measured_on_2026_12_30():
    assert mh.RATES == {
        "a100_40gb_gpu_per_hour": 2.19,
        "cpu_core_per_hour": 0.0473,
        "memory_gib_per_hour": 0.008,
        "volume_gib_per_month": 0.09,
    }


def test_estimate_cost_adds_gpu_cpu_and_memory():
    # derived: one hour of A100 + 8 cores + 32 GiB = 2.19 + 8 * 0.0473 + 32 * 0.008
    assert mh.estimate_cost(60, gpu=True, cpu_cores=8, memory_gib=32) == pytest.approx(2.8244)
    assert mh.estimate_cost(30, gpu=True, cpu_cores=8, memory_gib=32) == pytest.approx(1.4122)


def test_estimate_cost_counts_cpu_and_memory_not_only_the_gpu():
    gpu_only = mh.estimate_cost(60, gpu=True, cpu_cores=0, memory_gib=0)
    with_cpu = mh.estimate_cost(60, gpu=True, cpu_cores=8, memory_gib=0)
    with_both = mh.estimate_cost(60, gpu=True, cpu_cores=8, memory_gib=32)
    assert gpu_only == pytest.approx(2.19)
    assert with_cpu - gpu_only == pytest.approx(8 * 0.0473)
    assert with_both - with_cpu == pytest.approx(32 * 0.008)


def test_estimate_cost_without_a_gpu_is_cpu_and_memory_only():
    assert mh.estimate_cost(60, gpu=False, cpu_cores=2, memory_gib=4) == pytest.approx(
        2 * 0.0473 + 4 * 0.008
    )


@pytest.mark.parametrize("minutes", [-1.0, math.nan, math.inf])
def test_estimate_cost_refuses_a_time_that_is_not_a_finite_non_negative_number(minutes):
    with pytest.raises(ValueError, match="minutes"):
        mh.estimate_cost(minutes, gpu=True, cpu_cores=8, memory_gib=32)


def test_assert_within_cap_the_approved_five_dollars():
    with pytest.raises(mh.CapError):
        mh.assert_within_cap(4.0, 1.5)
    mh.assert_within_cap(3.0, 1.5)


def test_the_default_cap_is_five_dollars():
    mh.assert_within_cap(0.0, 5.0)
    with pytest.raises(mh.CapError):
        mh.assert_within_cap(0.0, 5.01)


def test_assert_within_cap_allows_exactly_the_cap_and_not_a_cent_more():
    mh.assert_within_cap(3.5, 1.5)  # 5.0: never exceeded
    with pytest.raises(mh.CapError):
        mh.assert_within_cap(3.5, 1.51)
    with pytest.raises(mh.CapError):
        mh.assert_within_cap(5.0, 0.01)
    mh.assert_within_cap(5.0, 0.0)


def test_assert_within_cap_takes_the_cap_as_a_parameter():
    mh.assert_within_cap(1.0, 1.0, cap=2.0)
    with pytest.raises(mh.CapError):
        mh.assert_within_cap(1.0, 1.5, cap=2.0)


@pytest.mark.parametrize(
    ("spent", "estimate"),
    [(math.nan, 1.0), (1.0, math.nan), (-1.0, 1.0), (1.0, -0.5), (math.inf, 0.0)],
)
def test_assert_within_cap_does_not_let_nan_or_negative_numbers_through(spent, estimate):
    with pytest.raises((ValueError, mh.CapError)):
        mh.assert_within_cap(spent, estimate)


def test_cap_error_is_a_runtime_error():
    assert issubclass(mh.CapError, RuntimeError)


def test_timeout_seconds_never_passes_the_remaining_budget():
    for remaining in (5.0, 3.3, 1.0, 0.07, 0.0123):
        for hourly in (2.19, 2.8244, 3.1):
            seconds = mh.timeout_seconds(remaining, hourly)
            assert isinstance(seconds, int)
            assert seconds * hourly / 3600 <= remaining
            assert (seconds + 1) * hourly / 3600 > remaining  # and it is not needlessly short


def test_timeout_seconds_uses_the_remainder():
    assert mh.timeout_seconds(2.0, 2.0) == 3600
    assert mh.timeout_seconds(1.0, 2.0) == 1800
    assert mh.timeout_seconds(0.5, 2.0) < mh.timeout_seconds(1.0, 2.0)


@pytest.mark.parametrize("remaining", [0.0, -0.5, -1e-9, -4.0])
def test_timeout_seconds_with_no_budget_left_is_a_cap_error(remaining):
    with pytest.raises(mh.CapError):  # not a ValueError: a caller catches CapError for "no budget"
        mh.timeout_seconds(remaining, 2.8)
    plan = mh.sweep_plan("dry")
    with pytest.raises(mh.CapError):
        mh.plan_timeout_seconds(plan, remaining)


@pytest.mark.parametrize(
    ("remaining", "hourly"),
    [(1.0, 0.0), (1.0, -2.0), (math.nan, 2.0), (1.0, math.nan), (math.inf, 2.0)],
)
def test_timeout_seconds_refuses_a_budget_it_cannot_honour(remaining, hourly):
    with pytest.raises((mh.CapError, ValueError)):  # either is an acceptable refusal
        mh.timeout_seconds(remaining, hourly)


def test_timeout_seconds_refuses_a_budget_below_one_second():
    with pytest.raises(mh.CapError):
        mh.timeout_seconds(0.0001, 2.8)


@pytest.mark.parametrize("kind", KINDS)
def test_the_function_timeout_of_a_plan_never_passes_the_remaining_budget(kind):
    plan = mh.sweep_plan(kind)
    for remaining in (5.0, 4.2, 2.0, 0.9, 0.05):
        seconds = mh.plan_timeout_seconds(plan, remaining)
        spend = mh.estimate_cost(
            seconds / 60, gpu=True, cpu_cores=plan.cpu, memory_gib=plan.memory_gib
        )
        assert spend <= remaining
        assert seconds <= plan.max_minutes * 60


def test_the_function_timeout_follows_the_remainder_when_it_is_the_tighter_bound():
    plan = mh.sweep_plan("reported")
    plenty = mh.plan_timeout_seconds(plan, 5.0)
    little = mh.plan_timeout_seconds(plan, 0.5)
    assert little < plenty == plan.max_minutes * 60


# --- the ledger -----------------------------------------------------------------------------------


def test_the_ledger_is_a_local_object_and_wants_an_absolute_path(tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        mh.Ledger(Path("artifacts/modal/ledger.json"))
    with pytest.raises(ValueError, match="absolute"):
        mh.Ledger("ledger.json")
    mh.Ledger(tmp_path / "ledger.json")


def test_the_default_ledger_path_is_under_artifacts_modal_of_the_given_root(tmp_path):
    path = mh.default_ledger_path(tmp_path)
    assert path == tmp_path / "artifacts" / "modal" / "ledger.json"
    with pytest.raises(ValueError, match="absolute"):
        mh.default_ledger_path(Path("relative"))


def test_a_new_ledger_has_spent_nothing(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    assert ledger.spent() == 0.0
    assert ledger.entries() == []


def test_the_ledger_appends_and_sums(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.append("visit-a", 300.0, 0.25)
    ledger.append("visit-b", 600.5, 1.5)
    assert ledger.spent() == pytest.approx(1.75)
    assert [e.label for e in ledger.entries()] == ["visit-a", "visit-b"]
    assert ledger.entries()[1].wall_seconds == 600.5


def test_the_ledger_survives_a_new_object_on_the_same_file(tmp_path):
    path = tmp_path / "sub" / "ledger.json"
    mh.Ledger(path).append("visit-a", 10.0, 0.5)
    again = mh.Ledger(path)
    again.append("visit-b", 20.0, 0.75)
    assert mh.Ledger(path).spent() == pytest.approx(1.25)


def test_the_ledger_file_is_json_with_its_fields_and_only_grows(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = mh.Ledger(path)
    ledger.append("one", 1.0, 0.1)
    before = json.loads(path.read_text())["entries"]
    ledger.reserve("two", 0.2)
    ledger.settle("two", 2.0, 0.15)
    entries = json.loads(path.read_text())["entries"]
    assert entries[: len(before)] == before  # earlier entries are never rewritten
    assert len(entries) == 3  # a reservation is not edited into its measurement: both stay
    assert set(entries[0]) == {"label", "wall_seconds", "estimated_usd", "kind"}
    assert [e["kind"] for e in entries] == ["spent", "reserved", "measured"]


def test_a_damaged_ledger_is_an_error_not_a_zero(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text("{not json")
    with pytest.raises(mh.LedgerError):
        mh.Ledger(path).spent()
    path.write_text(json.dumps({"entries": [{"label": "x", "wall_seconds": 1.0}]}))
    with pytest.raises(mh.LedgerError):
        mh.Ledger(path).spent()


@pytest.mark.parametrize("usd", [-4.0, math.nan, math.inf])
@pytest.mark.parametrize("field", ["estimated_usd", "wall_seconds"])
def test_a_hand_edited_negative_or_non_finite_entry_is_refused_on_read(tmp_path, field, usd):
    path = tmp_path / "ledger.json"
    entry = {"label": "x", "wall_seconds": 1.0, "estimated_usd": 1.0, "kind": "spent"}
    entry[field] = usd
    path.write_text(json.dumps({"entries": [entry]}))  # json.dumps writes NaN and Infinity
    with pytest.raises(mh.LedgerError, match="entry"):
        mh.Ledger(path).spent()


def test_an_entry_of_an_unknown_kind_is_refused_on_read(tmp_path):
    path = tmp_path / "ledger.json"
    entry = {"label": "x", "wall_seconds": 1.0, "estimated_usd": 1.0, "kind": "refund"}
    path.write_text(json.dumps({"entries": [entry]}))
    with pytest.raises(mh.LedgerError):
        mh.Ledger(path).entries()


@pytest.mark.parametrize(
    ("label", "wall", "usd"),
    [
        ("", 1.0, 0.1),
        ("x", -1.0, 0.1),
        ("x", 1.0, -0.1),
        ("x", math.nan, 0.1),
        ("x", 1.0, math.inf),
    ],
)
def test_the_ledger_refuses_a_bad_entry(tmp_path, label, wall, usd):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    with pytest.raises(ValueError, match="entry"):
        ledger.append(label, wall, usd)
    assert ledger.entries() == []


def test_the_remaining_budget_is_the_cap_less_the_spend(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.append("a", 1.0, 1.25)
    assert ledger.remaining() == pytest.approx(3.75)
    assert ledger.remaining(cap=2.0) == pytest.approx(0.75)


# --- reservations: the cap holds for a run that is killed, and for two at once ----------------


def test_a_reservation_counts_in_full_until_it_is_settled(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("visit-a", 0.94)
    assert ledger.spent() == pytest.approx(
        0.94
    )  # the run has not come back: it may have cost it all
    ledger.settle("visit-a", 600.0, 0.50)
    assert ledger.spent() == pytest.approx(0.50)  # replaced by the measured figure, not added to it
    assert [e.kind for e in ledger.entries()] == ["reserved", "measured"]  # and never dropped


def test_a_measurement_above_its_reservation_replaces_it_too(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("visit-a", 0.5)
    ledger.settle("visit-a", 900.0, 0.75)  # the real cost wins, in both directions
    assert ledger.spent() == pytest.approx(0.75)


def test_reserve_checks_the_cap_against_spent_and_reserved(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.append("spent", 1.0, 1.0)
    ledger.reserve("a", 2.0)
    ledger.reserve("b", 2.0)  # 5.0: exactly the cap
    with pytest.raises(mh.CapError):
        ledger.reserve("c", 0.01)
    assert [e.label for e in ledger.entries()] == ["spent", "a", "b"]  # a refusal writes nothing


def test_reserve_takes_the_cap_as_a_parameter(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("a", 1.0, cap=1.5)
    with pytest.raises(mh.CapError):
        ledger.reserve("b", 1.0, cap=1.5)


def test_a_label_is_reserved_once_and_settled_once_and_only_after_a_reservation(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    with pytest.raises(ValueError, match="no reservation"):
        ledger.settle("ghost", 1.0, 0.1)
    ledger.reserve("a", 1.0)
    with pytest.raises(ValueError, match="already reserved"):
        ledger.reserve("a", 1.0)
    ledger.settle("a", 1.0, 0.5)
    with pytest.raises(ValueError, match="already settled"):
        ledger.settle("a", 1.0, 0.4)
    assert ledger.spent() == pytest.approx(0.5)


def test_eighty_appends_from_four_threads_are_all_kept(tmp_path):
    ledger_path = tmp_path / "ledger.json"
    errors = []

    def worker(number):
        ledger = mh.Ledger(ledger_path)  # each thread its own object, as each process would
        try:
            for i in range(20):
                ledger.append(f"t{number}-{i}", 1.0, 0.01)
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    entries = mh.Ledger(ledger_path).entries()
    assert len(entries) == 80
    assert len({e.label for e in entries}) == 80
    assert mh.Ledger(ledger_path).spent() == pytest.approx(0.8)
    assert not list(tmp_path.glob("*.tmp*")) and not list(tmp_path.glob("ledger.json.*.tmp"))


def test_concurrent_reservations_never_pass_the_cap(tmp_path):
    ledger_path = tmp_path / "ledger.json"
    results = []

    def worker(number):
        try:
            mh.Ledger(ledger_path).reserve(f"r{number}", 1.5, cap=5.0)
            results.append("ok")
        except mh.CapError:
            results.append("refused")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 3  # 3 * 1.5 = 4.5; a fourth would make 6.0
    assert results.count("refused") == 5
    assert mh.Ledger(ledger_path).spent() == pytest.approx(4.5)


def fake_outcome(plan, usd):
    gpu = mh.parse_gpu_report(A100_LINE)
    outcome = mh.RunOutcome(plan_kind=plan.kind, gpu=gpu)
    outcome.stages.append(mh.Stage(f"{plan.kind}:nanoserve", 60.0, usd))
    return outcome


def test_reserved_run_reserves_before_it_launches_and_settles_after(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    plan = mh.sweep_plan("dry")
    seen = []

    def launch():
        seen.append(ledger.spent())  # what a second launcher would see while this one runs
        return fake_outcome(plan, 0.4)

    outcome = mh.reserved_run(ledger, plan, "dry-1", launch)
    assert seen == [pytest.approx(plan.estimate_usd)]
    assert outcome.estimated_usd == pytest.approx(0.4)
    assert ledger.spent() == pytest.approx(0.4)
    assert [e.kind for e in ledger.entries()] == ["reserved", "measured"]


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), SystemExit(3), RuntimeError("killed")])
def test_a_run_that_dies_keeps_its_reservation(tmp_path, failure):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    plan = mh.sweep_plan("reported")

    def launch():
        raise failure

    with pytest.raises(type(failure)):
        mh.reserved_run(ledger, plan, "reported-1", launch)
    assert ledger.spent() == pytest.approx(plan.estimate_usd)  # a killed run still counts in full
    assert [e.kind for e in ledger.entries()] == ["reserved"]


def test_a_second_launch_after_a_killed_run_is_refused_when_the_reservations_pass_the_cap(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    plan = LONG_REPORTED  # 2.82 USD each: two do not fit in 5
    launched = []

    def dies():
        launched.append("first")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        mh.reserved_run(ledger, plan, "reported-1", dies)
    with pytest.raises(mh.CapError):
        mh.reserved_run(ledger, plan, "reported-2", lambda: launched.append("second"))
    assert launched == ["first"]  # the second run was never launched
    assert [e.label for e in ledger.entries()] == ["reported-1"]


def test_a_settled_run_frees_the_rest_of_its_reservation_for_the_next(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    plan = LONG_REPORTED
    mh.reserved_run(ledger, plan, "reported-1", lambda: fake_outcome(plan, 1.0))
    mh.reserved_run(ledger, plan, "reported-2", lambda: fake_outcome(plan, 1.0))
    assert ledger.spent() == pytest.approx(2.0)


# --- release: a reservation whose run never reached a GPU container (S11 Task 6, T6a) ---------


def test_release_offsets_a_reservation_and_keeps_both_entries(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.append("earlier", 1.0, 0.5)
    ledger.reserve("visit-a", 0.94)
    assert ledger.spent() == pytest.approx(1.44)
    ledger.release("visit-a", "the profile was wrong; no container started")
    assert ledger.spent() == pytest.approx(0.5)  # the reservation no longer counts
    assert [(e.label, e.kind) for e in ledger.entries()] == [
        ("earlier", "spent"),
        ("visit-a", "reserved"),
        ("visit-a", "released"),
    ]  # entries are never deleted
    assert ledger.remaining() == pytest.approx(4.5)


def test_release_records_the_reason_and_the_amount_it_frees(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("visit-a", 0.94)
    ledger.release("visit-a", "image build failed")
    released = [e for e in ledger.entries() if e.kind == "released"]
    assert [(e.estimated_usd, e.note) for e in released] == [(0.94, "image build failed")]
    assert "image build failed" in (tmp_path / "ledger.json").read_text(encoding="utf-8")


def test_a_released_reservation_frees_the_cap_for_the_next_run(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    plan = LONG_REPORTED  # 2.82 USD: two do not fit in 5
    ledger.reserve("reported-1", plan.estimate_usd)
    with pytest.raises(mh.CapError):
        ledger.reserve("reported-2", plan.estimate_usd)
    ledger.release("reported-1", "wrong GPU before any container")
    ledger.reserve("reported-2", plan.estimate_usd)
    assert ledger.spent() == pytest.approx(plan.estimate_usd)


def test_release_refuses_a_label_that_was_already_settled(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("visit-a", 0.94)
    ledger.settle("visit-a", 600.0, 0.5)  # the run billed time: it cannot be undone
    with pytest.raises(ValueError, match="already settled"):
        ledger.release("visit-a", "too late")
    assert ledger.spent() == pytest.approx(0.5)
    assert [e.kind for e in ledger.entries()] == ["reserved", "measured"]


def test_release_refuses_an_unknown_or_already_released_label(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    with pytest.raises(ValueError, match="no reservation"):
        ledger.release("ghost", "x")
    ledger.reserve("a", 1.0)
    ledger.release("a", "first")
    with pytest.raises(ValueError, match="already released"):
        ledger.release("a", "second")
    assert ledger.spent() == 0.0


def test_a_released_label_cannot_be_settled_or_reserved_again(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("a", 1.0)
    ledger.release("a", "no container")
    with pytest.raises(ValueError, match="already released"):
        ledger.settle("a", 1.0, 0.5)
    with pytest.raises(ValueError, match="already reserved"):
        ledger.reserve("a", 1.0)
    assert ledger.spent() == 0.0


def test_release_needs_a_reason(tmp_path):
    ledger = mh.Ledger(tmp_path / "ledger.json")
    ledger.reserve("a", 1.0)
    with pytest.raises(ValueError, match="reason"):
        ledger.release("a", "")
    assert ledger.spent() == pytest.approx(1.0)


def test_a_ledger_file_that_both_settles_and_releases_a_label_is_refused(tmp_path):
    path = tmp_path / "ledger.json"
    entries = [
        {"label": "a", "wall_seconds": 0.0, "estimated_usd": 1.0, "kind": "reserved"},
        {"label": "a", "wall_seconds": 5.0, "estimated_usd": 0.5, "kind": "measured"},
        {"label": "a", "wall_seconds": 0.0, "estimated_usd": 1.0, "kind": "released"},
    ]
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    with pytest.raises(mh.LedgerError, match="settled and released"):
        mh.Ledger(path).spent()


# --- the GPU report and the check -----------------------------------------------------------------


def test_parse_gpu_report_reads_the_nvidia_smi_csv_line():
    info = mh.parse_gpu_report(A100_LINE + "\n")
    assert info == mh.GpuInfo(name="NVIDIA A100-SXM4-40GB", memory_mib=40960, driver="580.95.05")


def test_the_literal_gpu_name_is_the_key_of_the_pinned_bandwidth_table():
    # scripts.env_report keys the table by the name without "NVIDIA "; this module may not import
    # that one (it imports torch), so the literal lives here and this test keeps them equal.
    assert mh.EXPECTED_GPU_NAME == "NVIDIA A100-SXM4-40GB"
    assert mh.EXPECTED_GPU_NAME.removeprefix("NVIDIA ") in PINNED_BANDWIDTH_GBPS


@pytest.mark.parametrize("text", ["", "\n", "garbage", "NVIDIA A100-SXM4-40GB, lots, 580", "a, 1"])
def test_parse_gpu_report_refuses_what_it_cannot_read(text):
    with pytest.raises(ValueError, match="nvidia-smi"):
        mh.parse_gpu_report(text)


def test_parse_gpu_report_refuses_two_gpus():
    with pytest.raises(ValueError, match="one GPU"):
        mh.parse_gpu_report(A100_LINE + "\n" + A100_LINE + "\n")


def test_require_a100_40gb_passes_the_40gb_part():
    assert mh.require_a100_40gb(mh.parse_gpu_report(A100_LINE)) is None


@pytest.mark.parametrize(
    "line",
    [
        A100_80_LINE,
        "NVIDIA A100-PCIE-40GB, 40960, 580.95.05",
        "NVIDIA H100 80GB HBM3, 81559, 580.95.05",
        "Tesla T4, 15360, 580.178.04",
    ],
)
def test_require_a100_40gb_raises_for_any_other_part(line):
    with pytest.raises(mh.WrongGpuError) as caught:
        mh.require_a100_40gb(mh.parse_gpu_report(line))
    assert caught.value.name == line.split(",")[0]
    assert "NVIDIA A100-SXM4-40GB" in str(caught.value)


# --- the plans -----------------------------------------------------------------------------------


def test_sweep_plan_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        mh.sweep_plan("huge")  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", KINDS)
def test_a_plan_has_the_two_workloads_and_one_shared_timeout_and_slo(kind):
    plan = mh.sweep_plan(kind)
    assert plan.kind == kind
    assert [w.name for w in plan.workloads] == list(WORKLOADS)
    assert plan.request_timeout > 0 and math.isfinite(plan.request_timeout)
    assert (plan.slo_ttft_ms, plan.slo_tpot_ms) == (2000.0, 200.0)
    for w in plan.workloads:
        assert w.num_requests >= 1 and w.warmup >= 0 and isinstance(w.seed, int)
        assert len(w.rates) >= 1 and all(r > 0 for r in w.rates)
    sharegpt, fixed = plan.workloads
    assert sharegpt.prompt_tokens is None and sharegpt.output_tokens is None
    assert fixed.prompt_tokens >= 1 and fixed.output_tokens >= 1


@pytest.mark.parametrize("kind", KINDS)
def test_a_plan_records_the_modal_resources(kind):
    plan = mh.sweep_plan(kind)
    assert (plan.cpu, plan.memory_mib) == (8, 32768)
    assert plan.memory_gib == 32
    assert plan.hourly_usd == pytest.approx(mh.hourly_usd(gpu=True, cpu_cores=8, memory_gib=32))


def test_the_dry_plan_is_smaller_than_the_reported_one_and_both_fit_the_cap():
    dry, reported = mh.sweep_plan("dry"), mh.sweep_plan("reported")
    assert dry.max_minutes < reported.max_minutes
    assert dry.estimate_usd < reported.estimate_usd
    for plan in (dry, reported):
        assert plan.estimate_usd == pytest.approx(
            mh.estimate_cost(plan.max_minutes, gpu=True, cpu_cores=plan.cpu, memory_gib=32)
        )
        mh.assert_within_cap(0.0, plan.estimate_usd)
    for d, r in zip(dry.workloads, reported.workloads, strict=True):
        assert d.num_requests <= r.num_requests
        assert len(d.rates) <= len(r.rates)


def test_the_plans_do_not_mix_the_two_sets_of_request_counts():
    # D5/D6: the dry run is small, the reported run was finalised in S11 Task 9 from the dry run.
    assert mh.sweep_plan("dry").workloads != mh.sweep_plan("reported").workloads


# --- the argv of each engine ---------------------------------------------------------------------

COMMON = {
    "python": "/opt/nanoserve-venv/bin/python",
    "model": "Qwen/Qwen3-0.6B",
    "model_label": "Qwen/Qwen3-0.6B",
    "tokenizer": "Qwen/Qwen3-0.6B",
    "hardware": "NVIDIA A100-SXM4-40GB",
    "out_dir": "/results/run",
    "checkpoint_dir": "/results/run/.checkpoints",
}
VLLM_ONLY = {"venv_python": "/opt/vllm-venv/bin/python", "env_json": "/results/run/env.json"}
SHARED_DESTS = [
    "num_requests",
    "rates",
    "warmup",
    "seed",
    "request_timeout",
    "slo_ttft_ms",
    "slo_tpot_ms",
    "workload",
    "prompt_tokens",
    "output_tokens",
    "temperature",
    "tokenizer",
    "model_label",
    "out_dir",
    "checkpoint_dir",
]


def argv_of(plan, engine, workload, **extra):
    settings = {**COMMON, **(VLLM_ONLY if engine == "vllm" else {}), **extra}
    return mh.engine_argv(plan, engine, workload, **settings)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("workload", WORKLOADS)
def test_both_engines_get_identical_sweep_arguments(kind, workload):
    plan = mh.sweep_plan(kind)
    shared = mh.sweep_args(plan, workload)
    ours, theirs = argv_of(plan, "nanoserve", workload), argv_of(plan, "vllm", workload)

    def contains(argv, part):
        return any(argv[i : i + len(part)] == part for i in range(len(argv) - len(part) + 1))

    assert contains(ours, shared) and contains(theirs, shared)
    for flag in (
        "--num-requests",
        "--rates",
        "--warmup",
        "--seed",
        "--request-timeout",
        "--slo-ttft-ms",
        "--slo-tpot-ms",
        "--workload",
    ):
        assert flag in shared
        assert ours[ours.index(flag) + 1] == theirs[theirs.index(flag) + 1]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("workload", WORKLOADS)
def test_the_two_real_parsers_read_the_shared_arguments_the_same_way(kind, workload):
    plan = mh.sweep_plan(kind)
    ours = run_ours.build_parser().parse_args(argv_of(plan, "nanoserve", workload)[3:])
    theirs = run_vllm.build_parser().parse_args(argv_of(plan, "vllm", workload)[3:])
    for dest in SHARED_DESTS:
        assert getattr(ours, dest) == getattr(theirs, dest), dest
    spec = next(w for w in plan.workloads if w.name == workload)
    assert ours.num_requests == spec.num_requests
    assert ours.rates == [float(r) for r in spec.rates]
    assert ours.request_timeout == plan.request_timeout
    assert (ours.slo_ttft_ms, ours.slo_tpot_ms) == (2000.0, 200.0)
    assert ours.workload == workload
    run_ours.validate_settings(ours)  # nanoserve's own checks accept what the plan built


def test_the_engine_specific_part_is_the_only_difference():
    plan = mh.sweep_plan("dry")
    ours = argv_of(plan, "nanoserve", "sharegpt")
    theirs = argv_of(plan, "vllm", "sharegpt")
    assert ours[:3] == [COMMON["python"], "-m", "bench.run_ours"]
    # both commands run in the nanoserve venv; vLLM's own venv is an argument of bench.run_vllm
    assert theirs[:3] == [COMMON["python"], "-m", "bench.run_vllm"]
    assert "--venv-python" in theirs and "--venv-python" not in ours
    assert "--serve" in ours and "--serve" in theirs
    assert ours[ours.index("--hardware") + 1] == theirs[theirs.index("--hardware") + 1]


def test_the_fixed_length_workload_carries_its_token_counts_and_sharegpt_does_not():
    plan = mh.sweep_plan("dry")
    fixed = argv_of(plan, "nanoserve", "fixed_len")
    sharegpt = argv_of(plan, "nanoserve", "sharegpt")
    spec = plan.workloads[1]
    assert fixed[fixed.index("--prompt-tokens") + 1] == str(spec.prompt_tokens)
    assert fixed[fixed.index("--output-tokens") + 1] == str(spec.output_tokens)
    assert "--prompt-tokens" not in sharegpt and "--output-tokens" not in sharegpt


def test_resume_and_overwrite_are_flags_only_when_asked():
    plan = mh.sweep_plan("dry")
    plain = argv_of(plan, "nanoserve", "sharegpt")
    assert "--resume" not in plain and "--overwrite" not in plain
    asked = argv_of(plan, "nanoserve", "sharegpt", resume=True, overwrite=True)
    assert "--resume" in asked and "--overwrite" in asked


def test_engine_argv_refuses_an_unknown_engine_workload_or_a_vllm_without_its_venv():
    plan = mh.sweep_plan("dry")
    with pytest.raises(ValueError, match="engine"):
        mh.engine_argv(plan, "tgi", "sharegpt", **COMMON)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="workload"):
        mh.engine_argv(plan, "nanoserve", "chat", **COMMON)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="venv_python"):
        mh.engine_argv(plan, "vllm", "sharegpt", **COMMON)


def test_sweep_args_are_strings_and_in_a_stable_order():
    args = mh.sweep_args(mh.sweep_plan("reported"), "sharegpt")
    assert all(isinstance(a, str) for a in args)
    assert args == mh.sweep_args(mh.sweep_plan("reported"), "sharegpt")


# --- the orchestration ---------------------------------------------------------------------------


class World:
    """Fakes for every injected callable; ``events`` is the order in which things happened."""

    def __init__(
        self,
        tmp_path,
        *,
        gpu_line=A100_LINE,
        mem=(30000, 12000, 300),
        alive=(False,),
        fail_nanoserve=None,
        fail_vllm=None,
        points=(),
        nanoserve_seconds=0.0,
        stop_error=None,
        spent_usd=0.0,
        mem_error=None,
        alive_error=None,
        point_persist_error=None,
        engine_persist_error=None,
    ):
        self.events: list[tuple] = []
        self.now = 1000.0
        self.gpu_line = gpu_line
        self.mem, self.alive = list(mem), list(alive)
        self.fail = {"nanoserve": fail_nanoserve, "vllm": fail_vllm}
        self.points = list(points)
        self.nanoserve_seconds = nanoserve_seconds
        self.stop_error = stop_error
        self.mem_calls = self.alive_calls = 0
        self.sweeps = {}
        self.spent_usd = spent_usd
        self.mem_error, self.alive_error = mem_error, alive_error
        self.point_persist_error, self.engine_persist_error = (
            point_persist_error,
            engine_persist_error,
        )
        self.stages: list[mh.Stage] = []
        self.runners = mh.Runners(
            run_nanoserve=lambda sweeps, on_point: self._run("nanoserve", sweeps, on_point),
            stop_nanoserve=self._stop,
            nanoserve_alive=self._alive,
            run_vllm=lambda sweeps, on_point: self._run("vllm", sweeps, on_point),
            persist=self._persist,
        )

    def _persist(self, label):
        self.events.append(("persist", label))
        error = self.point_persist_error if label.endswith(":point") else self.engine_persist_error
        if error:
            raise error

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.events.append(("sleep", seconds))
        self.now += seconds

    def gpu_probe(self):
        self.events.append(("gpu_probe",))
        return self.gpu_line

    def mem_probe(self):
        self.events.append(("mem_probe",))
        if self.mem_error:
            raise self.mem_error
        value = self.mem[min(self.mem_calls, len(self.mem) - 1)]
        self.mem_calls += 1
        return value

    def _alive(self):
        self.events.append(("alive",))
        if self.alive_error:
            raise self.alive_error
        value = self.alive[min(self.alive_calls, len(self.alive) - 1)]
        self.alive_calls += 1
        return value

    def _stop(self):
        self.events.append(("stop",))
        if self.stop_error:
            raise self.stop_error

    def _run(self, engine, sweeps, on_point):
        self.events.append(("run", engine))
        self.sweeps[engine] = sweeps
        for point in self.points:
            on_point(point)
        if engine == "nanoserve":
            self.now += self.nanoserve_seconds
        if self.fail[engine] is not None:
            raise self.fail[engine]

    def run(self, plan=None, **kwargs):
        plan = plan or mh.sweep_plan("dry")
        return mh.orchestrate(
            plan,
            self.runners,
            self.gpu_probe,
            self.mem_probe,
            self.spent_usd,
            on_stage=self.stages.append,
            clock=self.clock,
            sleep=self.sleep,
            **kwargs,
        )

    def names(self):
        return [e[0] if e[0] not in ("run", "persist") else f"{e[0]}:{e[1]}" for e in self.events]


def test_the_happy_path_runs_in_order_and_persists_after_each_engine(tmp_path):
    world = World(tmp_path)
    outcome = world.run()
    names = world.names()
    assert names[0] == "gpu_probe"
    assert names.index("run:nanoserve") < names.index("persist:nanoserve") < names.index("stop")
    assert names.index("stop") < names.index("run:vllm") < names.index("persist:vllm")
    assert outcome.ok and outcome.errors == []
    assert list(outcome.engines) == ["nanoserve", "vllm"]
    assert outcome.gpu.name == "NVIDIA A100-SXM4-40GB"


def test_a_wrong_gpu_stops_before_the_first_runner_call(tmp_path):
    world = World(tmp_path, gpu_line=A100_80_LINE)
    with pytest.raises(mh.WrongGpuError):
        world.run()
    assert world.names() == ["gpu_probe"]  # no runner, no stop, no persist, no wait


def test_an_unreadable_gpu_report_also_stops_before_the_first_runner_call(tmp_path):
    world = World(tmp_path, gpu_line="NVIDIA-SMI has failed")
    with pytest.raises(ValueError, match="nvidia-smi"):
        world.run()
    assert world.names() == ["gpu_probe"]


def test_the_preflight_stage_is_reported_even_when_the_gpu_is_wrong(tmp_path):
    world = World(tmp_path, gpu_line=A100_80_LINE)
    with pytest.raises(mh.WrongGpuError):
        world.run()
    assert [stage.label for stage in world.stages] == ["dry:preflight"]


def test_both_engines_receive_the_same_sweeps_built_once(tmp_path):
    world = World(tmp_path)
    plan = mh.sweep_plan("dry")
    world.run(plan)
    ours, theirs = world.sweeps["nanoserve"], world.sweeps["vllm"]
    assert ours is theirs  # one object, built once
    assert [s.workload for s in ours] == list(WORKLOADS)
    for sweep, workload in zip(ours, WORKLOADS, strict=True):
        assert list(sweep.args) == mh.sweep_args(plan, workload)


def test_a_failing_first_engine_still_returns_and_persists_what_exists(tmp_path):
    world = World(tmp_path, fail_nanoserve=RuntimeError("the server died"), points=[{"rate": 1}])
    outcome = world.run()
    names = world.names()
    assert not outcome.ok
    assert outcome.engines["nanoserve"].ok is False
    assert "the server died" in outcome.engines["nanoserve"].error
    assert any("nanoserve" in e and "the server died" in e for e in outcome.errors)
    assert "persist:nanoserve" in names
    assert names.index("persist:nanoserve") > names.index("run:nanoserve")
    assert "stop" in names  # nothing is left running on the GPU
    assert "run:vllm" not in names  # a pair without its first engine is not worth the GPU time
    assert "vllm" not in outcome.engines


def test_a_failing_second_engine_still_returns_and_keeps_the_first(tmp_path):
    world = World(tmp_path, fail_vllm=RuntimeError("vllm crashed"))
    outcome = world.run()
    assert not outcome.ok
    assert outcome.engines["nanoserve"].ok is True
    assert outcome.engines["vllm"].ok is False
    assert "vllm crashed" in outcome.engines["vllm"].error
    assert world.names().count("persist:vllm") == 1
    assert world.names().count("persist:nanoserve") == 1


def test_an_engine_that_raises_is_recorded_not_propagated(tmp_path):
    world = World(tmp_path, fail_nanoserve=ValueError("bad sweep"))
    outcome = world.run()  # does not raise
    assert outcome.errors


def test_persist_runs_after_each_point_callback(tmp_path):
    world = World(tmp_path, points=[{"rate": 1.0}, {"rate": 2.0}])
    world.run()
    names = world.names()
    # per engine: two point callbacks, then the engine's own persist
    assert names.count("persist:nanoserve:point") == 2
    assert names.count("persist:vllm:point") == 2
    first_point = names.index("persist:nanoserve:point")
    assert names.index("run:nanoserve") < first_point < names.index("persist:nanoserve")


def test_vllm_is_not_started_until_the_gpu_memory_is_freed(tmp_path):
    world = World(tmp_path, mem=(30000, 12000, 300))
    outcome = world.run()
    assert outcome.ok
    names = world.names()
    probes_before_vllm = names[: names.index("run:vllm")].count("mem_probe")
    assert probes_before_vllm == 3  # the third reading is the first under the bound
    assert ("sleep", mh.FREE_POLL_S) in world.events


def test_vllm_is_not_started_while_the_nanoserve_group_is_alive(tmp_path):
    world = World(tmp_path, mem=(300,), alive=(True, True, False))
    outcome = world.run()
    assert outcome.ok
    names = world.names()
    assert names[: names.index("run:vllm")].count("alive") == 3


def test_the_run_aborts_before_vllm_when_the_memory_never_frees(tmp_path):
    world = World(tmp_path, mem=(30000,))
    outcome = world.run()
    names = world.names()
    assert "run:vllm" not in names
    assert not outcome.ok and "vllm" not in outcome.engines
    assert any("GPU memory" in e for e in outcome.errors)
    assert "persist:nanoserve" in names  # the first engine's result is already safe
    waited = world.now - 1000.0
    assert mh.FREE_TIMEOUT_S <= waited <= mh.FREE_TIMEOUT_S + mh.FREE_POLL_S  # a bounded wait


def test_the_run_aborts_before_vllm_when_the_group_never_dies(tmp_path):
    world = World(tmp_path, mem=(300,), alive=(True,))
    outcome = world.run()
    assert "run:vllm" not in world.names()
    assert any("process group" in e for e in outcome.errors)


def test_a_memory_reading_exactly_at_the_bound_counts_as_freed(tmp_path):
    world = World(tmp_path, mem=(mh.FREE_BOUND_MIB,))
    assert world.run().ok


def test_a_failing_stop_is_recorded_and_the_wait_decides(tmp_path):
    world = World(tmp_path, stop_error=OSError("no such process group"))
    outcome = world.run()
    assert any("no such process group" in e for e in outcome.errors)
    assert not outcome.ok
    assert (
        "run:vllm" in world.names()
    )  # memory freed and group dead: stop's error alone is not fatal


def test_the_wait_and_bound_are_stated():
    assert mh.FREE_BOUND_MIB > 0 and mh.FREE_TIMEOUT_S > 0 and mh.FREE_POLL_S > 0
    assert mh.FREE_POLL_S < mh.FREE_TIMEOUT_S


def test_the_cap_is_checked_before_anything_starts(tmp_path):
    world = World(
        tmp_path, spent_usd=4.9
    )  # spent and reserved by earlier runs, as the caller sums it
    with pytest.raises(mh.CapError):
        world.run()
    assert world.names() == []  # not even the GPU probe: nothing is billed for a refused run
    assert world.stages == []


def test_a_run_that_fits_reports_its_stages_priced_by_the_estimate(tmp_path):
    world = World(tmp_path, nanoserve_seconds=120.0, spent_usd=1.0)
    outcome = world.run()
    plan = mh.sweep_plan("dry")
    assert [s.label for s in outcome.stages] == ["dry:preflight", "dry:nanoserve", "dry:vllm"]
    assert outcome.stages == world.stages  # the callback saw the same stages
    nano = outcome.stages[1]
    assert nano.wall_seconds >= 120.0
    expected = mh.estimate_cost(
        nano.wall_seconds / 60, gpu=True, cpu_cores=plan.cpu, memory_gib=plan.memory_gib
    )
    assert nano.estimated_usd == pytest.approx(expected)
    assert outcome.estimated_usd == pytest.approx(sum(s.estimated_usd for s in outcome.stages))
    assert outcome.wall_seconds == pytest.approx(sum(s.wall_seconds for s in outcome.stages))


def test_a_failed_engine_is_in_the_stages_too(tmp_path):
    world = World(tmp_path, fail_nanoserve=RuntimeError("boom"), nanoserve_seconds=30.0)
    outcome = world.run()
    assert "dry:nanoserve" in [s.label for s in outcome.stages]


def test_the_orchestration_does_not_touch_a_ledger_file(tmp_path, monkeypatch):
    # the container never reads a ledger: the caller passes what was spent and settles afterwards
    monkeypatch.chdir(tmp_path)
    World(tmp_path).run()
    assert list(tmp_path.iterdir()) == []


def test_vllm_is_not_started_when_the_plans_time_is_used_up(tmp_path):
    plan = mh.sweep_plan("dry")
    world = World(tmp_path, nanoserve_seconds=plan.max_minutes * 60 + 1)
    outcome = world.run(plan)
    assert "run:vllm" not in world.names()
    assert any("time" in e for e in outcome.errors)
    assert "persist:nanoserve" in world.names()


def test_the_total_spend_of_a_run_stays_inside_the_cap(tmp_path):
    plan = mh.sweep_plan("reported")
    world = World(
        tmp_path, nanoserve_seconds=plan.max_minutes * 60 / 2, spent_usd=5.0 - plan.estimate_usd
    )
    outcome = world.run(
        plan
    )  # the plan fits the cap exactly: the vLLM check must not trip on rounding
    assert outcome.ok
    assert world.spent_usd + outcome.estimated_usd <= 5.0 + 1e-9


def test_the_cap_argument_is_honoured(tmp_path):
    world = World(tmp_path)
    with pytest.raises(mh.CapError):
        world.run(cap=0.01)
    assert world.names() == []


def test_the_run_outcome_names_the_plan(tmp_path):
    assert World(tmp_path).run().plan_kind == "dry"


# --- every way out of a run stops nanoserve and keeps what exists ---------------------------------


@pytest.mark.parametrize("exit_", [KeyboardInterrupt(), SystemExit(2), asyncio.CancelledError()])
def test_a_base_exception_from_nanoserve_still_persists_stops_and_propagates(tmp_path, exit_):
    world = World(tmp_path, fail_nanoserve=exit_)
    with pytest.raises(type(exit_)):
        world.run()
    assert world.names() == ["gpu_probe", "run:nanoserve", "persist:nanoserve", "stop"]
    assert [s.label for s in world.stages] == ["dry:preflight", "dry:nanoserve"]


def test_a_base_exception_from_vllm_still_persists_and_propagates(tmp_path):
    world = World(tmp_path, fail_vllm=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        world.run()
    names = world.names()
    assert names[-1] == "persist:vllm" and "run:vllm" in names
    assert [s.label for s in world.stages][-1] == "dry:vllm"


def test_a_failed_nanoserve_with_the_group_still_alive_says_so(tmp_path):
    world = World(
        tmp_path, fail_nanoserve=RuntimeError("the server died"), mem=(300,), alive=(True,)
    )
    outcome = world.run()
    names = world.names()
    assert names[:4] == ["gpu_probe", "run:nanoserve", "persist:nanoserve", "stop"]
    assert "alive" in names  # the group was looked at, not assumed dead
    assert any("process group" in e for e in outcome.errors)
    assert any("the server died" in e for e in outcome.errors)
    assert "run:vllm" not in names


def test_a_failed_nanoserve_whose_group_is_dead_has_only_the_engine_error(tmp_path):
    world = World(
        tmp_path, fail_nanoserve=RuntimeError("the server died"), mem=(300,), alive=(False,)
    )
    outcome = world.run()
    assert len(outcome.errors) == 1 and "the server died" in outcome.errors[0]
    assert "alive" in world.names()


def test_a_failing_stop_and_a_live_group_are_both_reported(tmp_path):
    world = World(
        tmp_path,
        fail_nanoserve=RuntimeError("the server died"),
        stop_error=OSError("no such process group"),
        mem=(300,),
        alive=(True,),
    )
    outcome = world.run()
    assert any("no such process group" in e for e in outcome.errors)
    assert any("process group" in e and "alive" in e for e in outcome.errors)


@pytest.mark.parametrize("which", ["mem_error", "alive_error"])
def test_a_probe_that_raises_does_not_lose_the_outcome(tmp_path, which):
    world = World(tmp_path, **{which: RuntimeError("nvidia-smi: not found")})
    outcome = world.run()  # returns
    assert "run:vllm" not in world.names()
    assert any("nvidia-smi: not found" in e for e in outcome.errors)
    assert outcome.engines["nanoserve"].ok is True
    assert "persist:nanoserve" in world.names()


def test_a_persist_failure_at_a_point_is_recorded_and_the_sweep_goes_on(tmp_path):
    world = World(
        tmp_path,
        points=[{"rate": 1.0}, {"rate": 2.0}, {"rate": 4.0}],
        point_persist_error=OSError("volume commit failed"),
    )
    outcome = world.run()
    names = world.names()
    assert names.count("persist:nanoserve:point") == 3  # every point was still offered to persist
    assert "run:vllm" in names  # the sweep was not aborted
    assert outcome.engines["nanoserve"].ok is True  # and the failure is not the engine's
    assert outcome.engines["nanoserve"].error is None
    assert not outcome.ok
    assert any(
        "persist" in e and "point" in e and "volume commit failed" in e for e in outcome.errors
    )
    assert not any(e.startswith("nanoserve failed") for e in outcome.errors)


def test_a_persist_failure_after_an_engine_is_recorded_and_not_the_engines(tmp_path):
    world = World(tmp_path, engine_persist_error=OSError("volume commit failed"))
    outcome = world.run()
    assert outcome.engines["nanoserve"].ok is True and outcome.engines["vllm"].ok is True
    assert any("persist after nanoserve failed" in e for e in outcome.errors)
    assert any("persist after vllm failed" in e for e in outcome.errors)
    assert not outcome.ok


# --- the module itself ---------------------------------------------------------------------------

TOKEN_SHAPES = [
    r"\bak-[A-Za-z0-9]{16,}",  # a Modal token id
    r"\bas-[A-Za-z0-9]{16,}",  # a Modal token secret
    r"\bhf_[A-Za-z0-9]{20,}",  # a Hugging Face token
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",  # a GitHub token
    r"\bsk-[A-Za-z0-9_-]{20,}",
    r"\bAKIA[0-9A-Z]{16}\b",  # an AWS access key id
    r"['\"][A-Za-z0-9+/=_-]{32,}['\"]",  # any long opaque quoted string
]


def token_shaped(text: str) -> list[str]:
    return [m.group(0) for pattern in TOKEN_SHAPES for m in re.finditer(pattern, text)]


def test_the_token_scan_finds_what_it_is_meant_to_find():
    for sample in (
        "ak-" + "a1B2c3D4e5F6g7H8i9J0k1",
        "as-" + "a1B2c3D4e5F6g7H8i9J0k1",
        "hf_" + "a" * 30,
        "ghp_" + "b" * 30,
        "'Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4'",
    ):
        assert token_shaped(f"x = {sample}"), sample
    assert token_shaped("RATES = {'a100_40gb_gpu_per_hour': 2.19}") == []


def test_modal_helpers_holds_no_token_shaped_literal():
    assert token_shaped(SOURCE.read_text()) == []


def test_modal_helpers_imports_only_the_standard_library():
    tree = ast.parse(SOURCE.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported


def test_importing_modal_helpers_does_not_import_modal_torch_or_env_report():
    code = (
        "import sys, bench.modal_helpers; "
        "bad = [m for m in ('modal', 'torch', 'scripts.env_report', 'triton', 'vllm') "
        "if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,  # the working directory is on the path of ``python -c``
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


# --- the reported plan, finalised in S11 Task 9 from the dry run ------------------------------------


def test_the_reported_plan_is_45_minutes_and_100_requests_per_point_for_both_workloads():
    # 100 requests per point matches the committed Apple M6 row; the hard timeout (and so the
    # reservation) did not change from the fix round of Task 6, only the number of requests.
    plan = mh.sweep_plan("reported")
    assert plan.max_minutes == 45.0
    assert [w.num_requests for w in plan.workloads] == [100, 100]
    sharegpt, fixed = plan.workloads
    assert sharegpt.rates == (1.0, 2.0, 4.0, 8.0, 16.0, math.inf)
    assert fixed.rates == (1.0, 4.0, 16.0, math.inf)
    assert (sharegpt.warmup, fixed.warmup) == (4, 4)
    assert (sharegpt.seed, fixed.seed) == (0, 0)
    assert (fixed.prompt_tokens, fixed.output_tokens) == (213, 219)
    assert plan.request_timeout == 600.0
    # the hard reservation: 45 minutes, plus the 2-minute startup allowance of the Modal job
    assert plan.estimate_usd + 2.0 * plan.hourly_usd / 60 == pytest.approx(2.2124, abs=1e-4)
