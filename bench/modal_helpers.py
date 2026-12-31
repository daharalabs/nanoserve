"""The pure parts of the Modal benchmark run: the spend cap, the GPU check, the sweep plan and the
orchestration of the two engines (S11, D6 to D9).

Standard library only: this module imports no ``modal``, no torch and no ``scripts.env_report``
(which imports torch), so the Mac tests drive all of it with fakes. ``bench/modal_app.py`` (Task 6)
supplies the real callables.

The $5 that Sourav approved for S11 (2026-12-30) is enforced here, not only in prose:

* ``estimate_cost`` prices a run from Modal's rate card (``RATES``): GPU, CPU cores and memory;
* ``Ledger`` is the append-only JSON record of what each run was estimated to cost;
* ``assert_within_cap`` refuses a run whose estimate would take the ledger past the cap;
* ``timeout_seconds`` turns the remaining budget into the Modal function's timeout, so a function
  that hangs is killed before it spends more than is left.

Modal's billing data may lag, so the ledger's estimate is the primary figure and ``modal billing``
is a cross-check (D8).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# --- the rate card ------------------------------------------------------------------------------

# Measured with ``modal billing rates`` on 2026-12-30 (the Modal client 1.6.4, workspace of the
# profile localforindia-10). These are the only prices in this module.
RATES: dict[str, float] = {
    "a100_40gb_gpu_per_hour": 2.19,  # USD per hour, A100 (40 GB)
    "cpu_core_per_hour": 0.0473,  # USD per core per hour
    "memory_gib_per_hour": 0.008,  # USD per GiB per hour
    "volume_gib_per_month": 0.09,  # USD per GiB per month (the results Volume; not in estimate_cost)
}

# The total Sourav approved for S11 (2026-12-30: "5 dollar modal spend is approved").
DEFAULT_CAP_USD = 5.0
# The ledger file: under artifacts/, which git ignores, so no spend record is committed.
DEFAULT_LEDGER_PATH = Path("artifacts") / "modal" / "ledger.json"


class CapError(RuntimeError):
    """A run would take the spend past the cap, or there is no budget left to run in."""


class LedgerError(RuntimeError):
    """The ledger file cannot be read as a ledger. A damaged one is never treated as empty: that
    would reset the spend to zero and defeat the cap."""


def _finite_non_negative(name: str, value: float) -> None:
    if not (isinstance(value, int | float) and math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite number of 0 or more, got {value!r}")


def hourly_usd(*, gpu: bool, cpu_cores: int, memory_gib: float) -> float:
    """Price of one hour: the A100 (when ``gpu``) plus the CPU cores plus the memory.

    Derived arithmetic: ``2.19 * gpu + 0.0473 * cpu_cores + 0.008 * memory_gib`` (``RATES``).
    """
    _finite_non_negative("cpu_cores", cpu_cores)
    _finite_non_negative("memory_gib", memory_gib)
    return (
        (RATES["a100_40gb_gpu_per_hour"] if gpu else 0.0)
        + RATES["cpu_core_per_hour"] * cpu_cores
        + RATES["memory_gib_per_hour"] * memory_gib
    )


def estimate_cost(minutes: float, *, gpu: bool, cpu_cores: int, memory_gib: float) -> float:
    """Estimated USD of ``minutes`` of one container: GPU, CPU and memory (derived, from ``RATES``)."""
    _finite_non_negative("minutes", minutes)
    return hourly_usd(gpu=gpu, cpu_cores=cpu_cores, memory_gib=memory_gib) * minutes / 60.0


def assert_within_cap(spent: float, next_estimate: float, cap: float = DEFAULT_CAP_USD) -> None:
    """Raise ``CapError`` unless ``spent + next_estimate`` is at most ``cap``.

    Spending exactly the cap is allowed and a cent more is not. A NaN, an infinity or a negative
    number is a ``ValueError`` (a NaN would compare false with everything and let a run through).
    """
    _finite_non_negative("spent", spent)
    _finite_non_negative("next_estimate", next_estimate)
    _finite_non_negative("cap", cap)
    if spent + next_estimate > cap:
        raise CapError(
            f"spent ${spent:.2f} + next estimate ${next_estimate:.2f} would pass the ${cap:.2f} cap"
        )


def timeout_seconds(remaining_usd: float, hourly_usd: float) -> int:
    """The longest a function may run at ``hourly_usd`` without spending more than ``remaining_usd``.

    Whole seconds, rounded down, so the spend at the timeout is at most the remainder. ``CapError``
    when less than one second is affordable; ``ValueError`` for a NaN or a rate of 0 or less.
    """
    _finite_non_negative("remaining_usd", remaining_usd)
    if not (isinstance(hourly_usd, int | float) and math.isfinite(hourly_usd) and hourly_usd > 0):
        raise ValueError(f"hourly_usd must be a positive finite number, got {hourly_usd!r}")
    seconds = math.floor(remaining_usd * 3600.0 / hourly_usd)
    while seconds > 0 and seconds * hourly_usd / 3600.0 > remaining_usd:  # float rounding
        seconds -= 1
    if seconds < 1:
        raise CapError(f"${remaining_usd:.4f} buys less than a second at ${hourly_usd:.4f}/hour")
    return seconds


# --- the ledger ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerEntry:
    label: str
    wall_seconds: float
    estimated_usd: float


class Ledger:
    """What each run was estimated to cost: a JSON file the caller names, append-only.

    The file is ``{"entries": [{"label", "wall_seconds", "estimated_usd"}, ...]}``. ``append``
    writes the whole file through a temporary file and a rename, so a crash leaves the old or the
    new ledger, never half of one; no entry is ever changed or removed. A file that does not parse
    raises ``LedgerError``.
    """

    def __init__(self, path: Path | str = DEFAULT_LEDGER_PATH) -> None:
        self.path = Path(path)

    def entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return [
                LedgerEntry(str(e["label"]), float(e["wall_seconds"]), float(e["estimated_usd"]))
                for e in data["entries"]
            ]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise LedgerError(f"{self.path} is not a readable ledger: {error!r}") from error

    def spent(self) -> float:
        return math.fsum(e.estimated_usd for e in self.entries())

    def remaining(self, cap: float = DEFAULT_CAP_USD) -> float:
        return cap - self.spent()

    def append(self, label: str, wall_seconds: float, estimated_usd: float) -> None:
        if not label or not isinstance(label, str):
            raise ValueError("a ledger entry needs a non-empty label")
        for name, value in (("wall_seconds", wall_seconds), ("estimated_usd", estimated_usd)):
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"ledger entry {name} must be finite and 0 or more, got {value!r}")
        existing = [
            {"label": e.label, "wall_seconds": e.wall_seconds, "estimated_usd": e.estimated_usd}
            for e in self.entries()
        ]
        existing.append(
            {"label": label, "wall_seconds": wall_seconds, "estimated_usd": estimated_usd}
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps({"entries": existing}, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)


# --- the GPU check ------------------------------------------------------------------------------

# The name ``nvidia-smi`` reports for the part the baseline runs on. ``scripts.env_report`` keys its
# bandwidth table by this name without "NVIDIA " (``PINNED_BANDWIDTH_GBPS``), and imports torch, so
# the literal is kept here and ``tests/test_modal_helpers.py`` keeps the two equal.
EXPECTED_GPU_NAME = "NVIDIA A100-SXM4-40GB"
# What to run to get the report ``parse_gpu_report`` reads.
GPU_QUERY_ARGV = [
    "nvidia-smi",
    "--query-gpu=name,memory.total,driver_version",
    "--format=csv,noheader,nounits",
]


@dataclass(frozen=True)
class GpuInfo:
    name: str
    memory_mib: int
    driver: str


class WrongGpuError(RuntimeError):
    """The host's GPU is not the A100-SXM4-40GB the baseline is pinned to."""

    def __init__(self, name: str) -> None:
        super().__init__(f"expected {EXPECTED_GPU_NAME!r}, the host reports {name!r}")
        self.name = name


def parse_gpu_report(text: str) -> GpuInfo:
    """Read ``nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits``.

    One line, ``<name>, <MiB>, <driver>``. ``ValueError`` for anything else, including two GPUs
    (the Modal function asks for one, so a second line means something is wrong).
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        raise ValueError(f"expected one GPU line from nvidia-smi, got {len(lines)}: {lines!r}")
    if not lines:
        raise ValueError("nvidia-smi printed no GPU line")
    parts = [part.strip() for part in lines[0].rsplit(",", 2)]
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"cannot read an nvidia-smi GPU line: {lines[0]!r}")
    name, memory, driver = parts
    try:
        memory_mib = int(memory)
    except ValueError:
        raise ValueError(f"nvidia-smi memory.total is not a number of MiB: {lines[0]!r}") from None
    return GpuInfo(name=name, memory_mib=memory_mib, driver=driver)


def require_a100_40gb(info: GpuInfo) -> None:
    """``WrongGpuError`` unless the GPU is exactly ``EXPECTED_GPU_NAME`` (an 80 GB part is not)."""
    if info.name != EXPECTED_GPU_NAME:
        raise WrongGpuError(info.name)


# --- the sweep plan -----------------------------------------------------------------------------

Workload = Literal["sharegpt", "fixed_len"]
Engine = Literal["nanoserve", "vllm"]
WORKLOADS: tuple[Workload, ...] = ("sharegpt", "fixed_len")
ENGINES: tuple[Engine, ...] = ("nanoserve", "vllm")


@dataclass(frozen=True)
class WorkloadPlan:
    """One workload's sweep. ``prompt_tokens`` and ``output_tokens`` are for ``fixed_len`` only."""

    name: Workload
    num_requests: int
    rates: tuple[float, ...]  # requests per second; math.inf is the unthrottled point
    warmup: int
    seed: int
    prompt_tokens: int | None = None
    output_tokens: int | None = None


# PROVISIONAL (S11 Task 5). Nothing here was measured on the A100: the dry run (Task 7, visit B)
# measures how long a point takes, and the reported values below are finalised in Task 9 from those
# measurements. They are small on purpose, and ``tests/test_modal_helpers.py`` only requires that
# they fit the $5 cap.
#
# One timeout for both engines and both workloads: results with different timeouts are not
# comparable (``bench.report.headline_ratio`` compares ``client_settings``). 600 s is the
# harness's default (``bench.run_ours`` ``--request-timeout``), not a measurement.
REQUEST_TIMEOUT_S = 600.0
# The SLO of design section 11: TTFT 2000 ms, time per output token 200 ms.
SLO_TTFT_MS = 2000.0
SLO_TPOT_MS = 200.0
# The fixed-length sizes are derived (D5) from the committed Mac ShareGPT row
# (bench/results/nanoserve__apple-m6-mps__qwen-qwen3-0-6b__sharegpt.json): over its three points
# with every request ok, sum(total_prompt_tokens) / sum(num_requests) = 63771 / 300 = 212.6 and
# sum(total_completion_tokens) / sum(num_requests) = 65682 / 300 = 218.9, rounded to 213 and 219.
FIXED_PROMPT_TOKENS = 213
FIXED_OUTPUT_TOKENS = 219
# The Modal resources of the GPU function (D8): initial values, recorded in the stamp. The dry run
# checks them against the measured load (the load generator, the scheduler loop and vLLM's engine
# core are CPU-bound).
MODAL_CPU = 8
MODAL_MEMORY_MIB = 32768

_PLAN_SETTINGS: dict[str, dict[str, Any]] = {
    # dry: small, to find out what a point costs and whether both engines run (Task 7, visit B).
    "dry": {
        "max_minutes": 20.0,  # D6: visit B at most 20 minutes (a target, not a measurement)
        "sharegpt": {"num_requests": 16, "rates": (1.0, math.inf), "warmup": 2},
        "fixed_len": {"num_requests": 16, "rates": (1.0, math.inf), "warmup": 2},
    },
    # reported: the numbers of the baseline. Provisional until Task 9.
    "reported": {
        "max_minutes": 60.0,  # D6: visit C at most 60 minutes (a target, not a measurement)
        "sharegpt": {
            "num_requests": 100,
            "rates": (1.0, 2.0, 4.0, 8.0, 16.0, math.inf),
            "warmup": 4,
        },
        "fixed_len": {"num_requests": 100, "rates": (1.0, 4.0, 16.0, math.inf), "warmup": 4},
    },
}


@dataclass(frozen=True)
class SweepPlan:
    """What one Modal visit runs: the two workloads, the shared client settings, the resources."""

    kind: Literal["dry", "reported"]
    workloads: tuple[WorkloadPlan, WorkloadPlan]  # ShareGPT (the headline sweep), fixed length
    request_timeout: float  # seconds, one value for both engines and both workloads
    slo_ttft_ms: float
    slo_tpot_ms: float
    cpu: int
    memory_mib: int
    max_minutes: float  # the wall time the visit is allowed; its cost is checked against the cap

    @property
    def memory_gib(self) -> float:
        return self.memory_mib / 1024

    @property
    def hourly_usd(self) -> float:
        return hourly_usd(gpu=True, cpu_cores=self.cpu, memory_gib=self.memory_gib)

    @property
    def estimate_usd(self) -> float:
        return estimate_cost(
            self.max_minutes, gpu=True, cpu_cores=self.cpu, memory_gib=self.memory_gib
        )

    def workload(self, name: str) -> WorkloadPlan:
        for spec in self.workloads:
            if spec.name == name:
                return spec
        raise ValueError(f"unknown workload {name!r}; expected one of {', '.join(WORKLOADS)}")


def sweep_plan(kind: Literal["dry", "reported"]) -> SweepPlan:
    """The plan of a ``dry`` or a ``reported`` visit (provisional values, see above)."""
    if kind not in _PLAN_SETTINGS:
        raise ValueError(f"plan kind must be 'dry' or 'reported', got {kind!r}")
    settings = _PLAN_SETTINGS[kind]
    sharegpt = WorkloadPlan(name="sharegpt", seed=0, **settings["sharegpt"])
    fixed = WorkloadPlan(
        name="fixed_len",
        seed=0,
        prompt_tokens=FIXED_PROMPT_TOKENS,
        output_tokens=FIXED_OUTPUT_TOKENS,
        **settings["fixed_len"],
    )
    return SweepPlan(
        kind=kind,
        workloads=(sharegpt, fixed),
        request_timeout=REQUEST_TIMEOUT_S,
        slo_ttft_ms=SLO_TTFT_MS,
        slo_tpot_ms=SLO_TPOT_MS,
        cpu=MODAL_CPU,
        memory_mib=MODAL_MEMORY_MIB,
        max_minutes=settings["max_minutes"],
    )


def plan_timeout_seconds(plan: SweepPlan, remaining_usd: float) -> int:
    """The Modal function's timeout for ``plan``: the plan's own time or what the remaining budget
    buys at the plan's hourly rate, whichever is shorter."""
    return min(int(plan.max_minutes * 60), timeout_seconds(remaining_usd, plan.hourly_usd))


def _number(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def sweep_args(plan: SweepPlan, workload: Workload) -> list[str]:
    """The sweep arguments both engines get for one workload, in a fixed order.

    Built here and nowhere else: ``engine_argv`` puts this list into each engine's command
    unchanged, and ``orchestrate`` hands the same list to both runners.
    """
    spec = plan.workload(workload)
    args = [
        "--num-requests",
        str(spec.num_requests),
        "--rates",
        ",".join(_number(rate) for rate in spec.rates),
        "--warmup",
        str(spec.warmup),
        "--seed",
        str(spec.seed),
        "--request-timeout",
        _number(plan.request_timeout),
        "--slo-ttft-ms",
        _number(plan.slo_ttft_ms),
        "--slo-tpot-ms",
        _number(plan.slo_tpot_ms),
        "--workload",
        spec.name,
    ]
    if spec.name == "fixed_len":
        args += [
            "--prompt-tokens",
            str(spec.prompt_tokens),
            "--output-tokens",
            str(spec.output_tokens),
        ]
    return args


def engine_argv(
    plan: SweepPlan,
    engine: Engine,
    workload: Workload,
    *,
    python: str,
    model: str,
    model_label: str,
    tokenizer: str,
    hardware: str,
    out_dir: str,
    checkpoint_dir: str,
    venv_python: str | None = None,
    env_json: str | None = None,
    resume: bool = False,
    overwrite: bool = False,
) -> list[str]:
    """The command that runs one engine's sweep of one workload.

    ``python -m bench.run_ours --serve MODEL ...`` for nanoserve, ``python -m bench.run_vllm
    --serve MODEL --venv-python VENV ...`` for vLLM (both run in the nanoserve venv: ``python``;
    vLLM's own venv is the ``--venv-python`` argument). The engines differ only in what only one
    of them has (the command, ``--venv-python``, ``--env-json``): ``sweep_args(plan, workload)``
    goes into both unchanged, and so do the model label, the tokenizer, the hardware label and the
    directories, which the caller gives once.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}, got {engine!r}")
    if workload not in WORKLOADS:
        raise ValueError(f"workload must be one of {', '.join(WORKLOADS)}, got {workload!r}")
    if engine == "vllm" and not venv_python:
        raise ValueError("the vllm engine needs venv_python (the python of the vLLM venv)")
    module = "bench.run_ours" if engine == "nanoserve" else "bench.run_vllm"
    argv = [python, "-m", module, "--serve", model]
    if engine == "vllm":
        argv += ["--venv-python", str(venv_python)]
        if env_json:
            argv += ["--env-json", env_json]
    argv += [
        "--hardware",
        hardware,
        "--model-label",
        model_label,
        "--tokenizer",
        tokenizer,
        "--out-dir",
        out_dir,
        "--checkpoint-dir",
        checkpoint_dir,
    ]
    argv += sweep_args(plan, workload)
    if resume:
        argv.append("--resume")
    if overwrite:
        argv.append("--overwrite")
    return argv


# --- the orchestration --------------------------------------------------------------------------

# Waiting for the GPU between the engines (Review Focus 8). All three are chosen bounds, not
# measurements; the dry run (Task 7) records the idle reading and the time it took.
FREE_BOUND_MIB = 1024  # GPU memory used at or below this counts as freed
FREE_TIMEOUT_S = 60.0  # give up (abort before vLLM) after this long
FREE_POLL_S = 1.0  # seconds between two readings


@dataclass(frozen=True)
class Sweep:
    """One workload's shared sweep arguments, as the runners receive them."""

    workload: Workload
    args: tuple[str, ...]


OnPoint = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True)
class Runners:
    """The callables ``orchestrate`` drives; the Modal app supplies the real ones, tests fakes.

    * ``run_nanoserve(sweeps, on_point)`` / ``run_vllm(sweeps, on_point)``: run every sweep of that
      engine (each ``Sweep`` carries the shared arguments; the runner adds its engine's own) and
      call ``on_point`` after each finished point; they raise on failure.
    * ``stop_nanoserve()``: stop the nanoserve server's whole process group.
    * ``nanoserve_alive()``: True while any process of that group is still alive.
    * ``persist(label)``: write what exists to durable storage (the Modal Volume commit). Called
      after each point (``"<engine>:point"``) and after each engine (``"<engine>"``).
    """

    run_nanoserve: Callable[[Sequence[Sweep], OnPoint], None]
    stop_nanoserve: Callable[[], None]
    nanoserve_alive: Callable[[], bool]
    run_vllm: Callable[[Sequence[Sweep], OnPoint], None]
    persist: Callable[[str], None]


@dataclass
class EngineOutcome:
    engine: Engine
    ok: bool
    error: str | None
    wall_seconds: float


@dataclass
class RunOutcome:
    """What a visit did. ``errors`` lists everything that went wrong, in order; ``ok`` is true only
    when both engines ran to the end with nothing wrong."""

    plan_kind: str
    gpu: GpuInfo
    engines: dict[str, EngineOutcome] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and list(self.engines) == list(ENGINES)


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def orchestrate(
    plan: SweepPlan,
    runners: Runners,
    gpu_probe: Callable[[], str],
    mem_probe: Callable[[], float],
    ledger: Ledger,
    cap: float = DEFAULT_CAP_USD,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    free_bound_mib: float = FREE_BOUND_MIB,
    free_timeout_s: float = FREE_TIMEOUT_S,
    free_poll_s: float = FREE_POLL_S,
) -> RunOutcome:
    """Run nanoserve, free the GPU, run vLLM; every step is checked and every result persisted.

    1. ``assert_within_cap(ledger.spent(), plan.estimate_usd, cap)``: a refused run starts nothing
       (``CapError``, not even the GPU probe).
    2. ``gpu_probe()`` is the text of the ``nvidia-smi`` query; ``require_a100_40gb`` runs on it
       BEFORE any runner call (``WrongGpuError`` or ``ValueError`` propagate; the preflight's wall
       time is in the ledger either way).
    3. nanoserve runs, then ``persist``, then ``stop_nanoserve``. An exception from the engine is
       recorded in the outcome, not raised, and vLLM is not started after it (a pair without its
       first engine is not worth the GPU time).
    4. The wait: poll ``mem_probe`` (MiB of GPU memory used) and ``nanoserve_alive`` until the
       memory is at or below ``free_bound_mib`` and the group is dead; after ``free_timeout_s`` the
       run is aborted before vLLM, with the first engine's results already persisted.
    5. vLLM starts only if the plan's time is not used up and ``assert_within_cap`` allows the
       time left; it runs and is persisted like nanoserve.

    Each stage's wall time is added to the ledger at its end, priced by ``estimate_cost``
    (``<kind>:preflight``, ``<kind>:nanoserve`` which includes the stop and the wait,
    ``<kind>:vllm``).
    """
    assert_within_cap(ledger.spent(), plan.estimate_usd, cap)
    started = last = clock()

    def mark(stage: str) -> None:
        nonlocal last
        now = clock()
        wall = max(0.0, now - last)
        last = now
        cost = estimate_cost(wall / 60, gpu=True, cpu_cores=plan.cpu, memory_gib=plan.memory_gib)
        ledger.append(f"{plan.kind}:{stage}", wall, cost)

    try:
        gpu = parse_gpu_report(gpu_probe())
        require_a100_40gb(gpu)
    finally:
        mark("preflight")

    outcome = RunOutcome(plan_kind=plan.kind, gpu=gpu)
    sweeps = [Sweep(w.name, tuple(sweep_args(plan, w.name))) for w in plan.workloads]

    def run_engine(engine: Engine, run: Callable[[Sequence[Sweep], OnPoint], None]) -> bool:
        def on_point(point: Mapping[str, Any]) -> None:
            runners.persist(f"{engine}:point")

        began = clock()
        error: str | None = None
        try:
            run(sweeps, on_point)
        except Exception as caught:  # noqa: BLE001 - any failure is recorded; the run still returns
            error = _describe(caught)
        try:
            runners.persist(engine)
        except Exception as caught:  # noqa: BLE001
            outcome.errors.append(f"persist after {engine} failed: {_describe(caught)}")
        outcome.engines[engine] = EngineOutcome(
            engine, error is None, error, max(0.0, clock() - began)
        )
        if error is not None:
            outcome.errors.append(f"{engine} failed: {error}")
        return error is None

    def wait_for_free_gpu() -> str | None:
        """None when the GPU is free and the group dead; else why not."""
        deadline = clock() + free_timeout_s
        while True:
            used = mem_probe()
            alive = runners.nanoserve_alive()
            if used <= free_bound_mib and not alive:
                return None
            if clock() >= deadline:
                reasons = []
                if used > free_bound_mib:
                    reasons.append(f"GPU memory used is {used} MiB, above {free_bound_mib} MiB")
                if alive:
                    reasons.append("the nanoserve process group is still alive")
                return f"GPU not freed after {free_timeout_s:g} s: " + "; ".join(reasons)
            sleep(free_poll_s)

    try:
        nanoserve_ok = run_engine("nanoserve", runners.run_nanoserve)
        try:
            runners.stop_nanoserve()
        except Exception as caught:  # noqa: BLE001
            outcome.errors.append(f"stopping nanoserve failed: {_describe(caught)}")
        if not nanoserve_ok:
            return outcome
        not_freed = wait_for_free_gpu()
    finally:
        mark("nanoserve")
    if not_freed is not None:
        outcome.errors.append(not_freed + "; vLLM was not started")
        return outcome

    time_left = plan.max_minutes * 60 - (clock() - started)
    if time_left <= 0:
        outcome.errors.append(
            f"the plan's time ({plan.max_minutes:g} min) is used up; vLLM was not started"
        )
        return outcome
    try:
        assert_within_cap(
            ledger.spent(),
            estimate_cost(time_left / 60, gpu=True, cpu_cores=plan.cpu, memory_gib=plan.memory_gib),
            cap,
        )
    except CapError as caught:
        outcome.errors.append(f"{caught}; vLLM was not started")
        return outcome
    try:
        run_engine("vllm", runners.run_vllm)
    finally:
        mark("vllm")
    return outcome
