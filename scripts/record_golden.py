"""Record the golden greedy token ids of a real model on one device.

    uv run python scripts/record_golden.py --model Qwen/Qwen3-0.6B --device cpu
    uv run python scripts/record_golden.py --model google/gemma-3-1b-it --device mps
    python scripts/record_golden.py --model Qwen/Qwen3-0.6B --device cuda --dtype float16

The ids are regression data, regenerated only on purpose with this command. For each model the
script builds a fixed set of cases (three short text prompts, one text prompt longer than the
chunk budget, one chat that ends on an EOS id, and for Gemma one prompt past its 512-token
sliding window), submits ALL cases of the pair to ONE engine together (greedy, the batch
composition is part of the recorded configuration because MPS BF16 depends on it), and does
that twice with a fresh engine each time. It refuses to write anything unless both runs give
identical ids. On CPU FP32 it also runs Hugging Face ``generate(do_sample=False)`` per case as an
independent oracle and stores ``hf_match_len``: the minimum, over the cases that diverge from HF,
of the number of leading ids that case shares with HF; a case that matches HF in full (same ids,
same length) does not diverge and counts in full, and if no case diverges it is the length of the
longest engine output. The test compares ``hf_match_len`` leading ids of every case, which holds
for a fully matching case of any length. A case that shares fewer than ``MIN_HF_MATCH`` ids with
HF while either side has more ids is reported and nothing is written (pick another prompt, do
not lower the bar).

Weights are read from ``$MODEL_DIR`` (default ``<repo>/models``), like the tests.

``--dtype`` defaults to ``default_dtype(device)``, so the CPU and MPS files are unchanged. A
CUDA file also stores an ``env`` entry (torch, CUDA, Triton, GPU and driver, read by the recorder
itself); the Hugging Face oracle runs on CPU only, so a CUDA file has ``hf_match_len`` None.

The output is ``tests/golden/<model with "/" as "__">.<device>.<dtype>.json``. The ids are exact
only on the machine and the torch and transformers versions recorded in the file.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

from nanoserve.config import EngineConfig, SamplingParams, default_dtype
from nanoserve.engine import LLMEngine
from nanoserve.model.loader import load_config
from nanoserve.tokenizer import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
MODELS = ("Qwen/Qwen3-0.6B", "google/gemma-3-1b-it")
DEVICES = ("cpu", "mps", "cuda")
DTYPES = ("float32", "float16", "bfloat16")

MAX_TOKENS = 24
BLOCK_SIZE = 16
MAX_NUM_BATCHED_TOKENS = 256
SEED = 1234
# 128 blocks of 16 tokens: the longest batch below needs under 80, so nothing is preempted.
NUM_KV_BLOCKS = 128
MIN_HF_MATCH = 12
GEMMA_WINDOW = 512
BATCH_NOTE = "all cases submitted together"

SHORT_PROMPTS = {
    "short-1": "The capital of France is",
    "short-2": 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "short-3": (
        "In 1969 the Apollo 11 mission landed the first humans on the Moon. Neil Armstrong and "
        "Buzz Aldrin spent about two and a half hours walking on the surface while Michael "
        "Collins"
    ),
}

NOTES = [
    "The abacus helped merchants count long before anyone wrote down a number system.",
    "Charles Babbage designed a mechanical engine that could be programmed with punched cards.",
    "Ada Lovelace described how such a machine might compute a sequence of Bernoulli numbers.",
    "Vacuum tubes replaced mechanical relays and made electronic computers hundreds of times faster.",
    "The transistor, invented in 1947, shrank the switch and cut the heat it produced.",
    "Integrated circuits put many transistors on one slice of silicon.",
    "Early programmers fed their machines with paper tape and decks of punched cards.",
    "Assembly language gave the machine instructions short names that people could remember.",
    "FORTRAN let scientists write formulas that looked like the mathematics on their blackboards.",
    "Time sharing let many users work on one large computer at once through their terminals.",
    "UNIX was rewritten in C so that it could move from one kind of hardware to another.",
    "Personal computers brought the machine from the laboratory to the kitchen table.",
    "Graphical interfaces replaced typed commands with windows, icons and a pointer.",
    "The internet joined separate networks into one system that spans the whole planet.",
    "Search engines indexed the web so that a question could find its answer in a moment.",
    "Smartphones put a networked computer in the pocket of every traveller.",
    "Graphics processors, built for games, turned out to be well suited to neural networks.",
    "Large language models learn to predict the next word from enormous amounts of text.",
    "Serving such a model well means keeping the processor busy with batches of requests.",
    "A paged cache lets every request grow its memory one small block at a time.",
]


def numbered_notes(count: int) -> str:
    """A fixed text of ``count`` numbered notes, cycling through ``NOTES`` (deterministic)."""
    return " ".join(f"Note {i + 1}: {NOTES[i % len(NOTES)]}" for i in range(count))


# How many notes make the long prompts; chosen by measurement (token counts are asserted below).
LONG_NOTES = {"Qwen/Qwen3-0.6B": 14, "google/gemma-3-1b-it": 14}
WINDOW_NOTES = {"google/gemma-3-1b-it": 30}

CHAT_MESSAGES = {
    "Qwen/Qwen3-0.6B": [
        {
            "role": "user",
            "content": "What is the capital of France, and what river runs through it? Answer in one short sentence. /no_think",
        }
    ],
    "google/gemma-3-1b-it": [
        {
            "role": "user",
            "content": "What is the capital of France, and what river runs through it? Answer in one short sentence.",
        }
    ],
}
CHAT_MAX_TOKENS = {"Qwen/Qwen3-0.6B": 48, "google/gemma-3-1b-it": 48}


def case_specs(model: str) -> list[dict]:
    """The cases of one model, in submission order: text cases carry ``prompt_text``, chat
    cases ``messages``; every case has its own ``max_tokens``."""
    specs = [
        {"name": name, "prompt_text": text, "max_tokens": MAX_TOKENS}
        for name, text in SHORT_PROMPTS.items()
    ]
    specs.append(
        {
            "name": "long-chunked",
            "prompt_text": numbered_notes(LONG_NOTES[model]),
            "max_tokens": MAX_TOKENS,
        }
    )
    specs.append(
        {"name": "chat", "messages": CHAT_MESSAGES[model], "max_tokens": CHAT_MAX_TOKENS[model]}
    )
    if model in WINDOW_NOTES:
        specs.append(
            {
                "name": "past-window",
                "prompt_text": numbered_notes(WINDOW_NOTES[model]),
                "max_tokens": MAX_TOKENS,
            }
        )
    return specs


def golden_path(model: str, device: str, dtype: str, out_dir: Path = GOLDEN_DIR) -> Path:
    return out_dir / f"{model.replace('/', '__')}.{device}.{dtype}.json"


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def checkpoint_path(model: str) -> str:
    """The checkpoint directory under ``$MODEL_DIR`` (else ``<repo>/models``), like the tests."""
    model_dir = os.environ.get("MODEL_DIR") or str(REPO_ROOT / "models")
    path = Path(model_dir) / model.replace("/", "__")
    if not (path / "model.safetensors").is_file():
        gated = model == "google/gemma-3-1b-it"  # gated: needs the HF token from .env
        command = "uv run --env-file .env python" if gated else "uv run python"
        raise SystemExit(
            f"the weights of {model} are missing: expected {path}/model.safetensors. "
            f"Download them with: {command} scripts/download_model.py --model {model} "
            f"--model-dir {model_dir}"
        )
    return str(path)


def free(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def tokenize_cases(tokenizer: Tokenizer, specs: list[dict]) -> list[list[int]]:
    """Prompt ids: text through ``encode`` (special tokens added: Gemma gets one BOS), chat
    through the model's template (Gemma's template already starts with BOS)."""
    ids = []
    for spec in specs:
        if "messages" in spec:
            ids.append(tokenizer.apply_chat_template(spec["messages"]))
        else:
            ids.append(tokenizer.encode(spec["prompt_text"]))
    return ids


def run_engine(
    config: EngineConfig, prompt_ids: list[list[int]], max_tokens: list[int]
) -> list[tuple[list[int], str | None]]:
    """Greedy run of ``prompt_ids`` in ONE engine, all submitted before the first step.

    Returns ``(output_token_ids, finish_reason)`` per prompt, in prompt order.
    """
    engine = LLMEngine(config)
    try:
        seqs = [
            engine.add_request(
                prompt_token_ids=list(ids),
                sampling_params=SamplingParams(temperature=0.0, max_tokens=limit, ignore_eos=False),
                request_id=f"golden-{index}",
            )
            for index, (ids, limit) in enumerate(zip(prompt_ids, max_tokens, strict=True))
        ]
        while engine.has_unfinished():
            engine.step()
        return [(list(seq.output_token_ids), seq.finish_reason) for seq in seqs]
    finally:
        del engine
        free(config.device)


def hf_greedy_ids(path: str, prompt_ids: list[list[int]], max_tokens: list[int]) -> list[list[int]]:
    """HF ``generate(do_sample=False)`` with its KV cache, float32, eager attention, on CPU,
    one prompt at a time. The EOS id that ends a sequence is included, as in the engine, and
    the stop ids are the engine's own (``load_config(path).eos_token_ids``), passed explicitly."""
    eos_token_ids = load_config(path).eos_token_ids
    hf = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    out = []
    with torch.inference_mode():
        for ids, limit in zip(prompt_ids, max_tokens, strict=True):
            tensor = torch.tensor([ids], dtype=torch.int64)
            generated = hf.generate(
                tensor,
                attention_mask=torch.ones_like(tensor),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=limit,
                eos_token_id=eos_token_ids,
            )
            out.append(generated[0, len(ids) :].tolist())
    del hf
    free("cpu")
    return out


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def gpu_name() -> str | None:
    """The name of CUDA device 0, or None when torch sees no CUDA device."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def driver_version() -> str:
    """The NVIDIA driver version from ``nvidia-smi``, or ``unknown`` when it cannot be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = out.strip().splitlines()
    return lines[0].strip() if lines else "unknown"


def cuda_env() -> dict[str, str]:
    """The environment a CUDA golden file was recorded in: ``torch``, ``cuda``
    (``torch.version.cuda``), ``triton``, ``gpu`` and ``driver``."""
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        triton_version = "unknown"
    return {
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "triton": triton_version,
        "gpu": gpu_name() or "unknown",
        "driver": driver_version(),
    }


def on_macos() -> bool:
    return sys.platform == "darwin"


def machine_note() -> str:
    chip = platform.processor() or platform.machine()
    if on_macos():
        try:
            chip = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    else:  # Linux has no sysctl: name the GPU when there is one
        gpu = gpu_name()
        if gpu is not None:
            chip = f"{gpu} on {chip}" if chip else gpu
    return (
        f"{chip}, torch {torch.__version__}, transformers {transformers.__version__}. The ids "
        "are exact only on this machine and these versions; regenerate on purpose with "
        "scripts/record_golden.py."
    )


def check_cases(path: str, specs: list[dict], ids: list[list[int]], runs) -> None:
    """Refuse a recording whose cases do not satisfy their criteria (see the task)."""
    chunk = MAX_NUM_BATCHED_TOKENS
    eos = load_config(path).eos_token_ids
    for spec, prompt, (out, reason) in zip(specs, ids, runs, strict=True):
        name = spec["name"]
        if name == "long-chunked" and not len(prompt) > max(chunk, 2 * BLOCK_SIZE):
            raise SystemExit(f"{name}: {len(prompt)} prompt tokens, need more than {chunk}")
        if name == "past-window" and not GEMMA_WINDOW + 64 <= len(prompt) <= GEMMA_WINDOW + 128:
            raise SystemExit(f"{name}: {len(prompt)} prompt tokens, want about 600")
        if name == "chat" and (reason != "stop" or out[-1] not in eos):
            raise SystemExit(
                f"chat did not end on an EOS id within {spec['max_tokens']} tokens "
                f"(finish_reason {reason!r}, {len(out)} ids): raise its max_tokens"
            )
        if name != "chat" and reason != "length":
            raise SystemExit(f"{name}: finish_reason {reason!r}, expected 'length'; pick a prompt")


def check_hf_matches(matches: dict[str, tuple[int, int, int]]) -> None:
    """Refuse a case that shares fewer than ``MIN_HF_MATCH`` ids with HF while either side goes on.

    ``matches`` maps a case name to ``(common prefix, engine length, HF length)``. A case that
    is short on both sides and equal (for example a reply of 8 ids that both end on EOS) passes.
    An engine output shorter than ``MIN_HF_MATCH`` ids while HF produced more is refused too.
    """
    short = {
        name: values
        for name, values in matches.items()
        if values[0] < MIN_HF_MATCH and (values[0] < values[1] or values[0] < values[2])
    }
    if short:
        raise SystemExit(f"fewer than {MIN_HF_MATCH} ids shared with HF: {short}; nothing written")


def resolve_dtype(device: str, dtype_arg: str | None) -> torch.dtype:
    """``--dtype`` when given, else ``default_dtype(device)`` (so the CPU and MPS files keep theirs)."""
    return default_dtype(device) if dtype_arg is None else getattr(torch, dtype_arg)


def record(
    model: str, device: str, out_dir: Path = GOLDEN_DIR, dtype_arg: str | None = None
) -> Path:
    dtype = resolve_dtype(device, dtype_arg)
    path = checkpoint_path(model)
    tokenizer = Tokenizer(path)
    specs = case_specs(model)
    ids = tokenize_cases(tokenizer, specs)
    limits = [spec["max_tokens"] for spec in specs]
    config = EngineConfig(
        model=path,
        device=device,
        dtype=dtype,
        seed=SEED,
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        num_kv_blocks=NUM_KV_BLOCKS,
    )

    runs = []
    for attempt in (1, 2):
        start = time.perf_counter()
        runs.append(run_engine(config, ids, limits))
        print(f"run {attempt}: {time.perf_counter() - start:.1f} s", flush=True)
    if runs[0] != runs[1]:
        for spec, first, second in zip(specs, *runs, strict=True):
            if first != second:
                print(f"DIFFERS {spec['name']}: {first} vs {second}", file=sys.stderr)
        raise SystemExit("the two runs disagree: nothing written")
    first_run = runs[0]
    check_cases(path, specs, ids, first_run)

    hf_match_len = None
    if device == "cpu":
        start = time.perf_counter()
        hf_out = hf_greedy_ids(path, ids, limits)
        print(f"hf generate: {time.perf_counter() - start:.1f} s", flush=True)
        matches = {}
        diverging = []
        for spec, (engine_out, _), hf_ids in zip(specs, first_run, hf_out, strict=True):
            n = common_prefix(engine_out, hf_ids)
            matches[spec["name"]] = (n, len(engine_out), len(hf_ids))
            if not (n == len(engine_out) == len(hf_ids)):  # a full match does not diverge
                diverging.append(n)
        print("hf match per case (common, engine length, hf length):", matches)
        check_hf_matches(matches)
        hf_match_len = min(diverging) if diverging else max(len(o) for o, _ in first_run)

    cases = []
    for spec, prompt, (out, reason) in zip(specs, ids, first_run, strict=True):
        case = {"name": spec["name"]}
        if "messages" in spec:
            case["messages"] = spec["messages"]
        else:
            case["prompt_text"] = spec["prompt_text"]
        case.update(
            max_tokens=spec["max_tokens"],
            prompt_token_ids=prompt,
            output_token_ids=out,
            finish_reason=reason,
        )
        cases.append(case)
    golden = {
        "model": model,
        "device": device,
        "dtype": dtype_name(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "machine_note": machine_note(),
        "max_tokens": MAX_TOKENS,
        "engine": {
            "block_size": BLOCK_SIZE,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "num_kv_blocks": NUM_KV_BLOCKS,
            "seed": SEED,
        },
        "batch": BATCH_NOTE,
        "hf_match_len": hf_match_len,
        "cases": cases,
    }
    if device == "cuda":
        golden["env"] = cuda_env()
    target = golden_path(model, device, dtype_name(dtype), out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(golden, indent=1) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--device", required=True, choices=DEVICES)
    parser.add_argument(
        "--dtype",
        choices=DTYPES,
        default=None,
        help="the engine dtype (default: default_dtype(device))",
    )
    parser.add_argument("--out-dir", type=Path, default=GOLDEN_DIR)
    args = parser.parse_args(argv)
    target = record(args.model, args.device, args.out_dir, args.dtype)
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
