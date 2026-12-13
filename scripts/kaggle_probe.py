"""A diagnostic that the Kaggle kernel runs after the install, on every marker.

    /tmp/venv/bin/python -m scripts.kaggle_probe

It prints what the T4 session looks like, so that the numbers in the ledger come from the log
and not from memory: the environment (Python, torch, its CUDA build and architectures, Triton,
the GPU), the ``/kaggle/input`` tree, a file-by-file check of the downloaded Gemma against the
sha256 manifest in ``scripts/kaggle_run.py``, and, when Gemma was downloaded, one float16
prefill of a prompt past Gemma's 512-token window with ``isfinite`` of the final hidden states
and of the last row's logits (Gemma 3 has been reported to overflow float16; the model's forward
does not expose per-layer outputs, so this sees the last layer's output, not an intermediate
layer that overflows and recovers).

The result is diagnostic: it goes to ``run.log`` and the exit code is always 0. A section that
raises is logged with its traceback and the next section still runs.
"""

from __future__ import annotations

import hashlib
import sys
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path

from scripts import kaggle_run

INPUT_ROOT = "/kaggle/input"
TREE_DEPTH = 4
TREE_MAX_LINES = 200
PROMPT_TOKENS = 640  # past Gemma 3's 512-token sliding window, with room to spare (> 600)
BLOCK_SIZE = 16


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_manifest(directory: Path, manifest: dict[str, str]) -> dict[str, str]:
    """``{relative name: "OK" | "MISMATCH" | "MISSING"}`` for each file of ``manifest``."""
    results: dict[str, str] = {}
    for name, expected in manifest.items():
        path = directory / name
        if not path.is_file():
            results[name] = "MISSING"
        else:
            results[name] = "OK" if sha256_file(path) == expected else "MISMATCH"
    return results


def count_model_safetensors(directory: Path) -> int:
    """How many files named ``model.safetensors`` lie anywhere under ``directory``."""
    return sum(1 for path in directory.rglob("model.safetensors") if path.is_file())


def tree_lines(root: Path, max_depth: int = TREE_DEPTH, max_lines: int = TREE_MAX_LINES) -> list:
    """The tree under ``root`` as indented lines, directories first, cut at ``max_depth``."""
    lines: list[str] = []

    def walk(directory: Path, depth: int) -> None:
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        except OSError as error:
            lines.append("  " * depth + f"<unreadable: {error}>")
            return
        for entry in entries:
            if len(lines) >= max_lines:
                return
            is_dir = entry.is_dir()
            lines.append("  " * depth + entry.name + ("/" if is_dir else ""))
            if is_dir and depth + 1 < max_depth:
                walk(entry, depth + 1)

    walk(root, 0)
    if len(lines) >= max_lines:
        lines.append(f"... cut at {max_lines} lines")
    return lines


def prompt_ids(n: int = PROMPT_TOKENS) -> list[int]:
    """A fixed prompt of ``n`` token ids, away from the special ids at the bottom of a vocabulary."""
    return [1000 + (i * 37) % 5000 for i in range(n)]


def print_environment() -> None:
    import torch

    print("== environment ==")
    print(f"python {sys.version.split()[0]}")
    print(f"torch {torch.__version__}, torch.version.cuda {torch.version.cuda}")
    try:
        import triton

        print(f"triton {triton.__version__}")
    except ImportError as error:
        print(f"triton not importable: {error}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"arch list: {torch.cuda.get_arch_list()}")
    if torch.cuda.is_available():
        print(f"device_count: {torch.cuda.device_count()}")
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        print(f"capability: {torch.cuda.get_device_capability(0)}")
    else:
        print("CUDA is not available here: GPU facts skipped")


def print_input_tree() -> None:
    print(f"== {INPUT_ROOT} ==")
    root = Path(INPUT_ROOT)
    if not root.is_dir():
        print(f"{INPUT_ROOT} does not exist")
        return
    for line in tree_lines(root):
        print(line)


def check_gemma() -> Path | None:
    """Print the manifest check; return the Gemma directory when it exists, else None."""
    print("== Gemma download ==")
    directory = Path(kaggle_run.GEMMA_DIR)
    if not directory.is_dir():
        print(f"Gemma checks skipped: {directory} does not exist (this marker downloads no Gemma)")
        return None
    manifest = kaggle_run.GEMMA_MANIFEST
    if not manifest:
        print("GEMMA_MANIFEST is empty: nothing to compare the download with")
    for name, status in compare_manifest(directory, manifest).items():
        print(f"{status} {name}")
    count = count_model_safetensors(directory)
    print(f"exactly one model.safetensors: {'yes' if count == 1 else 'NO'} ({count} found)")
    extra = sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())
    print(f"files in the directory not in the manifest: {[n for n in extra if n not in manifest]}")
    return directory


def fp16_prefill(model_dir: Path) -> None:
    """One float16 prefill of a prompt past the window; log whether the outputs are finite."""
    import torch

    print("== Gemma float16 prefill ==")
    if not torch.cuda.is_available():
        print("FP16 prefill skipped: CUDA is not available")
        return
    from nanoserve.attention import AttentionMetadata
    from nanoserve.kv import KVCache
    from nanoserve.model import build_model

    model, config, _ = build_model(str(model_dir), device="cuda", dtype=torch.float16)
    ids = prompt_ids()
    n = len(ids)
    num_blocks = -(-n // BLOCK_SIZE) + 1
    kv = KVCache(
        model.num_layers,
        num_blocks,
        BLOCK_SIZE,
        model.num_kv_heads,
        model.head_dim,
        model.dtype,
        model.device,
    )
    slots = torch.arange(n, dtype=torch.int64, device="cuda")
    meta = AttentionMetadata.from_context_slots([slots], [n])
    with torch.inference_mode():
        hidden = model.forward(
            torch.tensor(ids, dtype=torch.int64, device="cuda"),
            torch.arange(n, dtype=torch.int64, device="cuda"),
            kv,
            meta,
        )
        logits = model.compute_logits(hidden, torch.tensor([n - 1], device="cuda"))
    print(f"prompt tokens: {n}, model_type: {config.model_type}")
    print(f"final hidden states finite: {bool(torch.isfinite(hidden).all())}")
    print(f"last-row logits finite: {bool(torch.isfinite(logits).all())}")
    finite = hidden[torch.isfinite(hidden)]
    if finite.numel():
        print(f"final hidden states max abs (finite entries): {finite.abs().max().item():.4g}")


def _section(name: str, step: Callable[[], object]) -> object:
    try:
        return step()
    except Exception:  # noqa: BLE001 - a diagnostic must not stop at its first failure
        print(f"!! section {name} raised (diagnostic only):")
        print(traceback.format_exc())
        return None


def main(argv: Sequence[str] | None = None) -> int:
    _section("environment", print_environment)
    _section("input tree", print_input_tree)
    directory = _section("gemma download", check_gemma)
    if isinstance(directory, Path):
        _section("fp16 prefill", lambda: fp16_prefill(directory))
    else:
        print("FP16 prefill skipped: no Gemma download")
    print("probe done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
