"""The container files: Dockerfile, docker-compose.yml, .dockerignore and bench/pins.py.

Text and YAML checks only: no Docker, no network. The images are built and run by the ``docker`` CI
job and by ``make docker-build``; nothing here proves the CUDA flavour works (it is never built).
"""

import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from bench import pins

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|CREDENTIAL|_KEY$", re.IGNORECASE)


def _instructions() -> list[tuple[str, str]]:
    """The Dockerfile as (INSTRUCTION, arguments) pairs: continuations joined, comments dropped."""
    joined: list[str] = []
    buffer = ""
    for raw in DOCKERFILE.read_text().splitlines():
        if not buffer and (not raw.strip() or raw.lstrip().startswith("#")):
            continue
        if raw.rstrip().endswith("\\"):
            buffer += raw.rstrip()[:-1] + " "
            continue
        joined.append(buffer + raw)
        buffer = ""
    pairs = []
    for line in joined:
        keyword, _, rest = line.strip().partition(" ")
        pairs.append((keyword.upper(), rest.strip()))
    return pairs


def _env_pairs(rest: str) -> dict[str, str]:
    """``ENV`` / ``ARG`` arguments: ``A=b C=d``, ``A b`` or ``A`` (no default)."""
    tokens = shlex.split(rest)
    if tokens and "=" not in tokens[0]:
        return {tokens[0]: " ".join(tokens[1:])}
    return {t.partition("=")[0]: t.partition("=")[2] for t in tokens}


def _names(keyword: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for kw, rest in _instructions():
        if kw == keyword:
            out.update(_env_pairs(rest))
    return out


def _compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text())


def test_compose_parses_and_pins_vllm() -> None:
    compose = _compose()
    assert set(compose["services"]) == {"nanoserve", "vllm"}
    image = compose["services"]["vllm"]["image"]
    assert image == pins.VLLM_IMAGE
    name, _, tag = image.rpartition(":")
    assert name == "vllm/vllm-openai"
    assert re.fullmatch(r"v\d+\.\d+\.\d+", tag)
    for text in (COMPOSE.read_text(), DOCKERFILE.read_text()):
        assert not re.search(r"\blatest\b", text, re.IGNORECASE)
    reservation = compose["services"]["vllm"]["deploy"]["resources"]["reservations"]["devices"][0]
    assert reservation["driver"] == "nvidia"
    assert "gpu" in reservation["capabilities"]


def test_dockerfile_sets_host_user_and_backend() -> None:
    env = _names("ENV")
    assert env["HOST"] == "0.0.0.0"
    assert env["NANOSERVE_ATTENTION_BACKEND"] in ("reference", "triton")
    users = [rest for kw, rest in _instructions() if kw == "USER"]
    assert users, "no USER instruction: the container would run as root"
    assert users[-1].split(":")[0].lower() not in ("root", "0")
    order = [kw for kw, _ in _instructions()]
    assert max(i for i, kw in enumerate(order) if kw == "USER") < order.index("CMD")


def test_dockerignore_lists_secrets_and_state() -> None:
    lines = {line.strip() for line in DOCKERIGNORE.read_text().splitlines()}
    for required in (".env", ".env.*", ".git", "models/", "artifacts/"):
        assert required in lines, f"{required} missing from .dockerignore"


def test_no_token_named_arg_or_env_and_no_copy_of_dotenv() -> None:
    names = set(_names("ARG")) | set(_names("ENV"))
    compose = _compose()
    for service in compose["services"].values():
        env = service.get("environment") or {}
        names |= set(env) if isinstance(env, dict) else {e.partition("=")[0] for e in env}
        names |= set((service.get("build") or {}).get("args") or {})
    assert names, "the name collection found nothing"
    assert not [n for n in names if SECRET_NAME.search(n)]
    for kw, rest in _instructions():
        if kw in ("COPY", "ADD"):
            sources = [t for t in shlex.split(rest) if not t.startswith("--")][:-1]
            assert not [s for s in sources if Path(s).name.startswith(".env")], rest
    assert "env_file" not in str(compose)


def test_pins_agree() -> None:
    assert pins.VLLM_IMAGE == f"vllm/vllm-openai:v{pins.VLLM_VERSION}"
    assert pins.UV_IMAGE == f"ghcr.io/astral-sh/uv:{pins.UV_IMAGE_TAG}"
    from_lines = [rest.split()[0] for kw, rest in _instructions() if kw == "FROM"]
    assert pins.UV_IMAGE in from_lines
    args = _names("ARG")
    assert args["TORCH_VERSION"] == pins.NANOSERVE_TORCH
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {p["version"].partition("+")[0] for p in lock["package"] if p["name"] == "torch"}
    assert locked == {pins.NANOSERVE_TORCH}
    assert pins.VLLM_TORCH != pins.NANOSERVE_TORCH  # why the Modal image has two environments
    assert re.fullmatch(r"\d+\.\d+\.\d+", pins.VLLM_VERSION)


def test_dockerfile_follows_the_kaggle_install_recipe() -> None:
    text = DOCKERFILE.read_text()
    assert "uv export --frozen" in text
    assert "--no-hashes --no-emit-project" in text
    assert "--no-sources --no-deps -e ." in text
    assert 'grep -v "^torch=="' in text
    assert "--extra-index-url ${TORCH_INDEX}" in text
    assert "build-essential" in text
    assert "NANOSERVE_GIT_COMMIT" in _names("ARG")


def test_pins_import_is_light() -> None:
    code = "import sys, bench.pins; assert not {'torch', 'vllm', 'modal'} & set(sys.modules)"
    subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=ROOT, check=True, env={"PYTHONPATH": "."}
    )


def test_ci_job_and_make_targets() -> None:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = ci["jobs"]["docker"]["steps"]
    runs = "\n".join(s.get("run", "") for s in steps)
    assert f"TORCH_INDEX={CPU_INDEX}" in runs
    assert 'python -c "import nanoserve"' in runs
    assert "docker compose config -q" in runs
    makefile = (ROOT / "Makefile").read_text()
    phony = next(line for line in makefile.splitlines() if line.startswith(".PHONY"))
    for target in ("docker-build", "docker-config"):
        assert target in phony.split()
        assert re.search(rf"^{target}:", makefile, re.MULTILINE)


@pytest.mark.parametrize("path", [DOCKERFILE, COMPOSE])
def test_cuda_flavour_is_marked_not_built(path: Path) -> None:
    assert "never built" in path.read_text().lower()
