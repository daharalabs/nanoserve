"""The device-skip hook in tests/conftest.py must key off real markers only."""

import pathlib

import pytest
import torch

pytest_plugins = ["pytester"]

CONFTEST = (pathlib.Path(__file__).parent / "conftest.py").read_text()

INI = """
[pytest]
addopts = --strict-markers
asyncio_default_fixture_loop_scope = function
markers =
    mps: needs an Apple MPS device
    cuda: needs a CUDA device
"""


@pytest.fixture
def no_devices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


@pytest.fixture
def inner(pytester):
    pytester.makeini(INI)
    pytester.makeconftest(CONFTEST)
    return pytester


def test_parametrize_ids_named_after_devices_are_not_skipped(inner, no_devices):
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
        def test_id_only(device):
            assert isinstance(device, str)
        """
    )
    inner.runpytest().assert_outcomes(passed=3)


def test_marked_tests_are_skipped_when_device_is_unavailable(inner, no_devices):
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            raise AssertionError("must be skipped")

        @pytest.mark.mps
        def test_needs_mps():
            raise AssertionError("must be skipped")

        def test_plain():
            pass
        """
    )
    inner.runpytest().assert_outcomes(passed=1, skipped=2)


def test_marked_tests_run_when_device_is_available(inner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            pass

        @pytest.mark.mps
        def test_needs_mps():
            pass
        """
    )
    inner.runpytest().assert_outcomes(passed=2)


def test_require_cuda_turns_skip_into_error(inner, no_devices, monkeypatch):
    monkeypatch.setenv("NANOSERVE_REQUIRE_CUDA", "1")
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            raise AssertionError("must not run")
        """
    )
    result = inner.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*NANOSERVE_REQUIRE_CUDA=1 but CUDA is not available*"])


def test_without_require_cuda_cuda_tests_skip(inner, no_devices, monkeypatch):
    monkeypatch.delenv("NANOSERVE_REQUIRE_CUDA", raising=False)
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            raise AssertionError("must be skipped")
        """
    )
    inner.runpytest().assert_outcomes(skipped=1)


def test_require_cuda_needs_a_collected_cuda_test(inner, no_devices, monkeypatch):
    # only a collected cuda test makes a missing GPU an error: a run that deselects them is fine
    monkeypatch.setenv("NANOSERVE_REQUIRE_CUDA", "1")
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            raise AssertionError("must not run")

        def test_plain():
            pass
        """
    )
    inner.runpytest("-m", "not cuda").assert_outcomes(passed=1, deselected=1)


def test_require_cuda_only_counts_the_value_1(inner, no_devices, monkeypatch):
    monkeypatch.setenv("NANOSERVE_REQUIRE_CUDA", "0")
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            raise AssertionError("must be skipped")
        """
    )
    inner.runpytest().assert_outcomes(skipped=1)


def test_require_cuda_is_quiet_when_cuda_is_available(inner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setenv("NANOSERVE_REQUIRE_CUDA", "1")
    inner.makepyfile(
        """
        import pytest

        @pytest.mark.cuda
        def test_needs_cuda():
            pass
        """
    )
    inner.runpytest().assert_outcomes(passed=1)
