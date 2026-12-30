import os

import pytest
import torch


@pytest.hookimpl(trylast=True)  # after -m has deselected: a run that leaves cuda tests out is fine
def pytest_collection_modifyitems(config, items):
    skips = {
        "mps": (
            torch.backends.mps.is_available(),
            pytest.mark.skip(reason="MPS device not available"),
        ),
        "cuda": (
            torch.cuda.is_available(),
            pytest.mark.skip(reason="CUDA device not available"),
        ),
    }
    # The Kaggle runner sets NANOSERVE_REQUIRE_CUDA=1: there a missing GPU must not turn the
    # cuda tests into a green run of skips.
    if (
        os.environ.get("NANOSERVE_REQUIRE_CUDA") == "1"
        and not skips["cuda"][0]
        and any(item.get_closest_marker("cuda") for item in items)
    ):
        raise pytest.UsageError("NANOSERVE_REQUIRE_CUDA=1 but CUDA is not available")
    for item in items:
        for marker, (available, skip) in skips.items():
            if item.get_closest_marker(marker) and not available:
                item.add_marker(skip)
