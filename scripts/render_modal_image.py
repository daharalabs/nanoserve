"""Print the Dockerfile text the installed Modal client would build ``bench/modal_app.py``'s image
from (S11 Task 6, fix round 2). Offline: no Modal API call, no credentials.

Run it with the Python of the installed client, from the repository root, naming the expected
profile (it is only a name; nothing is read from a config file):

    MODAL_PROFILE=localforindia-10 MODAL_CONFIG_PATH=/nonexistent \\
        ~/.local/share/uv/tools/modal/bin/python scripts/render_modal_image.py [BUILDER_VERSION]

Each layer is a block that starts with ``FROM`` and ends with a ``#---layer---`` line. The client
writes the text of a layer from a function it keeps; this script spies on the private
``_Image._from_args`` while the module is imported to collect those functions, so it may need a
change when the client does. ``tests/test_modal_app.py`` runs it when the client is installed and
checks that every line is a Dockerfile instruction, a comment or a continuation.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILDER_VERSION = "2025.06"


def main(argv: list[str]) -> int:
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(ROOT))
    import modal._image as modal_image

    functions = []
    original = modal_image._Image._from_args

    def spy(*args, **kwargs):
        if kwargs.get("dockerfile_function") is not None:
            functions.append(kwargs["dockerfile_function"])
        return original(*args, **kwargs)

    modal_image._Image._from_args = staticmethod(spy)
    spec = importlib.util.spec_from_file_location("modal_app", ROOT / "bench" / "modal_app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["modal_app"] = module
    spec.loader.exec_module(module)
    version = argv[0] if argv else DEFAULT_BUILDER_VERSION
    for function in functions:
        print("\n".join(function(version).commands))
        print("#---layer---")
    print(f"layers: {len(functions)}, builder version {version}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
