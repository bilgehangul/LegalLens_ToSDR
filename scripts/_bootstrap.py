"""Make `import src` resolve to *this* repo, and prove that it did.

Import this before any `from src...` import::

    import _bootstrap  # noqa: F401  (must precede src imports)
    from src.pipelines.base import ...

Why this exists: the `legallens` conda env has v1 installed in editable mode
(`HOME/legal_lens`). `python scripts/foo.py` puts *scripts/* on sys.path[0], not
the repo root, so a bare `import src` falls through to the editable install and a v2
script executes v1 code with no error and no warning. That is silent, and it is the
same failure mode -- an arm quietly running something other than what it claims -- that
v2 was built to eliminate.

Two mechanisms, because one of them can be defeated by an earlier import:
  1. Put this repo root at the front of sys.path.
  2. Assert the loaded `src` package is this one; raise loudly if not.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Front of the path, and only once.
_root = str(REPO_ROOT)
if sys.path and sys.path[0] == _root:
    pass
else:
    while _root in sys.path:
        sys.path.remove(_root)
    sys.path.insert(0, _root)

import src  # noqa: E402

_loaded = Path(src.__file__).resolve().parent.parent
if _loaded != REPO_ROOT or getattr(src, "REPO_TAG", None) != "v2":
    raise ImportError(
        f"wrong `src` package loaded.\n"
        f"  expected: {REPO_ROOT}/src  (REPO_TAG='v2')\n"
        f"  got:      {_loaded}/src  (REPO_TAG={getattr(src, 'REPO_TAG', None)!r})\n"
        f"This usually means v1 was imported first, via the editable install in the "
        f"conda env. Import _bootstrap before any `from src...` import."
    )
