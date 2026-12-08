# Legal Lens - LLM-based legal document analysis pipeline
#
# v2. The marker below is not decoration: the conda env has v1 pip-installed in
# editable mode, so a bare `import src` from any working directory other than this
# repo root resolves to HOME/legal_lens/src instead of this one. Scripts import
# scripts/_bootstrap.py first, which puts this repo ahead of v1 on sys.path and then
# asserts on this marker. A v2 script silently executing v1 code is the exact class of
# defect v2 exists to remove.
REPO_TAG = "v2"

from pathlib import Path as _Path

REPO_ROOT = _Path(__file__).resolve().parent.parent
