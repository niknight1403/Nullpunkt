#!/usr/bin/env python3
"""Regenerate the schema copy embedded in render/render_scene.py.

render_scene.py must stay usable as a single-file Kaggle kernel, so it carries a
copy of scenes/schema/scene.schema.json. Run this after every schema change:

    python scripts/sync_embedded_schema.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "scenes" / "schema" / "scene.schema.json"
RENDER_SCRIPT = REPO_ROOT / "render" / "render_scene.py"

PATTERN = re.compile(
    r'_FALLBACK_SCHEMA_JSON = r""".*?"""',
    re.DOTALL,
)


def main() -> int:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    source = RENDER_SCRIPT.read_text(encoding="utf-8")
    if not PATTERN.search(source):
        print("ERROR: _FALLBACK_SCHEMA_JSON block not found in render_scene.py", file=sys.stderr)
        return 2
    payload = json.dumps(schema, indent=2, ensure_ascii=False).replace('"""', '\\"\\"\\"')
    replacement = f'_FALLBACK_SCHEMA_JSON = r"""{payload}"""'
    RENDER_SCRIPT.write_text(PATTERN.sub(lambda _: replacement, source, count=1), encoding="utf-8")
    print(f"embedded schema updated from {SCHEMA_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
