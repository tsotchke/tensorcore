"""Validate generated INDEX.md and folder README.md documentation indexes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_build_doc_indexes_outputs_are_present_and_well_formed() -> None:
    root_index = ROOT / "INDEX.md"
    assert root_index.is_file(), "INDEX.md must exist at repository root"
    index_text = root_index.read_text(encoding="utf-8")
    assert "build_doc_indexes.py" in index_text
    assert "](" in index_text

    docs_index = ROOT / "docs" / "INDEX.md"
    assert docs_index.is_file(), "docs/INDEX.md must exist"
    assert "](" in docs_index.read_text(encoding="utf-8")

    for folder in ("docs/campaigns", "docs/design", "docs/releases", "docs/research"):
        readme = ROOT / folder / "README.md"
        if (ROOT / folder).is_dir():
            assert readme.is_file(), f"{folder}/README.md must exist"
            assert "](" in readme.read_text(encoding="utf-8")

    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_doc_indexes.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"build_doc_indexes.py --check failed: {res.stderr}\n{res.stdout}"
