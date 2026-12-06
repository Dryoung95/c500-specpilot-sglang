#!/usr/bin/env python3
"""Reassemble the engine used for the frozen C500 C1 quality result."""

import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from build_engine import tree_sha


SETTING = "c500_cl_qwen38-27b_dflash2"
FINAL_SHA = "2d6208842f31da06baa7cc7c1221f3608f4b31cb69bf4ca224fa0deaa05921af"
C1_SHA = "23e212ad47f65c9f9cd704f18c048a794d69de2f9eb6d48df8bbf4e07fa87598"
PATCH = Path(__file__).with_name("c500-c1-4.02x.patch")


def check_existing(engine):
    marker = engine / "TREE_SHA"
    if not marker.is_file() or marker.read_text().strip() != C1_SHA:
        raise SystemExit(f"Unexpected engine at {engine}. Choose a new SPECPILOT_WORK directory.")


def build(engine):
    if engine.exists():
        check_existing(engine)
        return
    engine.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-c1-", dir=engine.parent) as temp:
        staged = Path(temp) / "engine"
        subprocess.run(
            [sys.executable, str(REPO / "scripts/build_engine.py"), SETTING, "final", str(staged)],
            check=True,
        )
        marker = staged / "TREE_SHA"
        if marker.read_text().strip() != FINAL_SHA:
            raise SystemExit("The base engine differs from the frozen final. Use the release commit.")
        subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=staged, check=True)
        subprocess.run(["git", "apply", str(PATCH)], cwd=staged, check=True)
        marker.unlink()
        if tree_sha(staged) != C1_SHA:
            raise SystemExit("The patched engine differs from the frozen C1 result.")
        marker.write_text(C1_SHA + "\n")
        try:
            staged.rename(engine)
        except OSError:
            if not engine.exists():
                raise
            check_existing(engine)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
