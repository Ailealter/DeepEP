"""Exercise forward aggregation and the local copy budget without a device runtime."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def test_forward_expert_rows(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required for forward row mapping tests")
    source = Path(__file__).with_name("forward_expert_rows.cpp")
    native = source.parents[1] / "csrc"
    (tmp_path / "catlass").mkdir()
    (tmp_path / "catlass/catlass.hpp").write_text("#pragma once\n#define CATLASS_DEVICE\n", encoding="utf-8")
    binary = tmp_path / ("rows.exe" if sys.platform == "win32" else "rows")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            f"-I{native}",
            f"-I{native / 'catccos_overlay/include'}",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=10)
