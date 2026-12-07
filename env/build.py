"""Build script for the native C PufferLib 3.0.0 Ocean Splendor extension."""

from __future__ import annotations

import os
import shlex
import sys
import sysconfig
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pufferlib


def build() -> Path:
    env_dir = Path(__file__).resolve().parent
    src = env_dir / "binding.c"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = env_dir / f"binding{ext_suffix}"
    tmp_out = env_dir / f"binding{ext_suffix}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"

    py_inc = sysconfig.get_path("include")
    np_inc = np.get_include()
    ocean_inc = str(Path(pufferlib.__file__).resolve().parent / "ocean")

    cc_parts = shlex.split(os.environ.get("CC", "gcc"))
    cmd = [
        *cc_parts,
        "-shared",
        "-fPIC",
        "-O3",
        "-std=c99",
        "-D_POSIX_C_SOURCE=200809L",
        "-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION",
        "-Wall",
        "-Wextra",
        f"-isystem{py_inc}",
        f"-isystem{np_inc}",
        f"-isystem{ocean_inc}",
        f"-I{env_dir}",
        str(src),
        "-lm",
        "-o",
        str(tmp_out),
    ]
    print("Compiling:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, out)
    finally:
        if tmp_out.exists():
            tmp_out.unlink()
    print(f"Built {out} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build()
