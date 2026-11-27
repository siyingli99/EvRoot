#!/usr/bin/env python3
"""Build sidecar CUDA tangent extension (does not touch gsplat site-packages)."""
from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent

if not os.environ.get("CUDA_HOME"):
    for cand in ("/usr/local/cuda-12.8", "/usr/local/cuda"):
        if Path(cand).exists():
            os.environ["CUDA_HOME"] = cand
            break

setup(
    name="eventgs_cuda_tangent",
    ext_modules=[
        CUDAExtension(
            name="eventgs_cuda_tangent",
            depends=[str(path) for path in sorted(HERE.glob('*.cuh'))],
            sources=[
                str(HERE / "bindings.cpp"),
                str(HERE / "tangent_forward.cu"),
                str(HERE / "tiled_forward.cu"),
                str(HERE / "hermite_roots.cu"),
                str(HERE / "rgb_forward.cu"),
                str(HERE / "projection.cu"),
                str(HERE / "linear_events.cu"),
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
