# Copyright © 2026 Apple Inc.

import os
import sys
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)


def _preload_backend() -> None:
    here = os.path.dirname(__file__)
    if sys.platform == "darwin":
        local, suffix = os.path.join(here, "lib", "libmlx.dylib"), ".dylib"
        dists = ("mlx-metal",)
    elif sys.platform.startswith("linux"):
        local, suffix = os.path.join(here, "lib", "libmlx.so"), ".so"
        dists = ("mlx-cuda-13", "mlx-cuda-12", "mlx-cpu")
    elif sys.platform == "win32":
        local, suffix = os.path.join(here, "mlx.dll"), ".dll"
        dists = ("mlx-cuda-13", "mlx-cuda-12", "mlx-cpu")
    else:
        return

    if os.path.exists(local):
        return

    import ctypes
    from importlib import metadata

    try:
        mlx_version = metadata.version("mlx")
    except metadata.PackageNotFoundError:
        return

    for name in dists:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        if dist.version != mlx_version:
            continue
        backend_mlx = os.fspath(dist.locate_file("mlx"))
        if sys.platform == "win32":
            if os.path.exists(os.path.join(backend_mlx, "mlx.dll")):
                os.add_dll_directory(backend_mlx)
                return
            continue
        lib_dir = os.path.join(backend_mlx, "lib")
        if not os.path.isdir(lib_dir):
            continue
        libs = sorted(f for f in os.listdir(lib_dir) if f.endswith(suffix))
        if not libs:
            continue
        # Companion libs (e.g. libjaccl.dylib) before libmlx, which links @rpath.
        libs.sort(key=lambda f: f.startswith("libmlx."))
        for lib in libs:
            ctypes.CDLL(os.path.join(lib_dir, lib), ctypes.RTLD_GLOBAL)
        return


_preload_backend()
