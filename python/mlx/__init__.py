# Copyright © 2026 Apple Inc.


def _initialize():
    import os
    import sys
    from pkgutil import extend_path

    global __path__
    __path__ = extend_path(__path__, __name__)

    if sys.platform == "win32":
        library = ("mlx.dll",)
    elif sys.platform == "darwin":
        library = ("lib", "libmlx.dylib")
    else:
        library = ("lib", "libmlx.so")

    package_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(package_dir, *library)):
        return

    import ctypes
    from importlib.metadata import distributions

    frontend = next(
        distributions(name="mlx", path=[os.path.dirname(package_dir)]), None
    )
    if frontend is None:
        return

    backend_names = (
        {"mlx-metal"}
        if sys.platform == "darwin"
        else {"mlx-cpu", "mlx-cuda-12", "mlx-cuda-13"}
    )
    # Namespace extensions are not necessarily native-wheel locations.
    package_dirs = {
        os.path.join(os.path.abspath(entry), __name__)
        for entry in sys.path
        if isinstance(entry, str)
    }
    for directory in __path__:
        directory = os.path.abspath(directory)
        path = os.path.join(directory, *library)
        if directory not in package_dirs or not os.path.isfile(path):
            continue
        for backend in distributions(path=[os.path.dirname(directory)]):
            name = (backend.metadata.get("Name") or "").lower().replace("_", "-")
            if name not in backend_names or backend.version != frontend.version:
                continue
            if sys.platform == "darwin":
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            else:
                ctypes.CDLL(path)
            return


_initialize()
del _initialize
