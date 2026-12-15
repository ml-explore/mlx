# Copyright © 2026 Apple Inc.

import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


class TestPackageInit(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.frontend = self.root / "frontend"
        (self.frontend / "mlx").mkdir(parents=True)
        shutil.copyfile(find_spec("mlx").origin, self.frontend / "mlx" / "__init__.py")

        self.make_metadata(self.frontend, "mlx", "1.2.3")
        self.backend = self.root / "backend"
        self.backend_name = "mlx-metal" if sys.platform == "darwin" else "mlx-cpu"
        self.make_metadata(self.backend, self.backend_name, "1.2.3")
        self.split_library = self.make_library(self.backend)
        self.sibling = self.root / "sibling"
        subpackage = self.sibling / "mlx" / "fake_subpkg"
        subpackage.mkdir(parents=True)
        (subpackage / "__init__.py").write_text("value = 42\n", encoding="utf-8")

    def make_metadata(self, root, name, version):
        metadata = root / f"{name.replace('-', '_')}-{version}.dist-info" / "METADATA"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")

    def make_library(self, root):
        if sys.platform == "win32":
            library = root / "mlx" / "mlx.dll"
        elif sys.platform == "darwin":
            library = root / "mlx" / "lib" / "libmlx.dylib"
        else:
            library = root / "mlx" / "lib" / "libmlx.so"
        library.parent.mkdir(parents=True, exist_ok=True)
        library.touch()
        return library

    def check_import(self, paths, expected_library=None):
        script = """
import sys
from unittest.mock import patch

with patch("ctypes.CDLL") as load:
    import mlx
    import mlx.fake_subpkg
    assert mlx.fake_subpkg.value == 42
    expected_library = sys.argv[1]
    if not expected_library:
        load.assert_not_called()
    elif sys.platform == "darwin":
        from ctypes import RTLD_GLOBAL
        load.assert_called_once_with(expected_library, mode=RTLD_GLOBAL)
    else:
        load.assert_called_once_with(expected_library)
    leaked = {"_initialize", "ctypes", "os", "sys", "pkgutil", "extend_path"}
    assert leaked.isdisjoint(vars(mlx))
"""
        result = subprocess.run(
            [sys.executable, "-S", "-c", script, str(expected_library or "")],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_colocated_library_is_not_preloaded(self):
        self.make_library(self.frontend)
        self.check_import((self.backend, self.sibling, self.frontend))

    def test_split_library_and_namespace_package(self):
        for paths in itertools.permutations(
            (self.frontend, self.backend, self.sibling)
        ):
            with self.subTest(paths=paths):
                self.check_import(paths, self.split_library)

    def test_wrong_backend_version_is_not_preloaded(self):
        older = self.root / "older"
        self.make_metadata(older, self.backend_name, "1.2.2")
        self.make_library(older)
        self.check_import((older, self.frontend, self.sibling))
        self.check_import(
            (older, self.frontend, self.backend, self.sibling), self.split_library
        )

    def test_non_backend_package_is_not_preloaded(self):
        other = self.root / "other"
        self.make_metadata(other, "mlx-data", "1.2.3")
        self.make_library(other)
        self.check_import((other, self.frontend, self.sibling))
        self.check_import(
            (other, self.frontend, self.backend, self.sibling), self.split_library
        )


if __name__ == "__main__":
    unittest.main()
