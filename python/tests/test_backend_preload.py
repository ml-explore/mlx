# Copyright © 2026 Apple Inc.

import ctypes
import importlib.metadata as metadata
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import mlx


class TestBackendPreload(unittest.TestCase):
    def test_colocated_install_skips_metadata_and_cdll(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib_dir = Path(tmp) / "lib"
            lib_dir.mkdir()
            (lib_dir / "libmlx.dylib").write_bytes(b"")

            with (
                patch.object(mlx, "__file__", str(Path(tmp) / "__init__.py")),
                patch.object(sys, "platform", "darwin"),
                patch("importlib.metadata.version") as mock_version,
                patch("ctypes.CDLL") as mock_cdll,
            ):
                mlx._preload_backend()

            mock_version.assert_not_called()
            mock_cdll.assert_not_called()

    def test_split_wheel_preloads_companions_before_libmlx(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend_dir = Path(tmp) / "frontend" / "mlx"
            backend_mlx = Path(tmp) / "backend" / "mlx"
            backend_lib = backend_mlx / "lib"
            frontend_dir.mkdir(parents=True)
            backend_lib.mkdir(parents=True)
            (backend_lib / "libmlx.dylib").write_bytes(b"")
            (backend_lib / "libjaccl.dylib").write_bytes(b"")
            (backend_lib / "mlx.metallib").write_bytes(b"")

            fake_dist = Mock(version="0.32.5")
            fake_dist.locate_file.return_value = backend_mlx

            with (
                patch.object(mlx, "__file__", str(frontend_dir / "__init__.py")),
                patch.object(sys, "platform", "darwin"),
                patch("importlib.metadata.version", return_value="0.32.5"),
                patch("importlib.metadata.distribution", return_value=fake_dist),
                patch("ctypes.CDLL") as mock_cdll,
            ):
                mlx._preload_backend()

            self.assertEqual(
                [call.args for call in mock_cdll.call_args_list],
                [
                    (str(backend_lib / "libjaccl.dylib"), ctypes.RTLD_GLOBAL),
                    (str(backend_lib / "libmlx.dylib"), ctypes.RTLD_GLOBAL),
                ],
            )

    def test_version_mismatch_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend_dir = Path(tmp) / "frontend" / "mlx"
            backend_mlx = Path(tmp) / "backend" / "mlx"
            backend_lib = backend_mlx / "lib"
            frontend_dir.mkdir(parents=True)
            backend_lib.mkdir(parents=True)
            (backend_lib / "libmlx.dylib").write_bytes(b"")

            fake_dist = Mock(version="0.31.0")
            fake_dist.locate_file.return_value = backend_mlx

            with (
                patch.object(mlx, "__file__", str(frontend_dir / "__init__.py")),
                patch.object(sys, "platform", "darwin"),
                patch("importlib.metadata.version", return_value="0.32.5"),
                patch("importlib.metadata.distribution", return_value=fake_dist),
                patch("ctypes.CDLL") as mock_cdll,
            ):
                mlx._preload_backend()

            mock_cdll.assert_not_called()

    def test_linux_falls_through_to_installed_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend_dir = Path(tmp) / "frontend" / "mlx"
            backend_mlx = Path(tmp) / "backend" / "mlx"
            backend_lib = backend_mlx / "lib"
            frontend_dir.mkdir(parents=True)
            backend_lib.mkdir(parents=True)
            (backend_lib / "libmlx.so").write_bytes(b"")

            fake_dist = Mock(version="0.32.5")
            fake_dist.locate_file.return_value = backend_mlx

            def fake_distribution(name):
                if name == "mlx-cpu":
                    return fake_dist
                raise metadata.PackageNotFoundError(name)

            with (
                patch.object(mlx, "__file__", str(frontend_dir / "__init__.py")),
                patch.object(sys, "platform", "linux"),
                patch("importlib.metadata.version", return_value="0.32.5"),
                patch("importlib.metadata.distribution", side_effect=fake_distribution),
                patch("ctypes.CDLL") as mock_cdll,
            ):
                mlx._preload_backend()

            mock_cdll.assert_called_once_with(
                str(backend_lib / "libmlx.so"), ctypes.RTLD_GLOBAL
            )

    def test_windows_adds_dll_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend_dir = Path(tmp) / "frontend" / "mlx"
            backend_mlx = Path(tmp) / "backend" / "mlx"
            frontend_dir.mkdir(parents=True)
            backend_mlx.mkdir(parents=True)
            (backend_mlx / "mlx.dll").write_bytes(b"")

            fake_dist = Mock(version="0.32.5")
            fake_dist.locate_file.return_value = backend_mlx

            def fake_distribution(name):
                if name == "mlx-cpu":
                    return fake_dist
                raise metadata.PackageNotFoundError(name)

            with (
                patch.object(mlx, "__file__", str(frontend_dir / "__init__.py")),
                patch.object(sys, "platform", "win32"),
                patch("importlib.metadata.version", return_value="0.32.5"),
                patch("importlib.metadata.distribution", side_effect=fake_distribution),
                patch.object(os, "add_dll_directory", create=True) as mock_add_dll,
            ):
                mlx._preload_backend()

            mock_add_dll.assert_called_once_with(str(backend_mlx))


if __name__ == "__main__":
    unittest.main()
