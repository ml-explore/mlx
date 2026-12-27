# Copyright © 2023 Apple Inc.

import json
import os
import platform
import struct
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx_tests
import numpy as np


@unittest.skipIf(
    platform.system() == "Windows"
    and platform.machine() != "arm64"
    and "CI" in os.environ,
    "FIXME: Access error on Windows x86 CI",
)
class TestLoad(mlx_tests.MLXTestCase):
    dtypes = [
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
        "float32",
        "float16",
        "complex64",
    ]

    @classmethod
    def setUpClass(cls):
        cls.test_dir_fid = tempfile.TemporaryDirectory()
        cls.test_dir = cls.test_dir_fid.name
        if not os.path.isdir(cls.test_dir):
            os.mkdir(cls.test_dir)

    @classmethod
    def tearDownClass(cls):
        cls.test_dir_fid.cleanup()

    def test_save_and_load(self):
        for dt in self.dtypes:
            with self.subTest(dtype=dt):
                for i, shape in enumerate([(1,), (23,), (1024, 1024), (4, 6, 3, 1, 2)]):
                    with self.subTest(shape=shape):
                        save_file_mlx = os.path.join(self.test_dir, f"mlx_{dt}_{i}.npy")
                        save_file_npy = os.path.join(self.test_dir, f"npy_{dt}_{i}.npy")

                        save_arr = np.random.uniform(0.0, 32.0, size=shape)
                        save_arr_npy = save_arr.astype(getattr(np, dt))
                        save_arr_mlx = mx.array(save_arr_npy)

                        mx.save(save_file_mlx, save_arr_mlx)
                        np.save(save_file_npy, save_arr_npy)

                        # Load array saved by mlx as mlx array
                        load_arr_mlx_mlx = mx.load(save_file_mlx)
                        self.assertTrue(mx.array_equal(load_arr_mlx_mlx, save_arr_mlx))

                        # Load array saved by numpy as mlx array
                        load_arr_npy_mlx = mx.load(save_file_npy)
                        self.assertTrue(mx.array_equal(load_arr_npy_mlx, save_arr_mlx))

                        # Load array saved by mlx as numpy array
                        load_arr_mlx_npy = np.load(save_file_mlx)
                        self.assertTrue(np.array_equal(load_arr_mlx_npy, save_arr_npy))

        save_file = os.path.join(self.test_dir, "mlx_path.npy")
        save_arr = mx.ones((32,))
        mx.save(Path(save_file), save_arr)

        # Load array saved by mlx as mlx array
        load_arr = mx.load(Path(save_file))
        self.assertTrue(mx.array_equal(load_arr, save_arr))

    def test_load_npy_dtype(self):
        save_file = os.path.join(self.test_dir, "mlx_path.npy")
        a = np.random.randn(8).astype(np.float64)
        np.save(save_file, a)
        out = mx.load(save_file, stream=mx.cpu)
        self.assertEqual(out.dtype, mx.float64)
        self.assertTrue(np.array_equal(np.array(out), a))

        a = np.random.randn(8).astype(np.float64)
        b = np.random.randn(8).astype(np.float64)
        c = a + 0j * b
        np.save(save_file, c)
        with self.assertRaises(Exception):
            out = mx.load(save_file, stream=mx.cpu)

    def test_load_missing_file(self):
        for ext in ["npy", "safetensors"]:
            save_file = os.path.join(self.test_dir, f"missing.{ext}")
            with self.assertRaises(RuntimeError):
                mx.load(save_file)

    def test_load_npy_read_error(self):
        save_file = os.path.join(self.test_dir, "truncated.npy")
        expected = np.arange(16, dtype=np.float32)
        np.save(save_file, expected)
        with open(save_file, "r+b") as f:
            f.truncate(os.path.getsize(save_file) - expected.nbytes)

        out = mx.load(save_file, stream=mx.cpu)
        with self.assertRaises(RuntimeError):
            mx.eval(out)

    def test_load_npy_invalid_shape(self):
        def write_npy(path, shape):
            header = "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % shape
            header += " " * ((16 - (11 + len(header)) % 16) % 16) + "\n"
            with open(path, "wb") as f:
                f.write(b"\x93NUMPY\x01\x00")
                f.write(struct.pack("<H", len(header)))
                f.write(header.encode())
                f.write(b"\x00" * 64)

        for name, shape in [
            ("negative", "(-1,)"),
            ("negative_nd", "(4, -2)"),
        ]:
            with self.subTest(shape=shape):
                save_file = os.path.join(self.test_dir, f"invalid_{name}.npy")
                write_npy(save_file, shape)
                with self.assertRaises(RuntimeError):
                    mx.load(save_file, stream=mx.cpu)

    def test_async_load_npy_read_error_across_streams(self):
        save_file = os.path.join(self.test_dir, "truncated_async.npy")
        expected = np.arange(16, dtype=np.float32)
        np.save(save_file, expected)
        with open(save_file, "r+b") as f:
            f.truncate(os.path.getsize(save_file) - expected.nbytes)

        producer_stream = mx.new_stream(mx.cpu)
        consumer_stream = mx.new_stream(mx.cpu)
        out = mx.add(
            mx.load(save_file, stream=producer_stream),
            1.0,
            stream=consumer_stream,
        )
        with self.assertRaises(RuntimeError):
            mx.eval(out)
        # Depending on backend the error might be caught early before poisoning
        # the producer_stream, but still sync to clear the errors.
        try:
            mx.synchronize(producer_stream)
        except Exception:
            pass

    def test_save_over_lazily_loaded_safetensors(self):
        # The save must eval the lazy input before truncating the file it was
        # loaded from. Shift the data so stale content cannot pass.
        save_file = os.path.join(self.test_dir, "resave.safetensors")
        mx.save_safetensors(save_file, {"a": mx.ones((4, 4))})
        a = mx.load(save_file, stream=mx.cpu)["a"]
        mx.save_safetensors(save_file, {"a": a + 1})
        out = mx.load(save_file, stream=mx.cpu)["a"]
        self.assertTrue(np.array_equal(np.array(out), 2 * np.ones((4, 4))))

    def test_save_over_lazily_loaded_npy(self):
        save_file = os.path.join(self.test_dir, "resave.npy")
        mx.save(save_file, mx.ones((4, 4)))
        a = mx.load(save_file, stream=mx.cpu)
        mx.save(save_file, a + 2)
        out = mx.load(save_file, stream=mx.cpu)
        self.assertTrue(np.array_equal(np.array(out), 3 * np.ones((4, 4))))

    def test_save_over_unevaluated_load(self):
        # The unevaluated array keeps the old file open during the save.
        save_file = os.path.join(self.test_dir, "replace.safetensors")
        mx.save_safetensors(save_file, {"a": mx.ones((4,))})
        old = mx.load(save_file)["a"]
        mx.save_safetensors(save_file, {"a": mx.zeros((4,))})
        self.assertTrue(mx.array_equal(old, mx.ones((4,))))
        self.assertTrue(mx.array_equal(mx.load(save_file)["a"], mx.zeros((4,))))

    def test_failed_save_safetensors_keeps_the_existing_file(self):
        save_dir = os.path.join(self.test_dir, "failed_safetensors")
        os.mkdir(save_dir)
        save_file = os.path.join(save_dir, "a.safetensors")
        mx.save_safetensors(save_file, {"a": mx.ones((4,))})

        # Safetensors has no float64, so this fails after the file is opened.
        with mx.stream(mx.cpu):
            with self.assertRaises(Exception):
                mx.save_safetensors(save_file, {"a": mx.ones((4,), dtype=mx.float64)})
        out = mx.load(save_file)["a"]
        self.assertTrue(mx.array_equal(out, mx.ones((4,))))
        self.assertEqual(os.listdir(save_dir), ["a.safetensors"])

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_failed_save_gguf_keeps_the_existing_file(self):
        save_dir = os.path.join(self.test_dir, "failed_gguf")
        os.mkdir(save_dir)
        save_file = os.path.join(save_dir, "a.gguf")
        mx.save_gguf(save_file, {"a": mx.ones((4,))})

        # The metadata is rejected after the file is created.
        with self.assertRaises(Exception):
            mx.save_gguf(save_file, {"a": mx.ones((4,))}, {"m": mx.ones((2, 2))})
        out = mx.load(save_file)["a"]
        self.assertTrue(mx.array_equal(out, mx.ones((4,))))
        self.assertEqual(os.listdir(save_dir), ["a.gguf"])

    @unittest.skipIf(platform.system() == "Windows", "Needs symlinks and chmod")
    def test_save_through_symlink(self):
        save_dir = os.path.join(self.test_dir, "symlink_save")
        os.mkdir(save_dir)
        target = os.path.join(save_dir, "target.npy")
        link = os.path.join(save_dir, "link.npy")
        mx.save(target, mx.ones((4,)))
        os.chmod(target, 0o600)
        os.symlink(target, link)

        mx.save(link, mx.zeros((4,)))
        self.assertTrue(os.path.islink(link))
        self.assertTrue(mx.array_equal(mx.load(target), mx.zeros((4,))))
        self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)

    def test_save_and_load_safetensors(self):
        test_file = os.path.join(self.test_dir, "test.safetensors")
        with self.assertRaises(Exception):
            mx.save_safetensors(test_file, {"a": mx.ones((4, 4))}, {"testing": 0})

        for obj in [str, Path]:
            mx.save_safetensors(
                obj(test_file),
                {"test": mx.ones((2, 2))},
                {"testing": "test", "format": "mlx"},
            )
            res = mx.load(obj(test_file), return_metadata=True)
            self.assertEqual(len(res), 2)
            self.assertEqual(res[1], {"testing": "test", "format": "mlx"})

        for dt in self.dtypes + ["bfloat16"]:
            with self.subTest(dtype=dt):
                for i, shape in enumerate([(1,), (23,), (1024, 1024), (4, 6, 3, 1, 2)]):
                    with self.subTest(shape=shape):
                        save_file_mlx = os.path.join(
                            self.test_dir, f"mlx_{dt}_{i}_fs.safetensors"
                        )
                        save_dict = {
                            "test": (
                                mx.random.normal(shape=shape, dtype=getattr(mx, dt))
                                if dt in ["float32", "float16", "bfloat16"]
                                else mx.ones(shape, dtype=getattr(mx, dt))
                            )
                        }

                        with open(save_file_mlx, "wb") as f:
                            mx.save_safetensors(f, save_dict)
                        with open(save_file_mlx, "rb") as f:
                            load_dict = mx.load(f)

                        self.assertTrue("test" in load_dict)
                        self.assertTrue(
                            mx.array_equal(load_dict["test"], save_dict["test"])
                        )

    def test_save_safetensors_aligns_arrays(self):
        arrays = {
            "a": mx.ones((3,), dtype=mx.uint8),
            "b": mx.ones((3,), dtype=mx.bfloat16),
            "c": mx.ones((3,), dtype=mx.float32),
            "d": mx.ones((1,), dtype=mx.int64),
            "e": mx.ones((5,), dtype=mx.bool_),
            "f": mx.ones((0,), dtype=mx.float16),
            "g": mx.ones((5,), dtype=mx.int16),
        }
        save_file = os.path.join(self.test_dir, "aligned.safetensors")
        reordered_file = os.path.join(self.test_dir, "reordered.safetensors")

        # Headers of every length modulo 8, so none is aligned by chance.
        for length in range(8):
            metadata = {"note": "x" * length}
            mx.save_safetensors(save_file, arrays, metadata)
            with open(save_file, "rb") as f:
                contents = f.read()
            (header_len,) = struct.unpack("<Q", contents[:8])
            start = 8 + header_len
            self.assertEqual(start % 8, 0)

            # Packed without gaps, as the format requires, and each array
            # aligned to its element size in the file.
            header = json.loads(contents[8:start])
            del header["__metadata__"]
            end = 0
            spans = sorted(header.items(), key=lambda e: e[1]["data_offsets"])
            for key, entry in spans:
                begin, stop = entry["data_offsets"]
                self.assertEqual(begin, end)
                self.assertEqual((start + begin) % arrays[key].itemsize, 0, key)
                end = stop
            self.assertEqual(start + end, len(contents))

            # The same arrays give the same file, whatever their order.
            reordered = dict(reversed(arrays.items()))
            mx.save_safetensors(reordered_file, reordered, metadata)
            with open(reordered_file, "rb") as f:
                self.assertEqual(f.read(), contents)

            loaded, loaded_metadata = mx.load(save_file, return_metadata=True)
            self.assertEqual(loaded_metadata, metadata)
            for key, array in arrays.items():
                self.assertEqual(loaded[key].dtype, array.dtype)
                self.assertTrue(mx.array_equal(loaded[key], array), key)

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_save_and_load_gguf(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        # TODO: Add support for other dtypes (self.dtypes + ["bfloat16"])
        supported_dtypes = ["float16", "float32", "int8", "int16", "int32"]
        for dt in supported_dtypes:
            with self.subTest(dtype=dt):
                for i, shape in enumerate([(1,), (23,), (1024, 1024), (4, 6, 3, 1, 2)]):
                    with self.subTest(shape=shape):
                        save_file_mlx = os.path.join(
                            self.test_dir, f"mlx_{dt}_{i}_fs.gguf"
                        )
                        save_dict = {
                            "test": (
                                mx.random.normal(shape=shape, dtype=getattr(mx, dt))
                                if dt in ["float32", "float16", "bfloat16"]
                                else mx.ones(shape, dtype=getattr(mx, dt))
                            )
                        }

                        mx.save_gguf(save_file_mlx, save_dict)
                        load_dict = mx.load(save_file_mlx)

                        self.assertTrue("test" in load_dict)
                        self.assertTrue(
                            mx.array_equal(load_dict["test"], save_dict["test"])
                        )

        save_file_mlx = os.path.join(self.test_dir, "mlx_path_test_fs.gguf")
        save_dict = {"test": mx.ones(shape)}
        mx.save_gguf(Path(save_file_mlx), save_dict)
        load_dict = mx.load(Path(save_file_mlx))
        self.assertTrue("test" in load_dict)
        self.assertTrue(mx.array_equal(load_dict["test"], save_dict["test"]))

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_load_gguf_quantized(self):
        # Write a minimal GGUF v3 file with one quantized tensor and check
        # that the loaded (weight, scales, biases) triplet dequantizes to the
        # values prescribed by the GGML block formats.
        rows, cols = 2, 64
        n_blocks = rows * cols // 32
        np.random.seed(7)

        def write_gguf(path, ggml_type_id, blocks):
            with open(path, "wb") as f:
                f.write(b"GGUF")
                # version, tensor count, metadata kv count
                f.write(struct.pack("<IQQ", 3, 1, 0))
                name = b"tensor.weight"
                f.write(struct.pack("<Q", len(name)) + name)
                # dims are stored in GGML order: ne[0] = cols, ne[1] = rows
                f.write(struct.pack("<IQQIQ", 2, cols, rows, ggml_type_id, 0))
                f.write(b"\x00" * (-f.tell() % 32))  # default alignment
                f.write(blocks.tobytes())

        def packed_nibbles(q):
            # GGML nibble order: byte j = element j | element j + 16 << 4
            return (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)

        d = np.full((n_blocks, 1), 0.5, dtype=np.float16)
        m = np.full((n_blocks, 1), -1.25, dtype=np.float16)
        q4 = np.random.randint(0, 16, size=(n_blocks, 32)).astype(np.uint8)
        q8 = np.random.randint(-128, 128, size=(n_blocks, 32)).astype(np.int8)
        d32 = d.astype(np.float32)
        m32 = m.astype(np.float32)

        # (name, ggml type id, bits, block bytes, expected dequantized values)
        cases = [
            (
                "Q4_0",
                2,
                4,
                np.concatenate([d.view(np.uint8), packed_nibbles(q4)], axis=1),
                d32 * (q4.astype(np.float32) - 8),
            ),
            (
                "Q4_1",
                3,
                4,
                np.concatenate(
                    [d.view(np.uint8), m.view(np.uint8), packed_nibbles(q4)],
                    axis=1,
                ),
                d32 * q4.astype(np.float32) + m32,
            ),
            (
                "Q8_0",
                8,
                8,
                np.concatenate([d.view(np.uint8), q8.view(np.uint8)], axis=1),
                d32 * q8.astype(np.float32),
            ),
        ]
        for name, type_id, bits, blocks, expected in cases:
            with self.subTest(qtype=name):
                save_file = os.path.join(self.test_dir, f"quant_{name}.gguf")
                write_gguf(save_file, type_id, blocks)
                load_dict = mx.load(save_file)
                self.assertEqual(load_dict["tensor.weight"].dtype, mx.uint32)
                self.assertEqual(load_dict["tensor.scales"].shape, (rows, cols // 32))
                self.assertEqual(load_dict["tensor.biases"].shape, (rows, cols // 32))
                dequantized = mx.dequantize(
                    load_dict["tensor.weight"],
                    load_dict["tensor.scales"],
                    load_dict["tensor.biases"],
                    group_size=32,
                    bits=bits,
                )
                self.assertTrue(
                    np.array_equal(
                        np.array(dequantized, copy=False).astype(np.float32),
                        expected.reshape(rows, cols),
                    )
                )

    def test_load_f8_e4m3(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        expected = [
            0,
            448,
            -448,
            -0.875,
            0.4375,
            -0.005859,
            -1.25,
            -1.25,
            -1.5,
            -0.0039,
        ]
        expected = mx.array(expected, dtype=mx.bfloat16)
        contents = (
            b"H\x00\x00\x00\x00\x00\x00\x00"
            b'{"tensor":{"dtype":"F8_E4M3","shape":[10],"data_offsets":[0,10]}}  '
            b"     \x00~\xfe\xb6.\x83\xba\xba\xbc\x82"
        )
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            f.write(contents)
            f.seek(0)
            out = mx.load(f)["tensor"]
        self.assertTrue(mx.allclose(mx.from_fp8(out), expected))

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_save_and_load_gguf_metadata_basic(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        save_file_mlx = os.path.join(self.test_dir, "mlx_gguf_with_metadata.gguf")
        save_dict = {"test": mx.ones((4, 4), dtype=mx.int32)}
        metadata = {}

        # Empty works
        mx.save_gguf(save_file_mlx, save_dict, metadata)

        # Loads without the metadata
        load_dict = mx.load(save_file_mlx)
        self.assertTrue("test" in load_dict)
        self.assertTrue(mx.array_equal(load_dict["test"], save_dict["test"]))

        # Loads empty metadata
        load_dict, meta_load_dict = mx.load(save_file_mlx, return_metadata=True)
        self.assertTrue("test" in load_dict)
        self.assertTrue(mx.array_equal(load_dict["test"], save_dict["test"]))
        self.assertEqual(len(meta_load_dict), 0)

        # Loads string metadata
        metadata = {"meta": "data"}
        mx.save_gguf(save_file_mlx, save_dict, metadata)
        load_dict, meta_load_dict = mx.load(save_file_mlx, return_metadata=True)
        self.assertTrue("test" in load_dict)
        self.assertTrue(mx.array_equal(load_dict["test"], save_dict["test"]))
        self.assertEqual(len(meta_load_dict), 1)
        self.assertTrue("meta" in meta_load_dict)
        self.assertEqual(meta_load_dict["meta"], "data")

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_save_and_load_gguf_metadata_arrays(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        save_file_mlx = os.path.join(self.test_dir, "mlx_gguf_with_metadata.gguf")
        save_dict = {"test": mx.ones((4, 4), dtype=mx.int32)}

        # Test scalars and one dimensional arrays
        for t in [
            mx.uint8,
            mx.int8,
            mx.uint16,
            mx.int16,
            mx.uint32,
            mx.int32,
            mx.uint64,
            mx.int64,
            mx.float32,
        ]:
            for shape in [(), (2,)]:
                arr = mx.random.uniform(shape=shape).astype(t)
                metadata = {"meta": arr}
                mx.save_gguf(save_file_mlx, save_dict, metadata)
                _, meta_load_dict = mx.load(save_file_mlx, return_metadata=True)
                self.assertEqual(len(meta_load_dict), 1)
                self.assertTrue("meta" in meta_load_dict)
                self.assertTrue(mx.array_equal(meta_load_dict["meta"], arr))
                self.assertEqual(meta_load_dict["meta"].dtype, arr.dtype)

        for t in [mx.float16, mx.bfloat16, mx.complex64]:
            with self.assertRaises(ValueError):
                arr = mx.array(1, t)
                metadata = {"meta": arr}
                mx.save_gguf(save_file_mlx, save_dict, metadata)

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_save_and_load_gguf_metadata_mixed(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        save_file_mlx = os.path.join(self.test_dir, "mlx_gguf_with_metadata.gguf")
        save_dict = {"test": mx.ones((4, 4), dtype=mx.int32)}

        # Test string and array
        arr = mx.array(1.5)
        metadata = {"meta1": arr, "meta2": "data"}
        mx.save_gguf(save_file_mlx, save_dict, metadata)
        _, meta_load_dict = mx.load(save_file_mlx, return_metadata=True)
        self.assertEqual(len(meta_load_dict), 2)
        self.assertTrue("meta1" in meta_load_dict)
        self.assertTrue(mx.array_equal(meta_load_dict["meta1"], arr))
        self.assertEqual(meta_load_dict["meta1"].dtype, arr.dtype)
        self.assertTrue("meta2" in meta_load_dict)
        self.assertEqual(meta_load_dict["meta2"], "data")

        # Test list of strings
        metadata = {"meta": ["data1", "data2", "data345"]}
        mx.save_gguf(save_file_mlx, save_dict, metadata)
        _, meta_load_dict = mx.load(save_file_mlx, return_metadata=True)
        self.assertEqual(len(meta_load_dict), 1)
        self.assertEqual(meta_load_dict["meta"], metadata["meta"])

        # Test a combination of stuff
        metadata = {
            "meta1": ["data1", "data2", "data345"],
            "meta2": mx.array([1, 2, 3, 4]),
            "meta3": "data",
            "meta4": mx.array(1.5),
        }
        mx.save_gguf(save_file_mlx, save_dict, metadata)
        _, meta_load_dict = mx.load(save_file_mlx, return_metadata=True)
        self.assertEqual(len(meta_load_dict), 4)
        for k, v in metadata.items():
            if isinstance(v, mx.array):
                self.assertTrue(mx.array_equal(meta_load_dict[k], v))
            else:
                self.assertEqual(meta_load_dict[k], v)

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_load_gguf_metadata_float64(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        U32, F64, ARRAY = 4, 12, 9

        def string(b):
            return struct.pack("<Q", len(b)) + b

        def kv(name, type_id, payload):
            return string(name) + struct.pack("<I", type_id) + payload

        f64_array = struct.pack("<IQ3d", F64, 3, 1.5, -2.5, 3.5)
        cases = {
            "scalar": kv(b"a", F64, struct.pack("<d", 1.5)),
            "array": kv(b"a", ARRAY, f64_array),
        }
        expected = {"scalar": mx.array(1.5), "array": mx.array([1.5, -2.5, 3.5])}

        for name, first in cases.items():
            with self.subTest(case=name):
                path = os.path.join(self.test_dir, f"f64_meta_{name}.gguf")
                with open(path, "wb") as f:
                    f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2))
                    f.write(first)
                    f.write(kv(b"b", U32, struct.pack("<I", 7)))
                _, meta = mx.load(path, return_metadata=True)
                self.assertEqual(set(meta.keys()), {"a", "b"})
                self.assertTrue(mx.array_equal(meta["a"], expected[name]))
                self.assertEqual(meta["b"].dtype, mx.uint32)
                self.assertEqual(meta["b"].item(), 7)

    @unittest.skipIf(platform.system() == "Windows", "GGUF is disabled on Windows")
    def test_load_gguf_metadata_array_too_large(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        U8, ARRAY = 0, 9
        n = 2**31
        path = os.path.join(self.test_dir, "large_meta_array.gguf")
        with open(path, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            f.write(struct.pack("<Q", 1) + b"a" + struct.pack("<I", ARRAY))
            f.write(struct.pack("<IQ", U8, n))
            # Sparse, so the declared elements fit in the file
            f.truncate(f.tell() + n)
        try:
            with self.assertRaisesRegex(RuntimeError, "too large"):
                mx.load(path, return_metadata=True)
        finally:
            os.remove(path)

    def test_save_and_load_fs(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        for dt in self.dtypes:
            with self.subTest(dtype=dt):
                for i, shape in enumerate([(1,), (23,), (1024, 1024), (4, 6, 3, 1, 2)]):
                    with self.subTest(shape=shape):
                        save_file_mlx = os.path.join(
                            self.test_dir, f"mlx_{dt}_{i}_fs.npy"
                        )
                        save_file_npy = os.path.join(
                            self.test_dir, f"npy_{dt}_{i}_fs.npy"
                        )

                        save_arr = np.random.uniform(0.0, 32.0, size=shape)
                        save_arr_npy = save_arr.astype(getattr(np, dt))
                        save_arr_mlx = mx.array(save_arr_npy)

                        with open(save_file_mlx, "wb") as f:
                            mx.save(f, save_arr_mlx)

                        np.save(save_file_npy, save_arr_npy)

                        # Load array saved by mlx as mlx array
                        with open(save_file_mlx, "rb") as f:
                            load_arr_mlx_mlx = mx.load(f)
                        self.assertTrue(mx.array_equal(load_arr_mlx_mlx, save_arr_mlx))

                        # Load array saved by numpy as mlx array
                        with open(save_file_npy, "rb") as f:
                            load_arr_npy_mlx = mx.load(f)
                        self.assertTrue(mx.array_equal(load_arr_npy_mlx, save_arr_mlx))

                        # Load array saved by mlx as numpy array
                        load_arr_mlx_npy = np.load(save_file_mlx)
                        self.assertTrue(np.array_equal(load_arr_mlx_npy, save_arr_npy))

    def test_savez_and_loadz(self):
        if not os.path.isdir(self.test_dir):
            os.mkdir(self.test_dir)

        for dt in self.dtypes:
            with self.subTest(dtype=dt):
                shapes = [(6,), (6, 6), (4, 1, 3, 1, 2)]
                save_file_mlx_uncomp = os.path.join(
                    self.test_dir, f"mlx_{dt}_uncomp.npz"
                )
                save_file_npy_uncomp = os.path.join(
                    self.test_dir, f"npy_{dt}_uncomp.npz"
                )
                save_file_mlx_comp = os.path.join(self.test_dir, f"mlx_{dt}_comp.npz")
                save_file_npy_comp = os.path.join(self.test_dir, f"npy_{dt}_comp.npz")

                # Make dictionary of multiple
                save_arrs_npy = {
                    f"save_arr_{i}": np.random.uniform(
                        0.0, 32.0, size=shapes[i]
                    ).astype(getattr(np, dt))
                    for i in range(len(shapes))
                }
                save_arrs_mlx = {k: mx.array(v) for k, v in save_arrs_npy.items()}

                # Save as npz files
                np.savez(save_file_npy_uncomp, **save_arrs_npy)
                mx.savez(save_file_mlx_uncomp, **save_arrs_mlx)
                np.savez_compressed(save_file_npy_comp, **save_arrs_npy)
                mx.savez_compressed(save_file_mlx_comp, **save_arrs_mlx)

                for save_file_npy, save_file_mlx in (
                    (save_file_npy_uncomp, save_file_mlx_uncomp),
                    (save_file_npy_comp, save_file_mlx_comp),
                ):
                    # Load array saved by mlx as mlx array
                    load_arr_mlx_mlx = mx.load(save_file_mlx)
                    for k, v in load_arr_mlx_mlx.items():
                        self.assertTrue(mx.array_equal(save_arrs_mlx[k], v))

                    # Load arrays saved by numpy as mlx arrays
                    load_arr_npy_mlx = mx.load(save_file_npy)
                    for k, v in load_arr_npy_mlx.items():
                        self.assertTrue(mx.array_equal(save_arrs_mlx[k], v))

                    # Load array saved by mlx as numpy array
                    load_arr_mlx_npy = np.load(save_file_mlx)
                    for k, v in load_arr_mlx_npy.items():
                        self.assertTrue(np.array_equal(save_arrs_npy[k], v))

    def test_non_contiguous(self):
        a = mx.broadcast_to(mx.array([1, 2]), [4, 2])

        save_file = os.path.join(self.test_dir, "a.npy")
        mx.save(save_file, a)
        aload = mx.load(save_file)
        self.assertTrue(mx.array_equal(a, aload))

        save_file = os.path.join(self.test_dir, "a.safetensors")
        mx.save_safetensors(save_file, {"a": a})
        aload = mx.load(save_file)["a"]
        self.assertTrue(mx.array_equal(a, aload))

        if platform.system() == "Windows":
            return

        save_file = os.path.join(self.test_dir, "a.gguf")
        mx.save_gguf(save_file, {"a": a})
        aload = mx.load(save_file)["a"]
        self.assertTrue(mx.array_equal(a, aload))

        # safetensors and gguf only work with row contiguous
        # make sure col contiguous is handled properly
        save_file = os.path.join(self.test_dir, "a.safetensors")
        a = mx.arange(4).reshape(2, 2).T
        mx.save_safetensors(save_file, {"a": a})
        aload = mx.load(save_file)["a"]
        self.assertTrue(mx.array_equal(a, aload))

        save_file = os.path.join(self.test_dir, "a.gguf")
        mx.save_gguf(save_file, {"a": a})
        aload = mx.load(save_file)["a"]
        self.assertTrue(mx.array_equal(a, aload))

    def test_load_donation(self):
        x = mx.random.normal((1024,))
        mx.eval(x)
        save_file = os.path.join(self.test_dir, "donation.npy")
        mx.save(save_file, x)
        mx.synchronize()

        mx.reset_peak_memory()
        scale = mx.array(2.0)
        y = mx.load(save_file)
        mx.eval(y)
        mx.synchronize()
        load_only = mx.get_peak_memory()
        y = mx.load(save_file) * scale
        mx.eval(y)
        mx.synchronize()
        load_with_binary = mx.get_peak_memory()

        self.assertEqual(load_only, load_with_binary)

    def test_save_and_load_empty(self):
        for i, shape in enumerate([(0,), (0, 3), (3, 0), (2, 0, 4)]):
            with self.subTest(shape=shape):
                save_arr = mx.zeros(shape)

                npy_file = os.path.join(self.test_dir, f"empty_{i}.npy")
                mx.save(npy_file, save_arr)
                self.assertEqual(mx.load(npy_file).shape, shape)
                # numpy can read what we wrote
                self.assertEqual(np.load(npy_file).shape, shape)

                st_file = os.path.join(self.test_dir, f"empty_{i}.safetensors")
                mx.save_safetensors(st_file, {"x": save_arr})
                self.assertEqual(mx.load(st_file)["x"].shape, shape)

        # An empty array alongside a normal one round trips both
        npz_file = os.path.join(self.test_dir, "empty.npz")
        mx.savez(npz_file, x=mx.zeros((0, 3)), y=mx.ones((2, 2)))
        loaded = mx.load(npz_file)
        self.assertEqual(loaded["x"].shape, (0, 3))
        self.assertTrue(mx.array_equal(loaded["y"], mx.ones((2, 2))))

        st_file = os.path.join(self.test_dir, "empty_mixed.safetensors")
        mx.save_safetensors(st_file, {"x": mx.zeros((0, 3)), "y": mx.ones((2, 2))})
        loaded = mx.load(st_file)
        self.assertEqual(loaded["x"].shape, (0, 3))
        self.assertTrue(mx.array_equal(loaded["y"], mx.ones((2, 2))))

    def test_load_safetensors_trailing_bytes(self):
        # Trailing bytes after the last tensor must be rejected
        st_file = os.path.join(self.test_dir, "trailing.safetensors")
        mx.save_safetensors(st_file, {"a": mx.ones((4,), dtype=mx.float32)})
        with open(st_file, "ab") as f:
            f.write(b"\x00" * 16)
        with self.assertRaises(RuntimeError):
            mx.load(st_file)

        # Trailing bytes on an empty safetensors file must also be rejected
        empty_file = os.path.join(self.test_dir, "empty_trailing.safetensors")
        mx.save_safetensors(empty_file, {})
        self.assertEqual(mx.load(empty_file), {})
        with open(empty_file, "ab") as f:
            f.write(b"\x00")
        with self.assertRaises(RuntimeError):
            mx.load(empty_file)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
