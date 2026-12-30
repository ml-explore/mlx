#!/usr/bin/env python3
"""Classify changed Python tests by the backend(s) on which they can run.

Usage:
    check_tested_backends.py BASE_SHA HEAD_SHA
    check_tested_backends.py --self-test

Prints ``cuda-only`` and ``metal-only`` output lines for GitHub Actions.
"""

import ast
import re
import subprocess
import sys


def _call_path(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _backend_value(node, backend):
    """Evaluate backend availability expressions, returning None if unknown."""
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and len(node.comparators) == 1
    ):
        if (
            isinstance(node.left, ast.Constant)
            and node.left.value == "CI"
            and _call_path(node.comparators[0]) == "os.environ"
        ):
            if isinstance(node.ops[0], ast.In):
                return True
            if isinstance(node.ops[0], ast.NotIn):
                return False
    if isinstance(node, ast.Call):
        path = _call_path(node.func)
        if path.endswith(".cuda.is_available") and not node.args:
            return backend == "cuda"
        if path.endswith(".metal.is_available") and not node.args:
            return backend == "metal"
        if path.endswith(".is_available") and len(node.args) == 1:
            if _call_path(node.args[0]).endswith(".gpu"):
                return backend in {"cuda", "metal"}
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _backend_value(node.operand, backend)
        return None if value is None else not value
    if isinstance(node, ast.BoolOp):
        values = [_backend_value(value, backend) for value in node.values]
        if isinstance(node.op, ast.And):
            if False in values:
                return False
            return True if all(value is True for value in values) else None
        if isinstance(node.op, ast.Or):
            if True in values:
                return True
            return False if all(value is False for value in values) else None
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _skip_decorators(node):
    decorators = []
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        function = call.func if call else decorator
        path = _call_path(function)
        name = path.rsplit(".", 1)[-1]
        if call and name in {"skipIf", "skipUnless", "skipif"} and call.args:
            decorators.append((name, call.args[0]))
    return decorators


def _test_decorators(test):
    _, _, classes, function = test
    decorators = [decorator for cls in classes for decorator in _skip_decorators(cls)]
    return decorators + _skip_decorators(function)


def _ignored_in_ci(test):
    for name, condition in _test_decorators(test):
        has_ci_check = any(
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and len(node.comparators) == 1
            and isinstance(node.left, ast.Constant)
            and node.left.value == "CI"
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and _call_path(node.comparators[0]) == "os.environ"
            for node in ast.walk(condition)
        )
        if not has_ci_check:
            continue
        for backend in ("cuda", "metal"):
            value = _backend_value(condition, backend)
            if (name in {"skipIf", "skipif"} and value is True) or (
                name == "skipUnless" and value is False
            ):
                return True
    return False


def _skipped_by_backend(decorators, backend):
    """Return whether a backend-specific decorator definitely skips a test."""
    for name, condition in decorators:
        if not any(
            isinstance(child, ast.Call)
            and (
                _call_path(child.func).endswith(".cuda.is_available")
                or _call_path(child.func).endswith(".metal.is_available")
                or (
                    _call_path(child.func).endswith(".is_available")
                    and len(child.args) == 1
                    and _call_path(child.args[0]).endswith(".gpu")
                )
            )
            for child in ast.walk(condition)
        ):
            continue
        value = _backend_value(condition, backend)
        if value is None:
            continue
        if (name == "skipUnless" and not value) or (
            name in {"skipIf", "skipif"} and value
        ):
            return True
    return False


def _test_nodes(tree):
    tests = []

    def visit(node, class_decorators=()):
        if isinstance(node, ast.ClassDef):
            decorators = class_decorators + (node,)
            for child in node.body:
                visit(child, decorators)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                start = min(
                    [node.lineno]
                    + [decorator.lineno for decorator in node.decorator_list]
                )
                tests.append((start, node.end_lineno, class_decorators, node))
            else:
                for child in node.body:
                    visit(child, class_decorators)

    for child in tree.body:
        visit(child)
    return tests


def _changed_ranges(patch):
    old_ranges = []
    new_ranges = []
    for match in re.finditer(
        r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", patch, re.MULTILINE
    ):
        old_start, old_count, new_start, new_count = match.groups()
        for ranges, start, count in (
            (old_ranges, int(old_start), old_count),
            (new_ranges, int(new_start), new_count),
        ):
            count = int(count) if count is not None else 1
            if count:
                ranges.append((start, start + count - 1))
    return old_ranges, new_ranges


def _affected_tests(source, ranges):
    try:
        tests = _test_nodes(ast.parse(source))
    except (SyntaxError, ValueError):
        return None
    source_lines = source.splitlines()
    affected = []
    if not ranges:
        return affected
    for start, end in ranges:
        for line in range(start, end + 1):
            matching = [test for test in tests if test[0] <= line <= test[1]]
            if matching:
                affected.extend(matching)
            elif line <= len(source_lines) and (
                not source_lines[line - 1].strip()
                or source_lines[line - 1].lstrip().startswith("#")
            ):
                continue
            else:
                return None
    affected = list(dict.fromkeys(affected))
    return affected


def _classifies(tests, target):
    tests = [test for test in tests if not _ignored_in_ci(test)]
    if not tests:
        return False
    other = "metal" if target == "cuda" else "cuda"
    for test in tests:
        decorators = _test_decorators(test)
        if not _skipped_by_backend(decorators, other) or _skipped_by_backend(
            decorators, target
        ):
            return False
    return True


def _test_identity(test):
    _, _, classes, function = test
    return tuple(cls.name for cls in classes), function.name


def _git(*args):
    return subprocess.check_output(["git", *args], text=True)


def classify_changes(base, head):
    paths = _git(
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        base,
        head,
        "--",
        "python/tests",
    ).split("\0")
    affected_by_path = {}
    for path in filter(None, paths):
        patch = _git(
            "diff",
            "--unified=0",
            "--no-ext-diff",
            "--no-renames",
            base,
            head,
            "--",
            path,
        )
        old_ranges, new_ranges = _changed_ranges(patch)
        for revision, ranges in ((base, old_ranges), (head, new_ranges)):
            if not ranges:
                continue
            try:
                source = _git("show", f"{revision}:{path}")
            except subprocess.CalledProcessError:
                continue
            tests = _affected_tests(source, ranges)
            if tests is None:
                return False, False
            affected_by_path.setdefault(path, []).extend(tests)
    affected = []
    for tests in affected_by_path.values():
        ignored = {_test_identity(test) for test in tests if _ignored_in_ci(test)}
        affected.extend(test for test in tests if _test_identity(test) not in ignored)
    return _classifies(affected, "cuda"), _classifies(affected, "metal")


def _self_test():
    assert _changed_ranges("@@ -6,2 +6,3 @@\n") == (
        [(6, 7)],
        [(6, 8)],
    )
    assert _changed_ranges("@@ -10,0 +11,2 @@\n") == ([], [(11, 12)])
    source = """
import unittest
import mlx.core as mx

class TestBackends(unittest.TestCase):
    @unittest.skipIf(not mx.cuda.is_available(), "CUDA only")
    def test_cuda(self):
        self.assertTrue(True)

    @unittest.skipUnless(mx.metal.is_available(), "Metal only")
    def test_metal(self):
        self.assertTrue(True)

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU only")
    def test_gpu(self):
        self.assertTrue(True)
"""
    tests = _affected_tests(source, [(6, 7)])
    assert tests is not None and _classifies(tests, "cuda")
    assert not _classifies(tests, "metal")
    assert _affected_tests(source, [(6, 9)]) is not None
    tests = _affected_tests(source, [(10, 11)])
    assert tests is not None and _classifies(tests, "metal")
    assert not _classifies(tests, "cuda")
    tests = _affected_tests(source, [(14, 15)])
    assert tests is not None
    assert not _classifies(tests, "cuda")
    assert not _classifies(tests, "metal")
    assert _affected_tests(source, [(2, 2)]) is None
    ci_source = """
import os
import unittest
import mlx.core as mx

class TestBackends(unittest.TestCase):
    @unittest.skipIf(
        not mx.metal.is_available() and "CI" in os.environ, "Metal CI only"
    )
    def test_ci(self):
        self.assertTrue(True)
"""
    ci_test = _affected_tests(ci_source, [(7, 9)])
    assert ci_test is not None and _ignored_in_ci(ci_test[0])
    assert not _classifies(ci_test, "metal")


def main():
    if sys.argv[1:] == ["--self-test"]:
        _self_test()
        return
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    cuda_only, metal_only = classify_changes(sys.argv[1], sys.argv[2])
    print(f"cuda-only={str(cuda_only).lower()}")
    print(f"metal-only={str(metal_only).lower()}")


if __name__ == "__main__":
    main()
