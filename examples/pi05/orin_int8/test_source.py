"""Focused source/import checks that do not require CUDA or a checkpoint."""

from pathlib import Path
import ast, hashlib, importlib, json, sys, tempfile, unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


class PackageChecks(unittest.TestCase):
    def test_import_is_lazy(self):
        present = "torch" in sys.modules
        importlib.import_module("phyai_orin_int8")
        if not present:
            self.assertNotIn("torch", sys.modules)

    def test_no_server_paths_or_experimental_module_imports(self):
        banned = ("/phyai_workspace/", "/mnt/user-ssd/", "C:\\Users\\", "D:\\thor-work")
        for p in (ROOT / "phyai_orin_int8").rglob("*.py"):
            text = p.read_text(encoding="utf-8-sig")
            for marker in banned:
                self.assertNotIn(marker, text, str(p))
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertNotIn(
                        node.module,
                        {
                            "common",
                            "base",
                            "runtime",
                            "setup_model",
                            "kernels",
                            "backend",
                            "adapter",
                        },
                        str(p),
                    )

    def test_dispatch_fallback_shapes_present(self):
        d = json.loads(
            (ROOT / "phyai_orin_int8/gemm/results/dispatch.json").read_text()
        )
        self.assertEqual(len(d["generic_choices"]), 8)
        self.assertTrue("prefix_N2048_K16384" in d["generic_choices"])
        self.assertTrue("small_N1024_K4096" in d["generic_choices"])


class QualificationChecks(unittest.TestCase):
    def test_source_check_rejects_changed_and_missing_files(self):
        from phyai_orin_int8 import compatibility

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "probe.py"
            path.write_bytes(b"qualified\n")
            expected = {"probe.py": hashlib.sha256(b"qualified\n").hexdigest()}
            with patch.object(compatibility, "QUALIFIED_SOURCE", expected):
                self.assertTrue(compatibility.inspect_source(root)["source_matches"])
                path.write_bytes(b"changed\n")
                self.assertFalse(compatibility.inspect_source(root)["source_matches"])
                path.unlink()
                self.assertFalse(compatibility.inspect_source(root)["source_matches"])

    def test_install_rejects_source_before_accessing_engine(self):
        import phyai_orin_int8
        from phyai_orin_int8 import compatibility

        class UntouchedEngine:
            def __getattribute__(self, name):
                raise AssertionError("Installation touched an unqualified engine")

        present = "torch" in sys.modules
        with patch.object(
            compatibility,
            "require_qualified_source",
            side_effect=RuntimeError("unqualified source"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unqualified source"):
                phyai_orin_int8.install(UntouchedEngine(), [])
        if not present:
            self.assertNotIn("torch", sys.modules)

    def test_explicit_build_options_are_lazy_and_validate_jobs(self):
        from phyai_orin_int8 import _build

        present = "torch" in sys.modules
        with self.assertRaises(ValueError):
            _build.configure(cutlass_include=None, build_jobs=0)
        with self.assertRaises(ValueError):
            _build.configure(cutlass_include=None, build_jobs=True)
        if not present:
            self.assertNotIn("torch", sys.modules)

    def test_cannot_change_build_options_after_a_library_was_loaded(self):
        from phyai_orin_int8 import _build

        with patch.object(_build, "extension") as extension:
            extension.cache_info.return_value.currsize = 1
            with self.assertRaisesRegex(RuntimeError, "cannot change"):
                _build.configure(cutlass_include=Path("different-cutlass"))


if __name__ == "__main__":
    unittest.main()
