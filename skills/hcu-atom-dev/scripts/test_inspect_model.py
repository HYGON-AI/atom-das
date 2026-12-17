# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the offline inspector without importing the checkpoint or ATOM."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class InspectModelTest(unittest.TestCase):
    def inspect(self, directory, status=0, *args):
        script = Path(__file__).with_name("inspect_model.py")
        result = subprocess.run(
            [sys.executable, "-I", "-S", script, directory, *args],
            check=False,
            env={},
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return json.loads(result.stdout) if status != 2 else result.stderr

    def test_nested_config(self):
        repo = Path(__file__).resolve().parents[3]
        info = self.inspect(repo / "tests/models/deepseek_v41/fixtures")
        self.assertEqual(info["module"], "atom.models.deepseek_v41.runtime")
        self.assertEqual(info["root"]["quantization_config"]["quant_method"], "fp8")
        self.assertEqual(info["text"]["model_type"], "deepseek_v41_text")

    def test_external_alias_and_missing_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "atom/models").mkdir(parents=True)
            (root / "atom/config.py").write_text(
                "ARCH_ALIASES: dict = {'Alias': 'Model'}\nraise RuntimeError\n"
            )
            (root / "atom/models/registry.py").write_text(
                "support_model_arch_dict = {'Model': 'pkg.impl.Model'}\n"
            )
            cfg = root / "config.json"
            cfg.write_text('{"architectures": ["Alias"]}')
            info = self.inspect(root, 0, "--atom-root", root)
            self.assertEqual(info["architecture"], "Model")
            self.assertEqual(info["module"], "pkg.impl")
            cfg.write_text('{"architectures": ["Unknown"]}')
            self.assertIsNone(self.inspect(root, 1, "--atom-root", root)["candidate"])
            cfg.write_text("{}")
            self.assertIn("architectures", self.inspect(root, 2))


if __name__ == "__main__":
    unittest.main()
