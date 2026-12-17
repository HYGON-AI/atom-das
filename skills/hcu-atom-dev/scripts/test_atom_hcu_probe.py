# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run the real launcher hooks in an isolated Python environment without a GPU."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path


class ProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        repo = Path(__file__).resolve().parents[3]
        cls.tools = cls.root / "skills/hcu-atom-dev/scripts"
        cls.tools.mkdir(parents=True)
        shutil.copy(Path(__file__).with_name("atom_hcu_probe.py"), cls.tools)
        cls.hcu = cls.root / "hcu"
        for mode in ("standalone", "sglang_qwen4"):
            folder = cls.hcu / "scripts" / mode
            folder.mkdir(parents=True)
            shutil.copy(repo / "hcu/scripts" / mode / "sitecustomize.py", folder)
        shutil.copy(repo / "hcu/scripts/install_hook.sh", cls.hcu / "scripts")
        for package in ("atom", "aiter"):
            directory = cls.root / package
            directory.mkdir(parents=True)
            (directory / "__init__.py").touch()
        bridge = "adapter/atom_adapter/sglang_qwen4.py"
        (cls.hcu / bridge).parent.mkdir(parents=True)
        (cls.hcu / bridge).write_text("def install(): pass\n")
        (cls.hcu / "bootstrap.py").write_text(
            "import os, sys\n"
            "def install():\n"
            "    if os.getenv('SKIP_CHILD') and sys.argv[0] != '-m': return\n"
            "    import aiter\n"
            "    aiter.__atom_compat_added__ = {'attrs': []}\n"
        )
        venv.create(cls.root / "env", symlinks=True, with_pip=False)
        cls.python = cls.root / "env/bin/python"

    def probe(self, mode, *args, success=True, **env):
        paths = (self.hcu / "scripts" / mode, self.hcu, self.root, self.tools)
        result = subprocess.run(
            [self.python, "-m", "atom_hcu_probe", mode, *args],
            cwd=self.root,
            check=False,
            env={"PYTHONPATH": os.pathsep.join(map(str, paths)), **env},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr)
        self.assertTrue(result.stdout, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_private_startup(self):
        for mode in ("standalone", "sglang_qwen4"):
            parent, child = self.probe(mode)
            self.assertEqual((parent["role"], child["role"]), ("parent", "spawn"))
            self.assertNotEqual(parent["pid"], child["pid"])
            self.assertEqual(parent["sources"], child["sources"])

    def test_child_missing_bootstrap(self):
        parent, child = self.probe("standalone", success=False, SKIP_CHILD="1")
        self.assertFalse(parent["errors"])
        self.assertTrue(child["errors"])

    def test_wrong_source(self):
        (parent,) = self.probe("standalone", "--aiter-file", "other.py", success=False)
        self.assertIn("aiter expected", parent["errors"][0])

    def test_shadowed_atom_root(self):
        (parent,) = self.probe("standalone", success=False, ATOM_ROOT="external")
        self.assertIn("atom expected", parent["errors"][0])

    def test_pth_isolation(self):
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        site = self.root / "env/lib" / version / "site-packages"
        hook = ["bash", self.hcu / "scripts/install_hook.sh"]
        subprocess.run([*hook, site], check=True)
        try:
            parent, child = self.probe("pth")
            self.assertEqual(parent["sources"]["pth_hcu"], str(self.hcu))
            self.assertEqual(parent["sources"], child["sources"])
            (mixed,) = self.probe("standalone", success=False)
            self.assertIn("pth_hcu expected", mixed["errors"][0])
        finally:
            subprocess.run([*hook, "--remove", site], check=True)

        (parent,) = self.probe("pth", success=False)
        self.assertTrue(parent["errors"])


if __name__ == "__main__":
    unittest.main()
