# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Install HCU compatibility in the standalone server and its Python workers."""

import sys

if sys.argv[0] == "-m" or any("multiprocessing.spawn" in a for a in sys.orig_argv):
    try:
        import bootstrap

        bootstrap.install()
    except Exception as exc:
        # site normally swallows initialization errors and continues into ATOM.
        raise SystemExit("HCU ATOM bootstrap failed") from exc
