# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Alignment check: ATOM (this adapter) vs the HCU SGLang baseline.

Both servers are asked the same prompts greedily and the outputs are compared.
The comparison is on *text first*, then on token ids, because the id comparison
has one trap worth writing down:

ATOM does not return output ids, so they are derived by re-tokenizing
``prompt + text`` and dropping the prompt prefix. That is exact for greedy
decoding *except* at the prompt boundary, where the tokenizer may merge the last
prompt character with the first generated one (``":"`` + ``"\n"`` becomes one
token). When that happens the derived list is one token shorter and decodes to a
different string, even though both servers produced byte-identical text.

So the rule this script enforces is:

* text must match exactly -- that is the real contract;
* ids must match, unless the derived list fails to round-trip, in which case the
  baseline's ids are decoded and compared to the text instead of compared to
  the derived list.

Usage::

    ATOM_PORT=8000 SGLANG_PORT=8030 \\
    python matrix/test_atom_vs_sglang.py
"""

from __future__ import annotations

import json
import os
import urllib.request

MODEL = os.environ.get(
    "ALIGN_MODEL", "/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-0.6B"
)
ATOM_PORT = int(os.environ.get("ATOM_PORT", "8000"))
SGLANG_PORT = int(os.environ.get("SGLANG_PORT", "8030"))
NTOK = int(os.environ.get("ALIGN_TOKENS", "24"))

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Q: What is 17 * 23?\nA:",
    "写一句关于秋天的话：",
]


def _post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=180))


def atom_text(prompt: str) -> str:
    d = _post(
        ATOM_PORT,
        "/v1/completions",
        {"model": MODEL, "prompt": prompt, "max_tokens": NTOK, "temperature": 0},
    )
    return d["choices"][0]["text"]


def sglang_output(prompt: str) -> tuple[str, list[int]]:
    d = _post(
        SGLANG_PORT,
        "/generate",
        {"text": prompt, "sampling_params": {"max_new_tokens": NTOK, "temperature": 0}},
    )
    return d["text"], d["output_ids"]


def main() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    failures = 0

    for prompt in PROMPTS:
        a_text = atom_text(prompt)
        s_text, s_ids = sglang_output(prompt)
        prompt_len = len(tok.encode(prompt, add_special_tokens=False))
        a_ids = tok.encode(prompt + a_text, add_special_tokens=False)[prompt_len:]

        text_ok = a_text == s_text
        derived_round_trips = tok.decode(a_ids) == a_text
        if derived_round_trips:
            ids_ok = a_ids == s_ids
            detail = f"ids_equal={ids_ok}"
        else:
            # Boundary merge: the baseline's ids are the authority.
            ids_ok = tok.decode(s_ids) == a_text
            detail = f"ids_roundtrip={ids_ok} (derived list does not round-trip)"

        print(f"{prompt!r}\n  text_equal={text_ok} {detail}")
        if not text_ok:
            print(f"  atom  ={a_text!r}\n  sglang={s_text!r}")
        if not (text_ok and ids_ok):
            failures += 1

    print("FAILS", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
