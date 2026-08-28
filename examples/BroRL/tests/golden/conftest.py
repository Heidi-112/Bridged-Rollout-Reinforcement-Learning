from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLIME_ROOT = ROOT.parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
if str(SLIME_ROOT) not in sys.path:
    sys.path.insert(0, str(SLIME_ROOT))


class TinyTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=True):
        text = "".join(f"{m.get('role', '')}:{m.get('content', '')}\n" for m in messages)
        if tools:
            text += "tools:" + ",".join(t["function"]["name"] for t in tools) + "\n"
        if add_generation_prompt:
            text += "assistant:"
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)
