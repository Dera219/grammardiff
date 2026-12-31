"""Standalone 15-line reproducer: xgrammar 0.2.9 bounded strings violate RFC 8259."""

import json
import numpy as np
import xgrammar as xgr

vocab = [bytes([b]) for b in range(128)] + [b"<eos>"]
compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, xgr.VocabType.RAW, stop_token_ids=[128]))
cg = compiler.compile_json_schema(json.dumps({"type": "string", "minLength": 1}), strict_mode=True)

for s in ['"a\\nb"', '"a\\"b"', '"a\tb"', '"a\x00b"']:
    m = xgr.GrammarMatcher(cg, terminate_without_stop_token=True)
    print(f"input={s!r:10s} xgrammar_accepts={bool(m.accept_string(s) and m.is_terminated())}")

m = xgr.GrammarMatcher(cg, terminate_without_stop_token=True)
assert m.accept_string('"')
mask = np.zeros((1, 5), dtype=np.int32)
m.fill_next_token_bitmask(mask)
ctrl = [f"0x{b:02x}" for b in range(32) if (int(mask[0, b // 32]) >> (b % 32)) & 1]
print(f"backslash_allowed={bool((int(mask[0, 0x5C // 32]) >> (0x5C % 32)) & 1)} allowed_ctrl_count={len(ctrl)}/32")
