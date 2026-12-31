"""Standalone 15-line reproducer: xgrammar 0.2.9 strict_mode=True drops minLength/maxLength beside pattern."""

import json
import xgrammar as xgr

vocab = [bytes([b]) for b in range(128)] + [b"<eos>"]
compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, xgr.VocabType.RAW, stop_token_ids=[128]))
schema = {"type": "string", "minLength": 2, "maxLength": 4, "pattern": "^[a-z]+$"}
cg = compiler.compile_json_schema(json.dumps(schema), strict_mode=True)

for candidate in ['"a"', '"ab"', '"abcd"', '"abcdefg"']:
    m = xgr.GrammarMatcher(cg, terminate_without_stop_token=True)
    accepted = bool(m.accept_string(candidate) and m.is_terminated())
    print(f"candidate={candidate:10s} str_len={len(candidate) - 2} xgrammar_accepts={accepted}")
