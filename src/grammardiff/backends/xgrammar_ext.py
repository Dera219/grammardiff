"""Zero-PyTorch DLPack NumPy adapter for XGrammar."""

from __future__ import annotations

import json
import resource
import sys
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grammardiff.backends.base import BackendMatcher, BackendSession
from grammardiff.tokenizer_bridge import TokenizerBundle


def _rss_kib() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru // 1024)
    return int(ru)


class XGrammarMatcherAdapter(BackendMatcher):
    def __init__(self, compiled_grammar: Any) -> None:
        import xgrammar as xgr

        self._matcher = xgr.GrammarMatcher(
            compiled_grammar,
            terminate_without_stop_token=True,
            max_rollback_tokens=-1,
        )
        self._in_error = False

    @property
    def engine_name(self) -> str:
        return "xgrammar"

    def fill_bitmask(self, out_bitmask: NDArray[np.int32]) -> None:
        out_bitmask.fill(-1)
        if self._in_error:
            out_bitmask.fill(0)
            return
        need_apply = self._matcher.fill_next_token_bitmask(out_bitmask)
        if not need_apply:
            out_bitmask.fill(-1)

    def accept_token(self, token_id: int) -> bool:
        ok = bool(self._matcher.accept_token(token_id))
        if not ok:
            self._in_error = True
        return ok

    def rollback(self, num_tokens: int = 1) -> None:
        self._matcher.rollback(num_tokens)
        self._in_error = False

    def reset(self) -> None:
        self._matcher.reset()
        self._in_error = False

    def is_accepting(self) -> bool:
        return bool(self._matcher.is_terminated())

    def is_error(self) -> bool:
        return self._in_error

    def forced_bytes(self) -> bytes:
        try:
            return self._matcher.find_jump_forward_string().encode("utf-8")
        except Exception:
            return b""

    def forced_tokens(self) -> list[int]:
        try:
            return list(self._matcher.find_jump_forward_tokens())
        except Exception:
            return []


class XGrammarSessionAdapter(BackendSession):
    def __init__(
        self,
        compiled_grammar: Any,
        compile_ms: float,
        rss_delta_kib: int,
    ) -> None:
        self._compiled = compiled_grammar
        self._compile_ms = compile_ms
        self._rss_delta_kib = rss_delta_kib

    @property
    def engine_name(self) -> str:
        return "xgrammar"

    @property
    def compile_ms(self) -> float:
        return self._compile_ms

    @property
    def rss_delta_kib(self) -> int:
        return self._rss_delta_kib

    @property
    def warnings(self) -> tuple[str, ...]:
        return ()

    def new_matcher(self) -> BackendMatcher:
        return XGrammarMatcherAdapter(self._compiled)

    def accepts_string(self, text: str) -> bool:
        import xgrammar as xgr

        m = xgr.GrammarMatcher(
            self._compiled,
            terminate_without_stop_token=True,
        )
        return bool(m.accept_string(text) and m.is_terminated())


def compile_xgrammar_session(
    tokenizer: TokenizerBundle,
    schema: dict[str, Any],
    *,
    compact_whitespace: bool = True,
    any_order: bool = False,
    strict_mode: bool = True,
) -> XGrammarSessionAdapter:
    import xgrammar as xgr

    tok_info = xgr.TokenizerInfo(
        list(tokenizer.decoded_vocab),
        xgr.VocabType.RAW,
        vocab_size=tokenizer.vocab_size,
        stop_token_ids=[tokenizer.eos_token_id],
    )
    compiler = xgr.GrammarCompiler(
        tok_info,
        max_threads=1,
        cache_enabled=False,
    )
    schema_str = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    seps = (",", ":") if compact_whitespace else None
    rss_before = _rss_kib()
    t0 = time.perf_counter()
    compiled = compiler.compile_json_schema(
        schema_str,
        any_whitespace=not compact_whitespace,
        separators=seps,
        strict_mode=strict_mode,
        any_order=any_order,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _rss_kib()
    return XGrammarSessionAdapter(
        compiled_grammar=compiled,
        compile_ms=dt_ms,
        rss_delta_kib=max(0, rss_after - rss_before),
    )
