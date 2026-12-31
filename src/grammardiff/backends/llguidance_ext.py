"""Zero-PyTorch NumPy bitmask adapter for LLGuidance."""

from __future__ import annotations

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


class _ByteExactAsciiTokenizer:
    """257-token raw byte wrapper for exact character-level language membership tests."""

    def __init__(self) -> None:
        self.tokens = [b""] + [bytes([b]) for b in range(256)]
        self.eos_token_id = 0
        self.bos_token_id = None
        self.special_token_ids = [0]

    def __call__(self, s: bytes | str) -> list[int]:
        raw = s if isinstance(s, bytes) else s.encode("utf-8")
        return [b + 1 for b in raw]


_RAW_BYTE_WRAPPER = _ByteExactAsciiTokenizer()


class LLGuidanceMatcherAdapter(BackendMatcher):
    def __init__(self, llg_tokenizer: Any, grammar_str: str) -> None:
        import llguidance as llg

        self._matcher = llg.LLMatcher(llg_tokenizer, grammar_str, log_level=0)

    @property
    def engine_name(self) -> str:
        return "llguidance"

    def fill_bitmask(self, out_bitmask: NDArray[np.int32]) -> None:
        from llguidance.numpy import fill_next_token_bitmask

        out_bitmask.fill(0)
        if self._matcher.is_error():
            return
        fill_next_token_bitmask(self._matcher, out_bitmask, 0)

    def accept_token(self, token_id: int) -> bool:
        return bool(self._matcher.consume_token(token_id) and not self._matcher.is_error())

    def rollback(self, num_tokens: int = 1) -> None:
        self._matcher.rollback(num_tokens)

    def reset(self) -> None:
        self._matcher.reset()

    def is_accepting(self) -> bool:
        return bool(self._matcher.is_accepting() and not self._matcher.is_error())

    def is_error(self) -> bool:
        return bool(self._matcher.is_error())

    def forced_bytes(self) -> bytes:
        try:
            return bytes(self._matcher.compute_ff_bytes())
        except Exception:
            return b""

    def forced_tokens(self) -> list[int]:
        try:
            return list(self._matcher.compute_ff_tokens())
        except Exception:
            return []


class LLGuidanceSessionAdapter(BackendSession):
    def __init__(
        self,
        llg_tokenizer: Any,
        byte_llg_tokenizer: Any,
        grammar_str: str,
        compile_ms: float,
        rss_delta_kib: int,
        warnings: tuple[str, ...],
    ) -> None:
        self._llg_tok = llg_tokenizer
        self._byte_tok = byte_llg_tokenizer
        self._grammar_str = grammar_str
        self._compile_ms = compile_ms
        self._rss_delta_kib = rss_delta_kib
        self._warnings = warnings

    @property
    def engine_name(self) -> str:
        return "llguidance"

    @property
    def compile_ms(self) -> float:
        return self._compile_ms

    @property
    def rss_delta_kib(self) -> int:
        return self._rss_delta_kib

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._warnings

    def new_matcher(self) -> BackendMatcher:
        return LLGuidanceMatcherAdapter(self._llg_tok, self._grammar_str)

    def accepts_string(self, text: str) -> bool:
        import llguidance as llg

        m = llg.LLMatcher(self._byte_tok, self._grammar_str, log_level=0)
        byte_ids = _RAW_BYTE_WRAPPER(text.encode("utf-8"))
        ok = m.consume_tokens(byte_ids)
        return bool(ok and m.is_accepting() and not m.is_error())


def compile_llguidance_session(
    tokenizer: TokenizerBundle,
    schema: dict[str, Any],
    *,
    compact_whitespace: bool = True,
    lenient: bool = False,
) -> LLGuidanceSessionAdapter:
    import llguidance as llg

    llg_tok = llg.LLTokenizer(
        tokenizer.hf_tokenizer_json,
        n_vocab=tokenizer.vocab_size,
        eos_token=tokenizer.eos_token_id,
    )
    byte_tok = llg.LLTokenizer(llg.TokenizerWrapper(_RAW_BYTE_WRAPPER))

    overrides: dict[str, Any] = {
        "whitespace_flexible": not compact_whitespace,
        "item_separator": ",",
        "key_separator": ":",
        "lenient": lenient,
    }

    rss_before = _rss_kib()
    t0 = time.perf_counter()
    grammar_str = llg.LLMatcher.grammar_from_json_schema(schema, overrides=overrides)
    is_err, msgs = llg.LLMatcher.validate_grammar_with_warnings(grammar_str, llg_tok)
    if is_err:
        raise ValueError("; ".join(msgs) if msgs else "Invalid LLGuidance grammar")
    # Force eager lexer construction by computing initial bitmask once
    probe_matcher = llg.LLMatcher(llg_tok, grammar_str, log_level=0)
    probe_matcher.compute_bitmask()
    if probe_matcher.is_error():
        raise ValueError(probe_matcher.get_error() or "LLMatcher entered error state at root")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _rss_kib()

    return LLGuidanceSessionAdapter(
        llg_tokenizer=llg_tok,
        byte_llg_tokenizer=byte_tok,
        grammar_str=grammar_str,
        compile_ms=dt_ms,
        rss_delta_kib=max(0, rss_after - rss_before),
        warnings=tuple(msgs),
    )
