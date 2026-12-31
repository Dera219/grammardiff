"""Abstract zero-PyTorch bitmask protocol for constrained-decoding backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from grammardiff.tokenizer_bridge import TokenizerBundle


class BackendMatcher(ABC):
    """Per-request stateful token matcher with bitmask and rollback support."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        ...

    @abstractmethod
    def fill_bitmask(self, out_bitmask: NDArray[np.int32]) -> None:
        """Fill 2D int32 bitmask array of shape (1, ceil(vocab_size / 32))."""

    @abstractmethod
    def accept_token(self, token_id: int) -> bool:
        """Advance state by one token ID."""

    @abstractmethod
    def rollback(self, num_tokens: int = 1) -> None:
        """Rewind state by num_tokens."""

    @abstractmethod
    def reset(self) -> None:
        """Reset matcher to root state."""

    @abstractmethod
    def is_accepting(self) -> bool:
        """True if the consumed prefix already forms a complete valid output."""

    @abstractmethod
    def is_error(self) -> bool:
        """True if the matcher entered an unrecoverable error state."""

    @abstractmethod
    def forced_bytes(self) -> bytes:
        """Deterministic forced literal continuation bytes at current state, if known."""

    @abstractmethod
    def forced_tokens(self) -> list[int]:
        """Fast-forward token sequence at current state, if provided by engine."""


class BackendSession(ABC):
    """Compiled grammar session for one (engine, tokenizer, schema) tuple."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        ...

    @property
    @abstractmethod
    def compile_ms(self) -> float:
        ...

    @property
    @abstractmethod
    def rss_delta_kib(self) -> int:
        ...

    @property
    @abstractmethod
    def warnings(self) -> tuple[str, ...]:
        ...

    @abstractmethod
    def new_matcher(self) -> BackendMatcher:
        ...

    @abstractmethod
    def accepts_string(self, text: str) -> bool:
        """Check full character/byte string acceptance without BPE merge bias."""


def create_backend_sessions(
    backends: tuple[str, ...],
    tokenizer: TokenizerBundle,
    schema: dict[str, Any],
    *,
    compact_whitespace: bool = True,
    any_order: bool = False,
    lenient: bool = False,
) -> dict[str, BackendSession | Exception]:
    """Compile schema across requested backends ('xgrammar', 'llguidance')."""
    out: dict[str, BackendSession | Exception] = {}
    for name in backends:
        norm = name.strip().lower()
        try:
            if norm == "xgrammar":
                from grammardiff.backends.xgrammar_ext import compile_xgrammar_session

                out["xgrammar"] = compile_xgrammar_session(
                    tokenizer,
                    schema,
                    compact_whitespace=compact_whitespace,
                    any_order=any_order,
                    strict_mode=not lenient,
                )
            elif norm == "llguidance":
                from grammardiff.backends.llguidance_ext import compile_llguidance_session

                out["llguidance"] = compile_llguidance_session(
                    tokenizer,
                    schema,
                    compact_whitespace=compact_whitespace,
                    lenient=lenient,
                )
            else:
                out[norm] = ValueError(f"Unknown backend: {name}")
        except Exception as exc:
            out[norm] = exc
    return out
