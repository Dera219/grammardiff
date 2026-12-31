"""Unified zero-PyTorch BPE tokenizer bridge for XGrammar and LLGuidance."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BUILTIN_TOKENIZER_ID = "builtin:byte-bpe"

_CORPUS_SEEDS = (
    '{"id":1,"name":"alpha","active":true,"tags":["a","b"],"score":10.5,"meta":null}',
    '{"type":"function","items":[1,2,3],"count":30,"code":"ABC","slug":"abcd"}',
    '[{"ok":false,"err":"timeout","retry":0},{"ok":true,"data":{"x":-0.0,"y":100}}]',
    '<tool_call>{"name":"search","arguments":{"query":"rust lob","limit":10}}</tool_call>',
)


@dataclass(frozen=True)
class TokenizerBundle:
    tokenizer_id: str
    hf_tokenizer_json: str
    vocab_size: int
    eos_token_id: int
    decoded_vocab: tuple[bytes, ...]
    special_token_ids: frozenset[int]
    boundary_token_ids: tuple[int, ...]
    _encode_fn: Callable[[str], list[int]]

    def encode(self, text: str) -> list[int]:
        return self._encode_fn(text)


def _build_builtin_bpe_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=384,
        min_frequency=1,
        special_tokens=["<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(list(_CORPUS_SEEDS) * 25, trainer=trainer)
    return tok


def load_tokenizer_bundle(tokenizer_spec: str = BUILTIN_TOKENIZER_ID) -> TokenizerBundle:
    """Load a HuggingFace fast tokenizer from builtin spec, file path, or Hub ID."""
    if tokenizer_spec == BUILTIN_TOKENIZER_ID:
        tok = _build_builtin_bpe_tokenizer()
    else:
        candidate = Path(tokenizer_spec)
        if candidate.is_file():
            tok = Tokenizer.from_file(str(candidate))
        else:
            tok = Tokenizer.from_pretrained(tokenizer_spec)

    tok.no_padding()
    tok.no_truncation()
    tok_json = tok.to_str()
    vocab_size = tok.get_vocab_size(with_added_tokens=True)

    parsed_tok = json.loads(tok_json)
    special_ids: set[int] = set()
    eos_id: int | None = None
    for entry in parsed_tok.get("added_tokens", []):
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        tid = int(entry["id"])
        content = str(entry.get("content", ""))
        if entry.get("special", False):
            special_ids.add(tid)
        low = content.lower()
        if eos_id is None and ("eos" in low or "endoftext" in low or content in ("</s>", "<|im_end|>", "<|eot_id|>")):
            eos_id = tid
            special_ids.add(tid)

    if eos_id is None:
        eos_id = 0
        special_ids.add(0)

    decoded_list: list[bytes] = []
    try:
        import llguidance as llg

        llg_tok = llg.LLTokenizer(tok_json, n_vocab=vocab_size, eos_token=eos_id)
        for tid in range(vocab_size):
            if llg_tok.is_special_token(tid) or tid in special_ids:
                special_ids.add(tid)
                decoded_list.append(b"")
            else:
                decoded_list.append(llg_tok.decode_bytes([tid]))
    except ImportError:
        for tid in range(vocab_size):
            if tid in special_ids:
                decoded_list.append(b"")
            else:
                decoded_list.append(tok.decode([tid], skip_special_tokens=False).encode("utf-8"))

    structural_chars = set(b'{}[]":,\\0123456789-.tfn \n\t')
    multi_char_first: list[int] = []
    single_struct: list[int] = []
    alpha_probes: list[int] = []
    for tid, raw in enumerate(decoded_list):
        if tid in special_ids or not raw:
            continue
        if len(raw) >= 2 and any(b in structural_chars for b in raw):
            multi_char_first.append(tid)
        elif len(raw) == 1 and raw[0] in structural_chars:
            single_struct.append(tid)
        elif raw in (b"a", b"b", b"A", b"Z", b"_", b"abcd", b"ABC", b"\xc3\xa9"):
            alpha_probes.append(tid)

    boundary_ids = tuple((multi_char_first[:96] + single_struct + alpha_probes)[:192])

    def _encode(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    return TokenizerBundle(
        tokenizer_id=tokenizer_spec,
        hf_tokenizer_json=tok_json,
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        decoded_vocab=tuple(decoded_list),
        special_token_ids=frozenset(special_ids),
        boundary_token_ids=boundary_ids,
        _encode_fn=_encode,
    )
