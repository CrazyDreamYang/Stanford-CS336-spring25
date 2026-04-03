from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Iterable, Iterator

import pickle
import regex as re


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _normalize_token_bytes(token: bytes | bytearray | str) -> bytes:
    if isinstance(token, bytes):
        return token
    if isinstance(token, bytearray):
        return bytes(token)
    if isinstance(token, str):
        return token.encode("utf-8")
    raise TypeError(f"Unsupported token type: {type(token)!r}")


def _normalize_vocab(vocab: dict[int, bytes | bytearray | str]) -> dict[int, bytes]:
    normalized: dict[int, bytes] = {}
    for token_id, token in vocab.items():
        normalized[int(token_id)] = _normalize_token_bytes(token)
    return normalized


def _normalize_merges(
    merges: Sequence[tuple[bytes | bytearray | str, bytes | bytearray | str]]
) -> list[tuple[bytes, bytes]]:
    return [(_normalize_token_bytes(first), _normalize_token_bytes(second)) for first, second in merges]


def _unique_special_tokens(special_tokens: list[str] | None) -> list[str]:
    if not special_tokens:
        return []
    return list(dict.fromkeys(special_tokens))


def _split_on_special_tokens(text: str, special_tokens: list[str] | None) -> list[str]:
    if not text:
        return []
    specials = _unique_special_tokens(special_tokens)
    if not specials:
        return [text]

    ordered_specials = sorted(specials, key=len, reverse=True)
    union = "|".join(re.escape(token) for token in ordered_specials)
    return [part for part in re.split(f"({union})", text) if part]


def pre_tokenization(
    s: str,
    special_token: list[str] | None,
    keep_special_tokens: bool = True,
) -> list[str]:
    if not special_token:
        return re.findall(PAT, s)

    special_token_set = set(special_token)
    out: list[str] = []
    for part in _split_on_special_tokens(s, special_token):
        if part in special_token_set:
            if keep_special_tokens:
                out.append(part)
            continue
        out.extend(re.findall(PAT, part))
    return out


def word_2_byte(word: str) -> tuple[bytes, ...]:
    return tuple(bytes([b]) for b in word.encode("utf-8"))


def _word_pairs(word: Sequence[bytes]) -> tuple[tuple[bytes, bytes], ...]:
    if len(word) < 2:
        return ()
    return tuple(zip(word, word[1:]))


def _contains_pair(word: Sequence[bytes], pair: tuple[bytes, bytes]) -> bool:
    first, second = pair
    return any(left == first and right == second for left, right in zip(word, word[1:]))


def _merge_pair_in_word(word: Sequence[bytes], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    if len(word) < 2:
        return tuple(word)

    first, second = pair
    merged: list[bytes] = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
            merged.append(first + second)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def _init_vocab(special_tokens: list[str] | None) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}
    next_id = 0
    seen: set[bytes] = set()

    for token in _unique_special_tokens(special_tokens):
        token_bytes = token.encode("utf-8")
        if token_bytes not in seen:
            vocab[next_id] = token_bytes
            seen.add(token_bytes)
            next_id += 1

    for value in range(256):
        token_bytes = bytes([value])
        if token_bytes not in seen:
            vocab[next_id] = token_bytes
            next_id += 1

    return vocab


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    **_: object,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab = _init_vocab(special_tokens)
    if len(vocab) >= vocab_size:
        return vocab, []

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    word_counts: Counter[tuple[bytes, ...]] = Counter()
    for pretoken in pre_tokenization(text, special_tokens, keep_special_tokens=False):
        word = word_2_byte(pretoken)
        if word:
            word_counts[word] += 1

    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    pair_to_words: defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)

    for word, count in word_counts.items():
        pairs = _word_pairs(word)
        for pair in pairs:
            pair_counts[pair] += count
        for pair in set(pairs):
            pair_to_words[pair].add(word)

    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size and pair_counts:
        best_pair = max(pair_counts.items(), key=lambda item: (item[1], item[0]))[0]
        merges.append(best_pair)
        vocab[len(vocab)] = best_pair[0] + best_pair[1]

        affected_words = list(pair_to_words.pop(best_pair, set()))
        replacement_counts: Counter[tuple[bytes, ...]] = Counter()

        for word in affected_words:
            count = word_counts.pop(word, 0)
            if count == 0:
                continue

            old_pairs = _word_pairs(word)
            for pair in old_pairs:
                pair_counts[pair] -= count
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
            for pair in set(old_pairs):
                words_for_pair = pair_to_words.get(pair)
                if words_for_pair is None:
                    continue
                words_for_pair.discard(word)
                if not words_for_pair:
                    del pair_to_words[pair]

            replacement_counts[_merge_pair_in_word(word, best_pair)] += count

        for word, count in replacement_counts.items():
            word_counts[word] += count
            new_pairs = _word_pairs(word)
            for pair in new_pairs:
                pair_counts[pair] += count
            for pair in set(new_pairs):
                pair_to_words[pair].add(word)

    return vocab, merges


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        """
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None = None
        """
        self.vocab = _normalize_vocab(dict(vocab))
        self.merges = _normalize_merges(list(merges))
        self.special_tokens = _unique_special_tokens(special_tokens)

        self.byte_2_id_vocab = {token: token_id for token_id, token in self.vocab.items()}
        self.merges_ranking = {merge: idx for idx, merge in enumerate(self.merges)}

        self.special_tokens_2_bytes = [token.encode("utf-8") for token in self.special_tokens]
        for special_token in self.special_tokens_2_bytes:
            if special_token not in self.byte_2_id_vocab:
                token_id = len(self.vocab)
                self.vocab[token_id] = special_token
                self.byte_2_id_vocab[special_token] = token_id

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens=None):
        with open(vocab_filepath, "rb") as vocab_file:
            raw_vocab = pickle.load(vocab_file)
        with open(merges_filepath, "rb") as merges_file:
            raw_merges = pickle.load(merges_file)
        return cls(raw_vocab, raw_merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for part in self.pre_tokenization(text, self.special_tokens):
            if part in self.special_tokens:
                token_ids.append(self.byte_2_id_vocab[part.encode("utf-8")])
            else:
                token_ids.extend(self.encode_text(part))
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        byte_list = b"".join(self.vocab[token_id] for token_id in ids)
        return byte_list.decode("utf-8", errors="replace")

    def encode_text(self, pre_token: str):
        if not pre_token:
            return []
        word_byte = word_2_byte(pre_token)
        word_byte_after_merge = self.apply_merge(word_byte)
        return [self.byte_2_id_vocab[merged_bytes] for merged_bytes in word_byte_after_merge]

    def apply_merge(self, word_byte):
        word = list(word_byte)
        if len(word) < 2:
            return word

        while True:
            best_pair = None
            best_rank = None
            for pair in zip(word, word[1:]):
                rank = self.merges_ranking.get(pair)
                if rank is None:
                    continue
                if best_rank is None or rank < best_rank:
                    best_pair = pair
                    best_rank = rank

            if best_pair is None:
                break

            word = list(_merge_pair_in_word(word, best_pair))
        return word

    def pre_tokenization(self, s: str, special_token: list[str]):
        return pre_tokenization(s, special_token, keep_special_tokens=True)
