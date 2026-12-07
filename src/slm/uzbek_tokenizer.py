"""Build and run a manually specified Uzbek morphology-aware BPE."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import string
import unicodedata
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import yaml
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

SPECIALS = ["<|endoftext|>", "<|padding|>", "<|startoftext|>"]
APOSTROPHES = "'ʻʼ‘’`"
LATIN_WORD = frozenset(string.ascii_lowercase + "'")
CANONICAL = str.maketrans(
    string.ascii_uppercase + APOSTROPHES,
    string.ascii_lowercase + "'" * len(APOSTROPHES),
)
VOWELS = ("a", "e", "i", "o", "u", "o'")
# Keep apostrophes in Uzbek letters and between letters, and preserve the full input.
WORD = rf"[\p{{L}}\p{{M}}]+(?:[{APOSTROPHES}][\p{{L}}\p{{M}}]+)*(?:(?<=[OoGg])[{APOSTROPHES}])?"


def _word_split(leading_space: bool = False):
    pattern = f" ?(?:{WORD})" if leading_space else WORD
    return pre_tokenizers.Split(Regex(pattern), behavior="isolated")


def _condition_matches(condition: str, prefix: str) -> bool:
    if condition == "vowel":
        return prefix.endswith(VOWELS)
    if condition == "consonant":
        return not prefix.endswith(VOWELS)
    if condition == "other":
        return not prefix.endswith(("k", "q"))
    if condition == "locative":
        return prefix.endswith("da")
    if condition == "dir":
        return prefix in {"eg", "kul", "quv", "yon", "bil", "sez", "yoz", "yuv", "tomiz", "o'tkaz"}
    if condition == "tir":
        return not _condition_matches("dir", prefix)
    if condition in ("k", "q"):
        return prefix.endswith(condition)
    raise ValueError(f"Unknown stem condition: {condition}")


class CyrillicOrthography:
    """Map hand-authored spellings to Latin lookup keys and keep source offsets."""

    def __init__(self, config: dict, added_aliases: dict[str, str] | None = None):
        self.letters = config["letters"]
        self.vowels = frozenset(config["vowels"])
        self.base_aliases = config["noun_aliases"]
        self.aliases = self.base_aliases | (added_aliases or {})
        self.alias_lengths = sorted({len(stem) for stem in self.aliases}, reverse=True)
        self.atoms = config["atoms"].split()
        self.to_cyrillic = {latin: cyrillic for cyrillic, latin in self.letters.items() if latin}
        self.to_cyrillic.update({"e": "е", "ye": "е"})
        self.graphemes = sorted(
            (key for key in self.to_cyrillic if len(key) > 1 and not key.startswith("y")),
            key=len,
            reverse=True,
        )

    def lookup(self, word: str) -> tuple[str, dict[int, int], str]:
        """Return the Latin lookup key, aligned boundaries and optional loan stem."""
        start = next((length for length in self.alias_lengths if word[:length] in self.aliases), 0)
        alias = self.aliases[word[:start]] if start else ""
        parts = [alias]
        length = len(alias)
        offsets = {0: 0, length: start}
        for i in range(start, len(word)):
            letter = word[i]
            previous = word[i - 1] if i else ""
            if letter == "е" and (not previous or previous in self.vowels or previous in "йъь"):
                part = "ye"
            else:
                part = self.letters[letter]
            parts.append(part)
            length += len(part)
            offsets[length] = i + 1
        return "".join(parts), offsets, alias

    def render_unit(self, unit: str) -> str:
        """Render a Latin vocabulary unit in the authored Cyrillic alphabet."""
        graphemes = []
        while unit:
            grapheme = next((key for key in self.graphemes if unit.startswith(key)), unit[0])
            graphemes.append(grapheme)
            unit = unit[len(grapheme) :]

        letters = []
        i = 0
        while i < len(graphemes):
            grapheme = graphemes[i]
            if grapheme == "y" and i + 1 < len(graphemes) and graphemes[i + 1] in ("a", "e", "o", "u"):
                grapheme += graphemes[i + 1]
                i += 1
            if grapheme == "e" and (not letters or letters[-1] in self.vowels or letters[-1] in "йъь"):
                letters.append("э")
            else:
                letters.append(self.to_cyrillic[grapheme])
            i += 1
        return "".join(letters)


class ReformedLatinOrthography:
    """Use the 2027 letter correspondences while keeping the original spans."""

    def __init__(self, config: dict):
        self.spellings = config["letters"]
        self.lookup_letters = {letter: digraph for digraph, letter in self.spellings.items()}
        self.pattern = re.compile("|".join(re.escape(form) for form in self.spellings))

    def render_unit(self, unit: str) -> str:
        """Render a canonical lowercase unit in the reformed Latin alphabet."""
        return self.pattern.sub(lambda match: self.spellings[match[0]], unit)

    def lookup(self, surface: str) -> tuple[str, dict[int, int]] | None:
        """Return a lookup key and original offsets when reformed letters occur."""
        if not self.lookup_letters.keys() & set(unicodedata.normalize("NFC", surface).lower()):
            return None
        parts = []
        offsets = {0: 0}
        source = key = 0
        while source < len(surface):
            end = source + 1
            while end < len(surface) and unicodedata.combining(surface[end]):
                end += 1
            letter = unicodedata.normalize("NFC", surface[source:end]).lower()
            part = self.lookup_letters.get(letter, letter.translate(CANONICAL))
            parts.append(part)
            key += len(part)
            offsets[key] = end
            source = end
        return "".join(parts), offsets


class UzbekMorphology:
    """Apply ordered affix slots to hand-listed Uzbek stems."""

    def __init__(self, grammar: dict):
        self.base_stems = {}
        for family, words in grammar["stems"].items():
            for stem in words.split():
                self.base_stems.setdefault(stem, []).append(family)
        self.base_fixed = set(grammar["fixed"].split())
        self.stems = {stem: families.copy() for stem, families in self.base_stems.items()}
        extension = grammar.get("lexicon_extension", {})
        additions = grammar.get("stem_additions", {})
        self.prefer_base = extension.get("prefer_base_analysis", False)
        for lexicon in (extension, additions):
            for family, words in lexicon.get("stems", {}).items():
                if family not in grammar["patterns"]:
                    raise ValueError(f"Missing extension patterns for stem family: {family}")
                for stem in words.split():
                    families = self.stems.setdefault(stem, [])
                    if family not in families:
                        families.append(family)
        self.fixed = self.base_fixed | set(extension.get("fixed", "").split())
        self.exceptions = {word: tuple(parts.split()) for word, parts in grammar["exceptions"].items()}
        for word, parts in self.exceptions.items():
            if "".join(parts) != word:
                raise ValueError(f"Exception changes spelling: {word}")

        self.forms = {
            group: sorted(
                ((form, condition) for condition, forms in variants.items() for form in forms.split()),
                key=lambda pair: -len(pair[0]),
            )
            for group, variants in grammar["affixes"].items()
        }
        self.stem_conditions = {name: set(stems.split()) for name, stems in grammar.get("stem_conditions", {}).items()}
        self.patterns = {
            family: [tuple((slot.rstrip("!"), slot.endswith("!")) for slot in row.split()) for row in rows]
            for family, rows in grammar["patterns"].items()
        }
        for family in set(grammar["stems"]) | set(self.patterns):
            if family not in self.patterns:
                raise ValueError(f"Missing patterns for stem family: {family}")
            for pattern in self.patterns[family]:
                for group, _ in pattern:
                    if group not in self.forms:
                        raise ValueError(f"Unknown affix group: {group}")
        self.unlisted_patterns = self.patterns["unlisted_nominal"]
        self.plurals = tuple(form for form, _ in self.forms["plural"])
        self.max_stem = max(map(len, self.stems))
        base_alternations = grammar.get("possessive_stem_changes", {})
        self.possessive_stems = base_alternations | additions.get("possessive_stem_changes", {})
        if set(self.possessive_stems) - self.stems.keys():
            raise ValueError("Possessive alternation requires a listed base stem")
        self.base_possessive_surfaces = sorted(set(base_alternations.values()), key=lambda stem: (-len(stem), stem))
        self.possessive_surfaces = sorted(set(self.possessive_stems.values()), key=lambda stem: (-len(stem), stem))
        self.alternation_pattern = tuple(
            (group, group == "possessive")
            for group in ("possessive", "case", "locative_attributive", "predicate", "question")
        )
        self._cached_analysis = lru_cache(maxsize=16_384)(self._analyse)
        cyrillic = grammar.get("cyrillic")
        aliases = additions.get("cyrillic_aliases", {})
        if set(aliases.values()) - self.stems.keys():
            raise ValueError("A Cyrillic alias requires a listed base stem")
        self.cyrillic = CyrillicOrthography(cyrillic, aliases) if cyrillic else None
        reformed = grammar.get("reformed_latin")
        self.reformed = ReformedLatinOrthography(reformed) if reformed else None
        self.leading_space = bool(grammar.get("leading_space"))
        self.cyrillic_exceptions = {
            word: tuple(parts.split()) for word, parts in (cyrillic or {}).get("exceptions", {}).items()
        }
        for word, parts in self.cyrillic_exceptions.items():
            if "".join(parts) != word:
                raise ValueError(f"Cyrillic exception changes spelling: {word}")

    def _match(self, word: str, offset: int, pattern: tuple) -> tuple[str, ...] | None:
        if not pattern:
            return () if offset == len(word) else None
        (group, required), *rest = pattern
        rest = tuple(rest)
        for form, condition in self.forms[group]:
            if word.startswith(form, offset) and self._allows_affix(condition, word[:offset]):
                tail = self._match(word, offset + len(form), rest)
                if tail is not None:
                    return (form, *tail)
        return None if required else self._match(word, offset, rest)

    def _allows_affix(self, condition: str, prefix: str) -> bool:
        if condition == "any":
            return True
        if condition in self.stem_conditions:
            return prefix in self.stem_conditions[condition]
        return _condition_matches(condition, prefix)

    def _match_stem(self, word: str, stems: dict[str, list[str]], alias: str) -> tuple[str, ...] | None:
        for end in range(min(max(self.max_stem, len(alias)), len(word) - 1), 0, -1):
            stem = word[:end]
            for family in stems.get(stem, ("noun",) if stem == alias else ()):
                for pattern in self.patterns[family]:
                    tail = self._match(word, end, pattern)
                    if tail:
                        return (stem, *tail)
        return None

    def _analyse(self, word: str, alias: str = "") -> tuple[str, ...]:
        if word in self.exceptions:
            return self.exceptions[word]
        if self.possessive_surfaces and word not in self.stems and word not in self.fixed:
            for stem in self.possessive_surfaces:
                if word.startswith(stem):
                    ending = self._match(word, len(stem), self.alternation_pattern)
                    if ending:
                        return (stem, *ending)
        if self.prefer_base:
            if word in self.base_fixed or word in self.base_stems:
                return (word,)
            base = self._match_stem(word, self.base_stems, alias)
            if base:
                return base
        if word in self.fixed or word in self.stems:
            return (word,)
        parts = self._match_stem(word, self.stems, alias)
        if parts:
            return parts
        # An unlisted Latin stem needs two cues. A bare matching ending is ambiguous.
        if set(word) <= LATIN_WORD:
            for plural in self.plurals:
                end = word.rfind(plural, 3)
                if end >= 3 and any(letter in word[:end] for letter in "aeiou"):
                    for pattern in self.unlisted_patterns:
                        tail = self._match(word, end, pattern)
                        if tail:
                            return (word[:end], *tail)
        return (word,)

    def segment(self, surface: str) -> tuple[str, ...]:
        """Segment one word into surface spans, retaining spelling and case."""
        lowercase = surface.lower()
        offsets = None
        if lowercase in self.cyrillic_exceptions:
            parts = self.cyrillic_exceptions[lowercase]
        elif self.cyrillic and lowercase and all(letter in self.cyrillic.letters for letter in lowercase):
            lookup, offsets, alias = self.cyrillic.lookup(lowercase)
            parts = self._cached_analysis(lookup, alias)
        else:
            reformed = self.reformed.lookup(surface) if self.reformed else None
            if reformed is not None:
                lookup, offsets = reformed
            else:
                lookup = surface.translate(CANONICAL)
            parts = self._cached_analysis(lookup)
        if len(parts) < 2:
            return (surface,)
        start = 0
        spans = []
        position = 0
        for part in parts:
            position += len(part)
            end = position if offsets is None else offsets.get(position)
            if end is None or end <= start:
                return (surface,)
            spans.append(surface[start:end])
            start = end
        return tuple(spans)

    def pre_tokenize(self, pretok) -> None:
        """Apply the grammar to word spans found by the native pretokenizer."""
        pretok.split(self._split)

    def _split(self, _index, normalized):
        text = str(normalized)
        prefix = int(self.leading_space and text.startswith(" "))
        start = 0
        spans = []
        for part in self.segment(text[prefix:]):
            end = start + len(part) + (prefix if start == 0 else 0)
            spans.append(normalized[start:end])
            start = end
        return spans


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _authored_units(grammar: dict, morphology: UzbekMorphology):
    original_vocab = set(grammar["fixed"].split())
    for words in grammar["stems"].values():
        original_vocab.update(words.split())
    affixes = [form for forms in morphology.forms.values() for form, _ in forms]
    order = grammar.get("manual_priority", {})
    ordered_affixes = order.get("affixes", "").split()
    ordered_roots = order.get("roots", "").split()
    if set(ordered_affixes) - set(affixes):
        raise ValueError("Manual priority refers to an unknown affix")
    if set(ordered_roots) - (morphology.stems.keys() | morphology.fixed):
        raise ValueError("Manual priority refers to an unknown word")
    groups = (
        grammar["graphemes"].split(),
        grammar["hyphen_particles"].split(),
        ordered_affixes,
        affixes,
        (part for parts in morphology.exceptions.values() for part in parts),
        morphology.base_possessive_surfaces,
        ordered_roots,
        sorted(original_vocab),
    )
    for group in groups:
        yield from group


def _case_variants(unit: str):
    yield unit
    yield unit[:1].upper() + unit[1:]
    yield unit.upper()


def _latin_units(authored: list[str]):
    for unit in authored:
        spellings = (unit.replace("'", mark) for mark in APOSTROPHES) if "'" in unit else (unit,)
        for spelling in spellings:
            yield from _case_variants(spelling)


def _cyrillic_units(authored: list[str], morphology: UzbekMorphology):
    orthography = morphology.cyrillic
    for unit in authored:
        yield from _case_variants(orthography.render_unit(unit))
    for unit in [*orthography.atoms, *orthography.base_aliases]:
        yield from _case_variants(unit)
    for parts in morphology.cyrillic_exceptions.values():
        for part in parts:
            yield from _case_variants(part)


def _extended_units(grammar: dict, morphology: UzbekMorphology, authored: list[str]) -> Iterator[str]:
    extension = grammar.get("lexicon_extension", {})
    extra = set(extension.get("fixed", "").split())
    for words in extension.get("stems", {}).values():
        extra.update(words.split())
    canonical = sorted(extra - set(authored))
    yield from _latin_units(canonical)
    if morphology.cyrillic:
        for unit in canonical:
            yield from _case_variants(morphology.cyrillic.render_unit(unit))
    if morphology.reformed:
        order = (
            list(dict.fromkeys([*authored, *sorted(extra)]))
            if grammar.get("manual_priority")
            else sorted(set(authored) | extra)
        )
        for unit in order:
            spelling = morphology.reformed.render_unit(unit)
            if spelling != unit:
                yield from _latin_units([spelling])


def _merge_all(unit: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    pieces = list(unit)
    while len(pieces) > 1:
        best = min(
            range(len(pieces) - 1),
            key=lambda i: ranks.get((pieces[i], pieces[i + 1]), len(ranks)),
        )
        if (pieces[best], pieces[best + 1]) not in ranks:
            break
        pieces[best : best + 2] = ["".join(pieces[best : best + 2])]
    return pieces


def _compile_units(units: list[str], vocab: dict, ranks: dict) -> None:
    for unit in units:
        pieces = _merge_all(unit, ranks)
        while len(pieces) > 1:
            left, right = pieces[:2]
            ranks[left, right] = len(ranks)
            merged = left + right
            vocab.setdefault(merged, len(vocab))
            pieces = _merge_all(unit, ranks)


def _compile_spaces(vocab: dict, ranks: dict, authored: set[str], max_prefix: int, preferred: list[str]) -> None:
    # Lower-priority merges absorb one space once the next word piece is complete.
    # Reserve most variants for lowercase words to keep the vocabulary smaller.
    strip_apostrophes = str.maketrans("", "", APOSTROPHES)
    for piece in dict.fromkeys([*preferred, *vocab]):
        original = (
            piece[0].isalpha()
            and (piece.islower() or len(piece) <= 2)
            and not any(mark in piece for mark in "‘’`")
            and (len(piece) <= max_prefix or piece in authored)
            and piece.translate(strip_apostrophes).isalpha()
        )
        if piece in vocab and (original or piece in preferred):
            ranks[" ", piece] = len(ranks)
            vocab[" " + piece] = len(vocab)


def _preferred_space_units(grammar: dict, morphology: UzbekMorphology) -> list[str]:
    order = grammar.get("manual_priority", {})
    roots = order.get("space_titles", "").split()
    known = morphology.stems.keys() | morphology.fixed
    missing = set(roots) - known
    if missing:
        raise ValueError(f"Space priority refers to unknown words: {', '.join(sorted(missing))}")
    selected = []
    for root in roots:
        forms = list(_latin_units([root]))
        if morphology.cyrillic:
            forms.extend(_case_variants(morphology.cyrillic.render_unit(root)))
        if morphology.reformed:
            forms.extend(_latin_units([morphology.reformed.render_unit(root)]))
        selected.extend(piece for piece in forms if piece[0].isupper() and piece[1:].islower())
    return list(dict.fromkeys(selected))


def _interleaved_priority_units(grammar: dict, morphology: UzbekMorphology) -> Iterator[str]:
    for unit in (
        *grammar["graphemes"].split(),
        *grammar["manual_priority"]["affixes"].split(),
        *grammar["manual_priority"]["roots"].split(),
    ):
        yield from _latin_units([unit])
        if morphology.cyrillic:
            yield from _case_variants(morphology.cyrillic.render_unit(unit))
        if morphology.reformed:
            yield from _latin_units([morphology.reformed.render_unit(unit)])


def _appended_stem_units(grammar: dict, morphology: UzbekMorphology) -> Iterator[str]:
    additions = grammar.get("stem_additions", {})
    canonical = [stem for words in additions.get("stems", {}).values() for stem in words.split()]
    canonical.extend(additions.get("possessive_stem_changes", {}).values())
    spellings = list(_latin_units(list(dict.fromkeys(canonical))))
    if morphology.cyrillic:
        for stem in canonical:
            spellings.extend(_case_variants(morphology.cyrillic.render_unit(stem)))
        for alias in additions.get("cyrillic_aliases", {}):
            spellings.extend(_case_variants(alias))
    if morphology.reformed:
        spellings.extend(_latin_units([morphology.reformed.render_unit(stem) for stem in canonical]))
    for unit in dict.fromkeys(spellings):
        if unit.isupper():
            continue
        yield unit
        if morphology.leading_space:
            yield " " + unit


def _build_core(grammar: dict, morphology: UzbekMorphology) -> Tokenizer:
    authored = list(_authored_units(grammar, morphology))
    latin = list(dict.fromkeys(_latin_units(authored)))
    alphabet = sorted(set(string.printable + APOSTROPHES + "".join(latin)))
    tokens = [*SPECIALS, *(f"<0x{byte:02X}>" for byte in range(256)), *alphabet]
    vocab = {token: index for index, token in enumerate(tokens)}
    ranks = {}
    if grammar.get("manual_priority", {}).get("interleave_scripts"):
        priority = list(dict.fromkeys(_interleaved_priority_units(grammar, morphology)))
        for letter in sorted(set("".join(priority))):
            vocab.setdefault(letter, len(vocab))
        _compile_units(priority, vocab, ranks)
    # Compile Latin first so extending the bundle preserves all v1 token IDs and ranks.
    _compile_units(latin, vocab, ranks)
    cyrillic = []
    if morphology.cyrillic:
        cyrillic = list(dict.fromkeys(_cyrillic_units(authored, morphology)))
        letters = "".join(morphology.cyrillic.letters)
        for letter in sorted(set(letters + letters.upper() + "".join(cyrillic))):
            vocab.setdefault(letter, len(vocab))
        _compile_units(cyrillic, vocab, ranks)

    added = list(dict.fromkeys(_extended_units(grammar, morphology, authored)))
    for letter in sorted(set("".join(added))):
        vocab.setdefault(letter, len(vocab))
    _compile_units(added, vocab, ranks)
    units = [*latin, *cyrillic, *added]
    if morphology.leading_space:
        _compile_spaces(
            vocab,
            ranks,
            set(units),
            grammar["leading_space"]["max_prefix_chars"],
            _preferred_space_units(grammar, morphology),
        )
    appended = list(_appended_stem_units(grammar, morphology))
    for letter in sorted(set("".join(appended))):
        vocab.setdefault(letter, len(vocab))
    _compile_units(appended, vocab, ranks)

    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=list(ranks), byte_fallback=True))
    tokenizer.pre_tokenizer = _word_split(morphology.leading_space)
    tokenizer.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    tokenizer.add_special_tokens(SPECIALS)
    if grammar.get("literal_special_tokens"):
        tokenizer.encode_special_tokens = True
    for unit in [*units, *appended]:
        if tokenizer.encode(unit, add_special_tokens=False).tokens != [unit]:
            raise ValueError(f"Authored unit is not atomic in BPE: {unit}")
    return tokenizer


def build_uzbek_bpe(grammar_path: Path, output_dir: Path) -> dict:
    """Compile an authored grammar and save the BPE bundle without corpus training."""
    grammar = _read_yaml(grammar_path)
    morphology = UzbekMorphology(grammar)
    tokenizer = _build_core(grammar, morphology)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_dir / "bpe.json"), pretty=True)
    tokenizer.model.save(str(output_dir))
    target = output_dir / "grammar.yaml"
    if grammar_path.resolve() != target.resolve():
        shutil.copyfile(grammar_path, target)
    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "merges": len(json.loads(tokenizer.to_str())["model"]["merges"]),
        "authored_stems": len(morphology.stems),
        "affix_surfaces": len({form for forms in morphology.forms.values() for form, _ in forms}),
        "special_ids": {token: tokenizer.token_to_id(token) for token in SPECIALS},
    }


def load_uzbek_bpe(bundle: Path) -> Tokenizer:
    """Load the saved BPE and install the Uzbek grammar before encoding."""
    grammar = _read_yaml(bundle / "grammar.yaml")
    morphology = UzbekMorphology(grammar)
    tokenizer = Tokenizer.from_file(str(bundle / "bpe.json"))
    if grammar.get("literal_special_tokens"):
        tokenizer.encode_special_tokens = True
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            tokenizer.pre_tokenizer,
            pre_tokenizers.PreTokenizer.custom(morphology),
        ]
    )
    return tokenizer


def evaluate(bundle: Path, fixture_path: Path) -> dict:
    """Check authored boundaries, atomic tokens, and lossless round trips."""
    grammar = _read_yaml(bundle / "grammar.yaml")
    morphology = UzbekMorphology(grammar)
    tokenizer = load_uzbek_bpe(bundle)
    fixture = _read_yaml(fixture_path)
    failures = []
    for surface, expected in fixture["segment"].items():
        parts = tuple(expected.split())
        actual = morphology.segment(surface)
        if actual != parts:
            failures.append(f"{surface}: expected {parts}, got {actual}")
        elif len(parts) > 1:
            encoding = tokenizer.encode(surface)
            start = len(parts[0])
            suffixes = []
            for part in parts[1:]:
                suffixes.append((part, (start, start + len(part))))
                start += len(part)
            encoded_suffixes = [
                (token, offset) for token, offset in zip(encoding.tokens, encoding.offsets) if offset[1] > len(parts[0])
            ]
            if encoded_suffixes != suffixes:
                failures.append(f"{surface}: unexpected BPE tokens {encoding.tokens}")

    token_cases = fixture.get("tokens", {})
    for surface, expected in token_cases.items():
        tokens = tokenizer.encode(surface).tokens
        if tokens != expected:
            failures.append(f"{surface!r}: expected {expected}, got {tokens}")

    literal_specials = fixture.get("literal_specials", [])
    reserved_ids = {tokenizer.token_to_id(token) for token in SPECIALS}
    for surface in literal_specials:
        encoding = tokenizer.encode(surface, add_special_tokens=False)
        if reserved_ids.intersection(encoding.ids) or tokenizer.decode(encoding.ids) != surface:
            failures.append(f"{surface!r}: literal input emitted a reserved ID or failed to decode")

    texts = [*fixture["segment"], *fixture["roundtrip"], *token_cases, *literal_specials]
    encoded = tokenizer.encode_batch(texts)
    for surface, encoding in zip(texts, encoded):
        if tokenizer.decode(encoding.ids, skip_special_tokens=False) != surface:
            failures.append(f"Round trip failed: {surface!r}")
    return {
        "segmentation_cases": len(fixture["segment"]),
        **({"token_cases": len(token_cases)} if token_cases else {}),
        **({"literal_special_cases": len(literal_specials)} if literal_specials else {}),
        "roundtrip_cases": len(texts),
        "failures": failures,
    }


def main() -> None:
    """Run the reproducible build or inspect tokenization."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--config", required=True, type=Path)
    encode = sub.add_parser("encode")
    encode.add_argument("--bundle", required=True, type=Path)
    encode.add_argument("text")
    args = parser.parse_args()
    if args.command == "build":
        config = _read_yaml(args.config)
        root = args.config.parent
        bundle = root / config["output_dir"]
        report = build_uzbek_bpe(root / config["grammar"], bundle)
        if "evaluations" in config:
            suites = {name: evaluate(bundle, root / path) for name, path in config["evaluations"].items()}
            report.update(
                validation_suites=suites,
                segmentation_cases=sum(suite["segmentation_cases"] for suite in suites.values()),
                roundtrip_cases=sum(suite["roundtrip_cases"] for suite in suites.values()),
                failures=[failure for suite in suites.values() for failure in suite["failures"]],
            )
        else:
            report.update(evaluate(bundle, root / config["evaluation"]))
        (bundle / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["failures"]:
            raise SystemExit(1)
    else:
        tokenizer = load_uzbek_bpe(args.bundle)
        result = tokenizer.encode(args.text)
        print(json.dumps({"tokens": result.tokens, "ids": result.ids}, ensure_ascii=False))


if __name__ == "__main__":
    main()
