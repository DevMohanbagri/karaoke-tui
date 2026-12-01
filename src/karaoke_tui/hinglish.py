"""Lightweight built-in Devanagari-to-Hinglish transliterator with Hindi schwa deletion.

Converts Devanagari Hindi lyrics into natural, diacritic-free ASCII Hinglish
(e.g., "तुम ही हो" -> "tum hi ho", "दिल मेरा है नासमझ कितना" -> "dil mera hai nasamajh kitna").
"""

from __future__ import annotations

import re
import unicodedata

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]+")
_LRC_TAG_RE = re.compile(r"^((?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+)(.*)$")

_VIRAMA = "\u094D"
_NUKTA = "\u093C"

_INDEPENDENT_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ऍ": "e",
    "ॲ": "a",
}

_MATRAS: dict[str, str] = {
    "\u093E": "a",   # ा
    "\u093F": "i",   # ि
    "\u0940": "i",   # ी (natural Hinglish uses i/ee; 'i' reads cleaner in ki/teri/meri/nahin)
    "\u0941": "u",   # ु
    "\u0942": "oo",  # ू
    "\u0943": "ri",  # ृ
    "\u0945": "e",   # ॅ
    "\u0946": "e",   # ॆ
    "\u0947": "e",   # े
    "\u0948": "ai",  # ै
    "\u0949": "o",   # ॉ
    "\u094A": "o",   # ॊ
    "\u094B": "o",   # ो
    "\u094C": "au",  # ौ
}

_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "ऩ": "n",
    "प": "p",
    "फ": "f",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ऱ": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    # Precomposed nukta consonants
    "क़": "k",
    "ख़": "kh",
    "ग़": "g",
    "ज़": "z",
    "ड़": "d",
    "ढ़": "dh",
    "फ़": "f",
    "य़": "y",
}

_NUKTA_OVERRIDES: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "ज": "z",
    "ड": "d",
    "ढ": "dh",
    "फ": "f",
    "य": "y",
}

# Common ligatures when joined by virama
_CONJUNCT_PAIRS: dict[tuple[str, str], str] = {
    ("क", "ष"): "ksh",
    ("ज", "ञ"): "gy",
    ("श", "र"): "shr",
}

_LABIALS = frozenset({"प", "फ", "फ़", "ब", "भ", "म"})
_FINAL_KEEP_AFTER_VIRAMA = frozenset({"य", "र", "ल", "व"})
_DIGITS = str.maketrans("०१२३४५६७८९।॥", "0123456789. ")


def has_devanagari(text: str) -> bool:
    """Return True if `text` contains any Devanagari character (U+0900–U+097F)."""
    return bool(_DEVANAGARI_RE.search(text))


def strip_diacritics(text: str) -> str:
    """Remove Latin diacritics (e.g. ā -> a, ī -> i) while preserving ASCII text."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _transliterate_word(word: str) -> str:
    """Convert a single Devanagari word to natural Hinglish with Hindi schwa deletion."""
    # Parse into structured units:
    # (raw_char, consonant_str, vowel_str | None, explicit_vowel, nasal_char, is_consonant)
    units: list[list] = []
    i = 0
    n = len(word)

    while i < n:
        ch = word[i]

        if ch in _INDEPENDENT_VOWELS:
            vowel = _INDEPENDENT_VOWELS[ch]
            i += 1
            nasal = ""
            while i < n and word[i] in ("ं", "ँ", "ः"):
                nasal = word[i]
                i += 1
            units.append([ch, "", vowel, True, nasal, False])
            continue

        if ch in _CONSONANTS:
            raw_c = ch
            cons = _CONSONANTS[ch]
            i += 1

            # Optional nukta modifier
            if i < n and word[i] == _NUKTA:
                cons = _NUKTA_OVERRIDES.get(raw_c, cons)
                i += 1

            # Special 2-consonant conjuncts (क्ष, ज्ञ, श्र)
            if (
                i + 1 < n
                and word[i] == _VIRAMA
                and (raw_c, word[i + 1]) in _CONJUNCT_PAIRS
            ):
                cons = _CONJUNCT_PAIRS[(raw_c, word[i + 1])]
                raw_c = word[i + 1]
                i += 2
                if i < n and word[i] == _NUKTA:
                    i += 1

            # Check virama / explicit matra / inherent schwa
            vowel: str | None = "a"
            explicit = False
            if i < n and word[i] == _VIRAMA:
                vowel = None
                explicit = True
                i += 1
            elif i < n and word[i] in _MATRAS:
                vowel = _MATRAS[word[i]]
                explicit = True
                i += 1

            nasal = ""
            while i < n and word[i] in ("ं", "ँ", "ः"):
                nasal = word[i]
                i += 1

            units.append([raw_c, cons, vowel, explicit, nasal, True])
            continue

        # Digits or punctuation inside Devanagari range
        translated = ch.translate(_DIGITS)
        if translated.strip():
            units.append([ch, translated, None, True, "", False])
        i += 1

    if not units:
        return ""

    m = len(units)

    # Rule 1: Word-final schwa deletion (for multi-unit words)
    if m >= 2:
        last = units[-1]
        prev = units[-2]
        is_inherent_schwa = last[5] and not last[3] and last[2] == "a" and not last[4]
        prev_has_virama = prev[5] and prev[2] is None
        keep_cluster_a = prev_has_virama and last[0] in _FINAL_KEEP_AFTER_VIRAMA
        if is_inherent_schwa and not keep_cluster_a:
            last[2] = None

    # Rule 2: Word-medial schwa deletion (VC_CV rule: e.g. कितना -> kitna, चाहता -> chahta)
    # Delete inherent schwa at index k when preceded by a voiced syllable and followed
    # by a consonant with an explicit vowel (not a deleted final schwa or conjunct).
    for k in range(1, m - 1):
        cur = units[k]
        prev = units[k - 1]
        nxt = units[k + 1]

        cur_inherent = cur[5] and not cur[3] and cur[2] == "a" and not cur[4]
        if not cur_inherent:
            continue

        prev_has_vowel = prev[2] is not None
        nxt_has_explicit_vowel = nxt[5] and nxt[3] and nxt[2] is not None

        if prev_has_vowel and nxt_has_explicit_vowel:
            cur[2] = None

    # Assemble ASCII Hinglish string
    out: list[str] = []
    for k, unit in enumerate(units):
        raw_c, cons, vowel, _, nasal, _ = unit
        if cons:
            out.append(cons)
        if vowel:
            # Independent ई after another vowel reads more naturally as 'i' (कोई -> koi, भाई -> bhai)
            if raw_c == "ई" and k > 0 and units[k - 1][2] is not None:
                out.append("i")
            else:
                out.append(vowel)
        if nasal == "ं":
            next_raw = units[k + 1][0] if k + 1 < m else ""
            out.append("m" if next_raw in _LABIALS else "n")
        elif nasal == "ँ":
            out.append("n")
        elif nasal == "ः":
            out.append("h")

    return "".join(out)


def devanagari_to_hinglish(text: str) -> str:
    """Transliterate any Devanagari spans in `text` to clean ASCII Hinglish."""
    if not text:
        return text
    if not has_devanagari(text):
        return strip_diacritics(text)

    converted = _DEVANAGARI_WORD_RE.sub(lambda m: _transliterate_word(m.group(0)), text)
    converted = converted.translate(_DIGITS)
    converted = strip_diacritics(converted)
    return re.sub(r" {2,}", " ", converted)


def transliterate_lrc_text(lrc_content: str) -> str:
    """Convert Devanagari lyric text inside an .lrc file to Hinglish, keeping timestamps intact."""
    out_lines: list[str] = []
    for raw_line in lrc_content.splitlines():
        m = _LRC_TAG_RE.match(raw_line)
        if m:
            tags, body = m.group(1), m.group(2)
            if body.strip():
                body_hinglish = devanagari_to_hinglish(body.strip())
                out_lines.append(f"{tags} {body_hinglish}")
            else:
                out_lines.append(tags)
        else:
            out_lines.append(devanagari_to_hinglish(raw_line) if has_devanagari(raw_line) else raw_line)
    return "\n".join(out_lines).rstrip() + "\n"
