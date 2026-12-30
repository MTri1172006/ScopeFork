"""Prompt templates, frozen U-parser (head noun + intrinsic attributes), and excl_diag variants."""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

from PIL import Image


# Frozen positional / comparative / superlative patterns stripped when building U from R
_POSITIONAL_PHRASES = [
    r"\b(?:first|second|third|fourth|fifth|last|one|guy|man|woman|person)?\s*from (?:the )?(?:far )?(?:left|right|top|bottom)(?: side| edge| corner)?\b",
    r"\bon the (?:far )?(?:left|right|top|bottom|upper|lower)(?: side| corner| half| edge)?\b",
    r"\bat the (?:very )?(?:left|right|top|bottom|front|back|center|middle)\b",
    r"\bin the (?:far )?(?:left|right|top|bottom|upper|lower|front|back|center|middle|background|foreground)\b",
    r"\b(?:to the |on the )?(?:left|right|front|back) of\b.*$",
    r"\b(?:next to|beside|behind|in front of|between|closest to|farthest from|furthest from|nearest to|above|below|under|over|near)\b.*$",
]

_SUPERLATIVE_AND_ORDINAL_WORDS = {
    "left", "right", "leftmost", "rightmost", "top", "bottom", "topmost", "bottommost",
    "upper", "lower", "uppermost", "lowermost", "nearest", "closest", "farthest", "furthest",
    "tallest", "shortest", "largest", "smallest", "biggest", "tiniest", "widest", "narrowest",
    "oldest", "youngest", "longest", "highest", "lowest", "frontmost", "rearmost",
    "first", "second", "third", "fourth", "fifth", "last", "middle", "center", "central",
    "front", "back", "far", "near", "other", "another", "side", "corner", "edge", "half",
    "most", "least", "more", "less", "bigger", "smaller", "taller", "shorter", "closer", "farther",
}

_STOPWORDS_NO_NOUN = {
    "the", "a", "an", "of", "on", "in", "at", "to", "from", "by", "with", "that", "who",
    "which", "is", "are", "was", "were", "and", "or", "this", "it", "one", "ones", "it's",
    "his", "her", "their", "my", "our", "very", "just", "only", "all", "both", "each",
}


def extract_unary_query(expr: str) -> str:
    """Frozen deterministic parser: convert referring expression R -> unary U (noun + intrinsic attrs).

    Strips positional clauses, comparatives, ordinals, and superlatives so U is answerable
    purely from the zoomed candidate crop C. Returns `""` when no clean non-relational
    head noun remains (callers MUST skip the unary gate when `U == ""` and log skip rate!).
    """
    cleaned = expr.strip().lower()
    for pat in _POSITIONAL_PHRASES:
        cleaned = re.sub(pat, " ", cleaned)
    tokens = re.findall(r"[a-z0-9']+", cleaned)
    kept = [t for t in tokens if t not in _SUPERLATIVE_AND_ORDINAL_WORDS]
    while kept and kept[0] in _STOPWORDS_NO_NOUN:
        kept.pop(0)
    while kept and kept[-1] in _STOPWORDS_NO_NOUN:
        kept.pop()
    # If every remaining token is still a stopword/pronoun, return "" (skip gate)
    content = [t for t in kept if t not in _STOPWORDS_NO_NOUN and not t.isdigit()]
    if not content:
        return ""
    return " ".join(kept)


def is_relational_or_superlative(expr: str) -> bool:
    """Detect whether expression R depends on multi-instance global context."""
    low = expr.lower()
    if any(re.search(p, low) for p in _POSITIONAL_PHRASES):
        return True
    toks = set(re.findall(r"[a-z0-9']+", low))
    return len(toks.intersection(_SUPERLATIVE_AND_ORDINAL_WORDS)) > 0


# ---------------------------------------------------------------------------
# Verifier Question Templates (U vs R, 3 prompt styles, and 3-way excl_diag)
# ---------------------------------------------------------------------------

EXCL_PREFIX_NEUTRAL = ""
EXCL_PREFIX_EXCLUDE = "Judge only the zoomed crop. Ignore anything elsewhere in the full image."
# Exact 12-word length-matched placebo prefix (neutral task reminder, zero negation/exterior mention)
EXCL_PREFIX_PLACEBO = "Read the question carefully and respond accurately with one single word only."


def get_excl_prefix(variant: str) -> str:
    if variant == "neutral":
        return EXCL_PREFIX_NEUTRAL
    if variant == "exclude":
        return EXCL_PREFIX_EXCLUDE
    if variant in ("placebo", "length_matched_placebo"):
        return EXCL_PREFIX_PLACEBO
    raise ValueError(f"Unknown excl_diag prompt variant: {variant}")


def make_unary_text(unary_phrase: str) -> str:
    return f"Is there a '{unary_phrase}' clearly visible in this zoomed image? Answer Yes or No."


def make_expr_text(
    expr: str,
    excl_variant: str = "neutral",
    prompt_style: str = "match",
) -> str:
    prefix = get_excl_prefix(excl_variant)
    if prompt_style == "match":
        core = f"Does the marked candidate crop match the target '{expr}'? Answer Yes or No."
    elif prompt_style == "mloc":
        core = f"Does this zoomed image clearly show the specific '{expr}'? Answer Yes or No."
    elif prompt_style == "swap1":
        # 2x2 factorial: mloc referent ("this zoomed image") + match predicate ("match the target")
        core = f"Does this zoomed image match the target '{expr}'? Answer Yes or No."
    elif prompt_style == "swap2":
        # 2x2 factorial: match referent ("the marked candidate crop") + mloc predicate ("clearly show the specific")
        core = f"Does the marked candidate crop clearly show the specific '{expr}'? Answer Yes or No."
    elif prompt_style == "unary":
        core = f"Is there a {expr} clearly visible in this image? Answer Yes or No."
    else:
        raise ValueError(f"Unknown prompt_style: {prompt_style}")
    return f"{prefix}\n{core}" if prefix else core


# ---------------------------------------------------------------------------
# Multimodal Sequence Builders (Canonical Reference: dual_GF = [S, G, C, R])
# ---------------------------------------------------------------------------

def build_crop_U_parts(crop_img: Image.Image, unary_phrase: str) -> List[Tuple[str, object]]:
    """[S, C, U]"""
    return [
        ("text", "Zoomed candidate region:"),
        ("img", crop_img),
        ("text", make_unary_text(unary_phrase)),
    ]


def build_crop_R_parts(
    crop_img: Image.Image,
    expr: str,
    excl_variant: str = "neutral",
    prompt_style: str = "match",
) -> List[Tuple[str, object]]:
    """[S, C, R]"""
    return [
        ("text", "Zoomed candidate region:"),
        ("img", crop_img),
        ("text", make_expr_text(expr, excl_variant=excl_variant, prompt_style=prompt_style)),
    ]


def build_dual_CF_parts(
    crop_img: Image.Image,
    global_boxed_img: Image.Image,
    expr: str,
    excl_variant: str = "neutral",
    prompt_style: str = "match",
) -> List[Tuple[str, object]]:
    """[S, C, G, R] — Crop-first causal order (C cannot attend to G)."""
    return [
        ("text", "Zoomed candidate region:"),
        ("img", crop_img),
        ("text", "Full image (red box marks candidate region):"),
        ("img", global_boxed_img),
        ("text", make_expr_text(expr, excl_variant=excl_variant, prompt_style=prompt_style)),
    ]


def build_order_swap_parts(
    global_boxed_img: Image.Image,
    crop_img: Image.Image,
    expr: str,
    excl_variant: str = "neutral",
    prompt_style: str = "match",
) -> List[Tuple[str, object]]:
    """[S, G, C, R] — Global-first canonical HARI-AAG reference order."""
    return [
        ("text", "Full image (red box marks candidate region):"),
        ("img", global_boxed_img),
        ("text", "Zoomed candidate region:"),
        ("img", crop_img),
        ("text", make_expr_text(expr, excl_variant=excl_variant, prompt_style=prompt_style)),
    ]


build_dual_GF_parts = build_order_swap_parts


def build_global_only_parts(
    global_boxed_img: Image.Image,
    expr: str,
    prompt_style: str = "match",
) -> List[Tuple[str, object]]:
    """[S, G, R] — Matched-token global-only baseline."""
    return [
        ("text", "Full image (red box marks candidate region):"),
        ("img", global_boxed_img),
        ("text", make_expr_text(expr, excl_variant="neutral", prompt_style=prompt_style)),
    ]
