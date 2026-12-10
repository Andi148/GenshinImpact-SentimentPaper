"""Stage 2: Six-step NLP text preprocessing for Genshin Impact 7.3 ABSA."""

from __future__ import annotations

import argparse
import html
import itertools
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import nltk
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.tokenize import word_tokenize

from config import (
    DEFAULT_MIN_WORDS,
    DEFAULT_STEMMER,
    PREPROCESSED_COMMENTS_PATH,
    RAW_COMMENTS_PATH,
    SCRAPE_STATS_PATH,
)
from slang_dict import (
    NEGATION_WORDS,
    REDEEM_CODE_TOKEN_PATTERN,
    REDEEM_SPAM_PHRASE_PATTERN,
    REDEEM_SPAM_STRICT_PATTERN,
    SLANG_DICTIONARY,
    VALID_DOUBLE_LETTER_WORDS,
)

# Precompiled regexes for Step 1 (Cleaning)
_URL_RE = re.compile(r"https?://\S+|www\.\S+|youtu\.be/\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@[A-Za-z0-9_.\-]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CURLY_APOSTROPHE_RE = re.compile(r"[’‘`´]")
_INTRA_WORD_APOSTROPHE_RE = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z])")
_HYPHEN_OR_SLASH_RE = re.compile(r"(?<=[A-Za-z0-9])[-/](?=[A-Za-z0-9])")
_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_STANDALONE_NUMBER_RE = re.compile(r"\b\d+\b")
_NON_ALPHANUM_SPACE_RE = re.compile(r"[^A-Za-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Precompiled regex for Step 4 (Elongation & Slang)
_ELONGATED_RUN_RE = re.compile(r"([a-z])\1{2,}")
_SLANG_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(SLANG_DICTIONARY, key=len, reverse=True)) + r")\b"
)

# Invalid word-ending double letters (rare/non-existent in standard English except specific words)
_INVALID_FINAL_DOUBLES = set("acdefghijkmnpqruvwxy")


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora and tokenizers if not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


@lru_cache(maxsize=16384)
def _is_valid_english_word(word: str) -> bool:
    """Check whether a token exists in curated double-letter list or WordNet."""
    if word in VALID_DOUBLE_LETTER_WORDS or word in SLANG_DICTIONARY or word in NEGATION_WORDS:
        return True
    try:
        return bool(wordnet.synsets(word) or wordnet.morphy(word))
    except LookupError:
        return False


def is_livestream_spam(raw_text: str) -> bool:
    """Detect redeem-code spam or bot-like giveaway comments typical of game livestreams."""
    if not isinstance(raw_text, str):
        return False
    if REDEEM_CODE_TOKEN_PATTERN.search(raw_text):
        return True
    if REDEEM_SPAM_STRICT_PATTERN.search(raw_text):
        return True
    if REDEEM_SPAM_PHRASE_PATTERN.search(raw_text) and len(raw_text.split()) <= 12:
        return True
    return False


def clean_text(text: str) -> str:
    """Step 1: Remove URLs, mentions, HTML tags, emojis, standalone numbers, punctuation, extra spaces."""
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = _CURLY_APOSTROPHE_RE.sub("'", cleaned)
    cleaned = _INTRA_WORD_APOSTROPHE_RE.sub("", cleaned)
    cleaned = _HYPHEN_OR_SLASH_RE.sub(" ", cleaned)
    cleaned = _TIMESTAMP_RE.sub(" ", cleaned)
    cleaned = _STANDALONE_NUMBER_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHANUM_SPACE_RE.sub(" ", cleaned)
    cleaned = _STANDALONE_NUMBER_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def case_fold(text: str) -> str:
    """Step 3: Convert text to lowercase."""
    return text.lower() if isinstance(text, str) else ""


@lru_cache(maxsize=16384)
def _normalize_elongated_token(token: str) -> str:
    """Collapse repeated characters (e.g. 'soooo' -> 'so', 'coooool' -> 'cool')."""
    matches = list(_ELONGATED_RUN_RE.finditer(token))
    if not matches:
        return token

    # Fast check if collapsing all 3+ runs to 1 directly yields a slang or negation word
    single_collapsed = _ELONGATED_RUN_RE.sub(r"\1", token)
    if single_collapsed in SLANG_DICTIONARY or single_collapsed in NEGATION_WORDS:
        return single_collapsed

    double_collapsed = _ELONGATED_RUN_RE.sub(r"\1\1", token)
    if double_collapsed in VALID_DOUBLE_LETTER_WORDS:
        return double_collapsed

    # Limit combinatorial search if a spammy token has unusually many elongated groups
    if len(matches) > 4:
        return single_collapsed

    segments: list[str] = []
    choices: list[tuple[str, str]] = []
    last_end = 0
    for match in matches:
        segments.append(token[last_end : match.start()])
        ch = match.group(1)
        # Prefer 2 chars for internal runs if valid, but check 1 char first for invalid final doubles
        if match.end() == len(token) and ch in _INVALID_FINAL_DOUBLES:
            choices.append((ch, ch * 2))
        else:
            choices.append((ch * 2, ch))
        last_end = match.end()
    tail = token[last_end:]

    candidates: list[str] = []
    for combo in itertools.product(*choices):
        parts = [seg + rep for seg, rep in zip(segments, combo)]
        parts.append(tail)
        candidates.append("".join(parts))

    # Avoid false positives on ending 'oo' like 'soo', 'noo' (WordNet contains obscure 'loo'/'soo')
    for candidate in candidates:
        if len(candidate) >= 3 and candidate.endswith("oo") and candidate not in {
            "too",
            "zoo",
            "boo",
            "moo",
            "shoo",
            "tattoo",
        }:
            continue
        if _is_valid_english_word(candidate):
            return candidate

    return single_collapsed


def normalize_text(text: str) -> str:
    """Step 4: Normalize elongated words and expand slang/abbreviations."""
    if not isinstance(text, str) or not text:
        return ""

    elongation_fixed = " ".join(
        _normalize_elongated_token(tok) for tok in text.split()
    )
    normalized = _SLANG_PATTERN.sub(
        lambda m: SLANG_DICTIONARY[m.group(0)], elongation_fixed
    )
    return _MULTI_SPACE_RE.sub(" ", normalized).strip()


def build_absa_stopwords() -> set[str]:
    """Step 5 helper: Load NLTK English stopwords while keeping negation words."""
    english_stops = set(stopwords.words("english"))
    return english_stops - NEGATION_WORDS


def remove_stopwords(text: str, stop_words: set[str]) -> str:
    """Step 5: Remove stopwords except negation words critical to ABSA polarity."""
    if not isinstance(text, str) or not text:
        return ""
    filtered = [tok for tok in text.split() if tok not in stop_words]
    return " ".join(filtered)


def build_stemmer(stemmer_name: str):
    """Instantiate the requested NLTK stemmer."""
    if stemmer_name == "porter":
        return PorterStemmer()
    return SnowballStemmer("english")


def tokenize_and_stem(text: str, stemmer: Any) -> tuple[list[str], str]:
    """Step 6: Tokenize using NLTK word_tokenize and stem each token."""
    if not isinstance(text, str) or not text:
        return [], ""
    tokens = word_tokenize(text)
    stemmed = [stemmer.stem(tok) for tok in tokens if tok.strip()]
    return stemmed, " ".join(stemmed)


def run_preprocessing_pipeline(
    input_path: Path = RAW_COMMENTS_PATH,
    output_path: Path = PREPROCESSED_COMMENTS_PATH,
    scrape_stats_path: Path = SCRAPE_STATS_PATH,
    min_words: int = DEFAULT_MIN_WORDS,
    stemmer_name: str = DEFAULT_STEMMER,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full 6-stage preprocessing pipeline and persist preprocessed CSV."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan: {input_path}. Jalankan scrape_comments.py terlebih dahulu."
        )

    ensure_nltk_resources()
    stop_words = build_absa_stopwords()
    stemmer = build_stemmer(stemmer_name)

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    total_after_lang_filter = len(df)
    raw_per_video = (
        df["source_video"].fillna("unknown").astype(str).value_counts().to_dict()
        if "source_video" in df.columns
        else {}
    )

    # Read initial scrape count (before language filter) if available from Stage 1
    total_initial_scraped = total_after_lang_filter
    if scrape_stats_path.exists():
        try:
            scrape_meta = json.loads(scrape_stats_path.read_text(encoding="utf-8"))
            total_initial_scraped = int(
                scrape_meta.get("total_scraped_raw", total_after_lang_filter)
            )
        except (OSError, ValueError, TypeError):
            total_initial_scraped = total_after_lang_filter

    # Preserve raw text for comparison or Transformer-based modeling
    df["raw_text"] = df["text"].fillna("").astype(str)

    # Drop initial NaN / empty comments before cleaning
    non_empty_mask = df["raw_text"].str.strip().ne("")
    removed_empty_raw = int((~non_empty_mask).sum())
    df = df[non_empty_mask].copy()

    # Step 1: Cleaning data & livestream noise filtering
    spam_mask = df["raw_text"].apply(is_livestream_spam)
    removed_redeem_spam = int(spam_mask.sum())
    df = df[~spam_mask].copy()

    df["cleaned_text"] = df["raw_text"].apply(clean_text)

    short_or_empty_mask = df["cleaned_text"].str.split().str.len().fillna(0) < min_words
    removed_short_clean = int(short_or_empty_mask.sum())
    df = df[~short_or_empty_mask].copy()

    # Step 2: Deduplication (remove empty & exact duplicates on cleaned_text)
    df = df[df["cleaned_text"].str.strip().ne("")].copy()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["cleaned_text"], keep="first").copy()
    removed_duplicates = before_dedup - len(df)

    # Step 3: Case folding
    df["folded_text"] = df["cleaned_text"].apply(case_fold)

    # Step 4: Word normalization (elongated characters + slang dictionary)
    df["normalized_text"] = df["folded_text"].apply(normalize_text)

    # Step 5: Stopword removal (preserving negations)
    df["no_stopword_text"] = df["normalized_text"].apply(
        lambda txt: remove_stopwords(txt, stop_words)
    )

    # Step 6: Tokenization & Stemming
    tok_stem_results = df["no_stopword_text"].apply(
        lambda txt: tokenize_and_stem(txt, stemmer)
    )
    df["tokens_list"] = tok_stem_results.apply(lambda res: res[0])
    df["final_text"] = tok_stem_results.apply(lambda res: res[1])

    # Remove rows whose text became empty after stopword removal
    empty_final_mask = df["final_text"].str.strip().eq("")
    removed_empty_after_stopwords = int(empty_final_mask.sum())
    df = df[~empty_final_mask].copy()

    # Serialize tokens list cleanly for CSV storage
    df["tokens"] = df["tokens_list"].apply(lambda toks: json.dumps(toks, ensure_ascii=False))

    ordered_columns = [
        "comment_id",
        "raw_text",
        "cleaned_text",
        "normalized_text",
        "tokens",
        "final_text",
    ]
    optional_meta_cols = [
        col
        for col in ["source_video", "video_id", "author", "time", "likes", "is_reply"]
        if col in df.columns
    ]
    out_df = df[ordered_columns + optional_meta_cols].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    avg_raw_words = float(out_df["raw_text"].str.split().str.len().mean()) if len(out_df) else 0.0
    avg_final_tokens = float(df["tokens_list"].str.len().mean()) if len(out_df) else 0.0

    vocab_before_stemming = len(
        {tok for txt in df["no_stopword_text"] for tok in word_tokenize(txt) if tok.strip()}
    )
    vocab_after_stemming = len(
        {tok for toks in df["tokens_list"] for tok in toks}
    )

    final_per_video = (
        out_df["source_video"].fillna("unknown").astype(str).value_counts().to_dict()
        if "source_video" in out_df.columns
        else {}
    )

    stats = {
        "total_initial_scraped": total_initial_scraped,
        "total_after_language_filter": total_after_lang_filter,
        "raw_per_video": raw_per_video,
        "final_per_video": final_per_video,
        "removed_empty_raw": removed_empty_raw,
        "removed_redeem_spam": removed_redeem_spam,
        "removed_short_comments": removed_short_clean,
        "total_after_cleaning": before_dedup,
        "removed_exact_duplicates": removed_duplicates,
        "total_after_deduplication": before_dedup - removed_duplicates,
        "removed_empty_after_stopwords": removed_empty_after_stopwords,
        "total_final": len(out_df),
        "min_words_threshold": min_words,
        "stemmer": stemmer_name,
        "avg_raw_words": round(avg_raw_words, 2),
        "avg_final_tokens": round(avg_final_tokens, 2),
        "vocab_before_stemming": vocab_before_stemming,
        "vocab_after_stemming": vocab_after_stemming,
        "output_path": str(output_path),
    }
    return out_df, stats


def print_preprocessing_report(df: pd.DataFrame, stats: dict[str, Any], n_examples: int = 5) -> None:
    """Print methodology-ready preprocessing statistics and before/after examples."""
    print("\n" + "=" * 72)
    print("RINGKASAN STATISTIK TAHAP 2: TEXT PREPROCESSING (ABSA)")
    print("=" * 72)
    print(f"Jumlah data awal (total scraping)      : {stats['total_initial_scraped']:,}")
    print(f"Jumlah setelah filter bahasa (Inggris) : {stats['total_after_language_filter']:,}")
    print("-" * 72)
    print("Rincian pembersihan & deduplikasi:")
    print(f"  - Dihapus (kosong/NaN awal)          : {stats['removed_empty_raw']:,}")
    print(f"  - Dihapus (spam redeem code)         : {stats['removed_redeem_spam']:,}")
    print(
        f"  - Dihapus (terlalu pendek < {stats['min_words_threshold']} kata)  : "
        f"{stats['removed_short_comments']:,}"
    )
    print(f"  - Dihapus (duplikat persis)          : {stats['removed_exact_duplicates']:,}")
    print(f"  - Dihapus (kosong pasca-stopword)    : {stats['removed_empty_after_stopwords']:,}")
    print("-" * 72)
    print(f"Jumlah setelah cleaning                : {stats['total_after_cleaning']:,}")
    print(f"Jumlah setelah deduplikasi             : {stats['total_after_deduplication']:,}")
    print(f"Jumlah data akhir (setelah clean+dedup): {stats['total_final']:,}")
    print(f"Stemmer digunakan                      : {stats['stemmer'].title()}Stemmer")
    print(f"Rata-rata panjang kata (raw -> final)  : {stats['avg_raw_words']} -> {stats['avg_final_tokens']} token")
    print(f"Vocabulary size (sebelum -> sesudah)   : {stats['vocab_before_stemming']:,} -> {stats['vocab_after_stemming']:,} kata unik")
    print(f"File output                            : {stats['output_path']}")
    print("=" * 72)

    sample_count = min(n_examples, len(df))
    if sample_count == 0:
        print("\nTidak ada sampel data untuk ditampilkan.")
        return

    print(f"\n{sample_count} CONTOH PERBANDINGAN TEKS SEBELUM & SESUDAH PREPROCESSING:")
    print("-" * 72)
    # Pick diverse examples deterministically if dataset is large enough
    samples = df.sample(n=sample_count, random_state=42) if len(df) >= sample_count else df
    for idx, (_, row) in enumerate(samples.iterrows(), start=1):
        print(f"[Contoh {idx}] (comment_id={row['comment_id']})")
        print(f"  1. raw_text       : {row['raw_text']}")
        print(f"  2. cleaned_text   : {row['cleaned_text']}")
        print(f"  3. normalized_text: {row['normalized_text']}")
        print(f"  4. tokens         : {row['tokens']}")
        print(f"  5. final_text     : {row['final_text']}")
        print("-" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess scraped Genshin Impact 7.3 YouTube comments for ABSA."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_COMMENTS_PATH,
        help="Path file CSV mentah hasil scraping.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PREPROCESSED_COMMENTS_PATH,
        help="Path file CSV output hasil preprocessing.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=DEFAULT_MIN_WORDS,
        help="Minimum jumlah kata setelah cleaning (default: 3).",
    )
    parser.add_argument(
        "--stemmer",
        choices=["snowball", "porter"],
        default=DEFAULT_STEMMER,
        help="Pilihan algoritma stemming NLTK ('snowball' atau 'porter').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, stats = run_preprocessing_pipeline(
        input_path=args.input,
        output_path=args.output,
        min_words=args.min_words,
        stemmer_name=args.stemmer,
    )
    print_preprocessing_report(df, stats, n_examples=5)


if __name__ == "__main__":
    main()
