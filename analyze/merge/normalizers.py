import json
import math
import re
import unicodedata
import numpy as np
import pandas as pd

try:
    from .merge_config import (
        COMPANY_SUFFIX_PATTERN,
        ESRB_MAP,
        LITERAL_NULL_VALUES,
        MAX_TAG_LENGTH,
        MAX_VALID_YEAR,
        MIN_VALID_YEAR,
        MODE_CANONICAL_ORDER,
        MODE_MAPPINGS,
        PLATFORM_FAMILY_ORDER,
        RAWG_FAMILY_MAP,
        ROMAN_NUMERAL_MAP,
        SERIES_TITLE_PATTERN,
        SINGLE_SOURCE_MAX_SCORE,
        SOCIAL_DOMAINS,
        STEAM_NOISE_CATEGORIES,
        TAG_SYNONYMS,
    )
except ImportError:
    from merge_config import (
        COMPANY_SUFFIX_PATTERN,
        ESRB_MAP,
        LITERAL_NULL_VALUES,
        MAX_TAG_LENGTH,
        MAX_VALID_YEAR,
        MIN_VALID_YEAR,
        MODE_CANONICAL_ORDER,
        MODE_MAPPINGS,
        PLATFORM_FAMILY_ORDER,
        RAWG_FAMILY_MAP,
        ROMAN_NUMERAL_MAP,
        SERIES_TITLE_PATTERN,
        SINGLE_SOURCE_MAX_SCORE,
        SOCIAL_DOMAINS,
        STEAM_NOISE_CATEGORIES,
        TAG_SYNONYMS,
    )


def is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip().lower() in LITERAL_NULL_VALUES
    return False


def clean_text(value: object) -> str | None:
    if is_missing(value):
        return None
    text = str(value).strip()
    return text if text else None


def to_int_or_none(value: object) -> int | None:
    if is_missing(value):
        return None
    try:
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            return None
        return int(round(numeric))
    except (TypeError, ValueError):
        return None


def to_float_or_none(value: object) -> float | None:
    if is_missing(value):
        return None
    try:
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            return None
        return numeric
    except (TypeError, ValueError):
        return None


def build_match_key(title: str) -> str:
    normalized = unicodedata.normalize("NFKD", title)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    lowered = ascii_text.lower().replace("&", " and ")
    alnum_only = re.sub(r"[^a-z0-9\s]", " ", lowered)
    tokens = [ROMAN_NUMERAL_MAP.get(token, token) for token in alnum_only.split()]
    return "".join(tokens)


def slugify_title(title: str) -> str:
    normalized = unicodedata.normalize("NFKD", title)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    lowered = ascii_text.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug or "untitled-game"


def parse_release_date(value: object) -> tuple[str | None, int | None, str | None]:
    text = clean_text(value)
    if text is None:
        return None, None, None
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", text)
        if not year_match:
            return None, None, None
        year = int(year_match.group(1))
        if year < MIN_VALID_YEAR or year > MAX_VALID_YEAR:
            return None, None, None
        return None, year, f"{(year // 10) * 10}s"
    year = int(parsed.year)
    if year < MIN_VALID_YEAR or year > MAX_VALID_YEAR:
        return None, None, None
    return parsed.strftime("%Y-%m-%d"), year, f"{(year // 10) * 10}s"


def split_delimited_list(value: object, delimiter: str) -> list[str]:
    text = clean_text(value)
    if text is None:
        return []
    items = []
    seen = set()
    for part in text.split(delimiter):
        item = part.strip()
        if not item or item.lower() in LITERAL_NULL_VALUES:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            items.append(item)
    return items


def split_steam_companies(value: object) -> list[str]:
    text = clean_text(value)
    if text is None:
        return []
    protected = COMPANY_SUFFIX_PATTERN.sub("__COMMA__ ", text)
    items = []
    seen = set()
    for part in protected.split(","):
        restored = part.replace("__COMMA__", ",").replace("|", "/").strip()
        if not restored:
            continue
        key = restored.lower()
        if key not in seen:
            seen.add(key)
            items.append(restored)
    return items


def normalize_tokens(
    tokens: list[str],
    exclude_noise: bool = False,
    allowed_lowercase: set[str] | None = None,
) -> list[str]:
    result = []
    seen = set()
    for token in tokens:
        cleaned = token.strip()
        lowered = cleaned.lower()
        if not lowered or lowered in LITERAL_NULL_VALUES:
            continue
        if len(cleaned) > MAX_TAG_LENGTH:
            continue
        if exclude_noise and lowered in STEAM_NOISE_CATEGORIES:
            continue
        if allowed_lowercase is not None and lowered not in allowed_lowercase:
            continue
        canonical = TAG_SYNONYMS.get(lowered, cleaned)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            result.append(canonical)
    return result


def extract_game_modes(raw_tokens: list[str]) -> list[str]:
    detected = set()
    for token in raw_tokens:
        mapped = MODE_MAPPINGS.get(token.strip().lower())
        if mapped:
            detected.update(mapped)
    return [mode for mode in MODE_CANONICAL_ORDER if mode in detected]


def join_pipe(items: list[str]) -> str | None:
    if not items:
        return None
    deduped = []
    seen = set()
    for item in items:
        cleaned = item.replace("|", "/").strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned)
    return "|".join(deduped) if deduped else None


def merge_pipe_strings(
    first: str | None,
    second: str | None,
    ordered_canonical: list[str] | None = None,
) -> str | None:
    combined = split_delimited_list(first, "|") + split_delimited_list(second, "|")
    if not combined:
        return None
    if ordered_canonical is not None:
        present = {item.lower() for item in combined}
        ordered = [item for item in ordered_canonical if item.lower() in present]
        return "|".join(ordered) if ordered else None
    return join_pipe(combined)


def normalize_steam_platforms(
    windows: object,
    mac: object,
    linux: object,
) -> tuple[str | None, str | None]:
    platforms = []
    families = []
    if not is_missing(windows) and bool(windows):
        platforms.append("PC")
        families.append("PC")
    if not is_missing(mac) and bool(mac):
        platforms.append("macOS")
        families.append("Apple")
    if not is_missing(linux) and bool(linux):
        platforms.append("Linux")
        families.append("Linux")
    return join_pipe(platforms), join_pipe(families)


def normalize_rawg_platforms(
    raw_platforms: object,
    raw_parent_platforms: object,
) -> tuple[str | None, str | None]:
    platforms = split_delimited_list(raw_platforms, "|")
    raw_families = split_delimited_list(raw_parent_platforms, "|")
    mapped_families = set()
    for family in raw_families:
        mapped_families.add(RAWG_FAMILY_MAP.get(family.lower(), "Other"))
    ordered_families = [fam for fam in PLATFORM_FAMILY_ORDER if fam in mapped_families]
    return join_pipe(platforms), join_pipe(ordered_families)


def parse_rawg_esrb(value: object) -> str:
    text = clean_text(value)
    if text is None:
        return "Unrated"
    try:
        payload = json.loads(text)
        name = str(payload.get("name", "")).strip().lower()
        return ESRB_MAP.get(name, "Unrated")
    except (json.JSONDecodeError, TypeError, AttributeError):
        return "Unrated"


def map_steam_age(required_age: int | None) -> str:
    if required_age is None or required_age <= 0:
        return "Unrated"
    if required_age >= 18:
        return "Adults Only 18+"
    if required_age >= 16:
        return "Mature 17+"
    if required_age >= 12:
        return "Teen"
    if required_age >= 8:
        return "Everyone 10+"
    return "Everyone"


def detect_series_info(title: str, series_count_raw: object = None) -> tuple[bool, int | None]:
    count = to_int_or_none(series_count_raw)
    if count is not None and count > 0:
        return True, count
    if SERIES_TITLE_PATTERN.search(title):
        return True, None
    return False, None


def choose_better_website(primary: str | None, fallback: str | None) -> str | None:
    if primary is None:
        return fallback
    if fallback is None:
        return primary
    primary_is_social = any(domain in primary.lower() for domain in SOCIAL_DOMAINS)
    fallback_is_social = any(domain in fallback.lower() for domain in SOCIAL_DOMAINS)
    if primary_is_social and not fallback_is_social:
        return fallback
    return primary


def parse_estimated_owners_midpoint(value: object) -> float:
    text = clean_text(value)
    if text is None or "-" not in text:
        return 0.0
    parts = text.split("-", maxsplit=1)
    try:
        low = float(parts[0].strip())
        high = float(parts[1].strip())
        return max(0.0, (low + high) / 2.0)
    except ValueError:
        return 0.0


def compute_steam_raw_popularity(
    positive: int,
    negative: int,
    owners_text: object,
    peak_ccu: int,
) -> float:
    reviews_signal = math.log1p(max(0, positive + negative))
    owners_signal = math.log1p(parse_estimated_owners_midpoint(owners_text))
    ccu_signal = math.log1p(max(0, peak_ccu))
    return 0.55 * reviews_signal + 0.30 * owners_signal + 0.15 * ccu_signal


def compute_rawg_raw_popularity(added: float | None, ratings_count: float | None) -> float:
    added_signal = math.log1p(max(0.0, added or 0.0))
    ratings_signal = math.log1p(max(0.0, ratings_count or 0.0))
    return 0.65 * added_signal + 0.35 * ratings_signal


def normalize_popularity_scores(raw_scores: list[float]) -> list[float]:
    if not raw_scores:
        return []
    arr = np.asarray(raw_scores, dtype=np.float64)
    positive = arr[arr > 0]
    if positive.size == 0:
        return [0.0 for _ in raw_scores]
    max_val = float(np.max(positive))
    if max_val <= 0.0:
        return [0.0 for _ in raw_scores]
    scaled = np.clip((arr / max_val) * SINGLE_SOURCE_MAX_SCORE, 0.0, SINGLE_SOURCE_MAX_SCORE)
    return [round(float(val), 2) for val in scaled]