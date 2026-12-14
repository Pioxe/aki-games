from collections import defaultdict
from pathlib import Path
import pandas as pd

try:
    from .merge_config import (
        MERGED_COLUMNS,
        MERGED_DUAL_SOURCE_BONUS,
        MERGED_PRIMARY_POPULARITY_WEIGHT,
        MERGED_SECONDARY_POPULARITY_WEIGHT,
        MIN_UNIQUE_KEY_LENGTH,
        MODE_CANONICAL_ORDER,
        PLATFORM_FAMILY_ORDER,
        PORT_YEAR_TOLERANCE,
    )
    from .normalizers import (
        choose_better_website,
        merge_pipe_strings,
        slugify_title,
    )
except ImportError:
    from merge_config import (
        MERGED_COLUMNS,
        MERGED_DUAL_SOURCE_BONUS,
        MERGED_PRIMARY_POPULARITY_WEIGHT,
        MERGED_SECONDARY_POPULARITY_WEIGHT,
        MIN_UNIQUE_KEY_LENGTH,
        MODE_CANONICAL_ORDER,
        PLATFORM_FAMILY_ORDER,
        PORT_YEAR_TOLERANCE,
    )
    from normalizers import (
        choose_better_website,
        merge_pipe_strings,
        slugify_title,
    )


def _years_compatible(year_a: int | None, year_b: int | None) -> bool:
    if year_a is None or year_b is None:
        return True
    return abs(year_a - year_b) <= PORT_YEAR_TOLERANCE


def _pick_earlier_date(
    rawg_rec: dict[str, object],
    steam_rec: dict[str, object],
) -> tuple[str | None, int | None, str | None]:
    r_date, r_year, r_decade = rawg_rec["release_date"], rawg_rec["release_year"], rawg_rec["release_decade"]
    s_date, s_year, s_decade = steam_rec["release_date"], steam_rec["release_year"], steam_rec["release_decade"]

    if r_year is not None and s_year is not None:
        if r_year < s_year:
            return r_date, r_year, r_decade
        if s_year < r_year:
            return s_date, s_year, s_decade
        if r_date is not None and s_date is not None:
            return (r_date, r_year, r_decade) if r_date <= s_date else (s_date, s_year, s_decade)
        return (r_date or s_date), r_year, r_decade

    if r_year is not None:
        return r_date, r_year, r_decade
    if s_year is not None:
        return s_date, s_year, s_decade
    return (r_date or s_date), None, None


def _pick_longer_description(desc_a: str | None, desc_b: str | None) -> str | None:
    if desc_a is None:
        return desc_b
    if desc_b is None:
        return desc_a
    return desc_a if len(desc_a) >= len(desc_b) else desc_b


def _combine_user_ratings(
    rawg_rec: dict[str, object],
    steam_rec: dict[str, object],
) -> float | None:
    r_rating = rawg_rec["user_rating"]
    s_rating = steam_rec["user_rating"]
    if r_rating is not None and s_rating is not None:
        r_weight = max(1, int(rawg_rec["rating_weight"]))
        s_weight = max(1, int(steam_rec["rating_weight"]))
        weighted = (r_rating * r_weight + s_rating * s_weight) / (r_weight + s_weight)
        return round(weighted, 2)
    return r_rating if r_rating is not None else s_rating


def merge_record_pair(
    rawg_rec: dict[str, object],
    steam_rec: dict[str, object],
) -> dict[str, object]:
    release_date, release_year, release_decade = _pick_earlier_date(rawg_rec, steam_rec)

    series_count = rawg_rec["series_games_count"] or steam_rec["series_games_count"]
    is_series = bool(rawg_rec["is_part_of_series"] or steam_rec["is_part_of_series"])

    metacritic_score = (
        rawg_rec["metacritic_score"]
        if rawg_rec["metacritic_score"] is not None
        else steam_rec["metacritic_score"]
    )
    metacritic_url = rawg_rec["metacritic_url"] or steam_rec["metacritic_url"]

    age_rating = (
        rawg_rec["age_rating"]
        if rawg_rec["age_rating"] != "Unrated"
        else steam_rec["age_rating"]
    )

    is_free = steam_rec["is_free_to_play"]
    if is_free is None:
        is_free = rawg_rec["is_free_to_play"]

    higher_pop = max(rawg_rec["popularity_score"], steam_rec["popularity_score"])
    lower_pop = min(rawg_rec["popularity_score"], steam_rec["popularity_score"])
    blended_pop = (
        MERGED_PRIMARY_POPULARITY_WEIGHT * higher_pop
        + MERGED_SECONDARY_POPULARITY_WEIGHT * lower_pop
        + MERGED_DUAL_SOURCE_BONUS
    )
    combined_popularity = round(min(100.0, blended_pop), 2)

    return {
        "steam_appid": steam_rec["steam_appid"],
        "rawg_id": rawg_rec["rawg_id"],
        "slug": rawg_rec["slug"] or steam_rec["slug"],
        "title": rawg_rec["title"] or steam_rec["title"],
        "release_date": release_date,
        "release_year": release_year,
        "release_decade": release_decade,
        "description": _pick_longer_description(rawg_rec["description"], steam_rec["description"]),
        "cover_url": rawg_rec["cover_url"] or steam_rec["cover_url"],
        "website": choose_better_website(rawg_rec["website"], steam_rec["website"]),
        "platforms": merge_pipe_strings(rawg_rec["platforms"], steam_rec["platforms"]),
        "platform_families": merge_pipe_strings(
            rawg_rec["platform_families"],
            steam_rec["platform_families"],
            ordered_canonical=PLATFORM_FAMILY_ORDER,
        ),
        "genres": merge_pipe_strings(rawg_rec["genres"], steam_rec["genres"]),
        "tags": merge_pipe_strings(rawg_rec["tags"], steam_rec["tags"]),
        "game_modes": merge_pipe_strings(
            rawg_rec["game_modes"],
            steam_rec["game_modes"],
            ordered_canonical=MODE_CANONICAL_ORDER,
        ),
        "developers": merge_pipe_strings(rawg_rec["developers"], steam_rec["developers"]),
        "publishers": merge_pipe_strings(rawg_rec["publishers"], steam_rec["publishers"]),
        "age_rating": age_rating,
        "is_part_of_series": is_series,
        "series_games_count": series_count,
        "metacritic_score": metacritic_score,
        "metacritic_url": metacritic_url,
        "user_rating": _combine_user_ratings(rawg_rec, steam_rec),
        "steam_positive": steam_rec["steam_positive"],
        "steam_negative": steam_rec["steam_negative"],
        "rawg_added": rawg_rec["rawg_added"],
        "playtime_hours": rawg_rec["playtime_hours"],
        "price_usd": steam_rec["price_usd"],
        "is_free_to_play": is_free,
        "popularity_score": combined_popularity,
        "source": "merged",
    }


def match_and_merge_datasets(
    steam_records: list[dict[str, object]],
    rawg_records: list[dict[str, object]],
) -> list[dict[str, object]]:
    steam_by_key: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(steam_records):
        steam_by_key[rec["match_key"]].append(idx)

    matched_steam_indices: set[int] = set()
    matched_rawg_indices: set[int] = set()
    merged_results: list[dict[str, object]] = []

    rawg_ordered_indices = sorted(
        range(len(rawg_records)),
        key=lambda idx: rawg_records[idx]["popularity_score"],
        reverse=True,
    )

    for r_idx in rawg_ordered_indices:
        rawg_rec = rawg_records[r_idx]
        candidates = [
            s_idx
            for s_idx in steam_by_key.get(rawg_rec["match_key"], [])
            if s_idx not in matched_steam_indices
            and _years_compatible(rawg_rec["release_year"], steam_records[s_idx]["release_year"])
        ]
        if not candidates:
            continue

        best_s_idx = min(
            candidates,
            key=lambda s_idx: (
                abs((rawg_rec["release_year"] or 0) - (steam_records[s_idx]["release_year"] or 0))
                if rawg_rec["release_year"] is not None and steam_records[s_idx]["release_year"] is not None
                else 1,
                -steam_records[s_idx]["popularity_score"],
            ),
        )
        matched_rawg_indices.add(r_idx)
        matched_steam_indices.add(best_s_idx)
        merged_results.append(merge_record_pair(rawg_rec, steam_records[best_s_idx]))

    unmatched_rawg_by_key: dict[str, list[int]] = defaultdict(list)
    for r_idx in range(len(rawg_records)):
        if r_idx not in matched_rawg_indices:
            unmatched_rawg_by_key[rawg_records[r_idx]["match_key"]].append(r_idx)

    unmatched_steam_by_key: dict[str, list[int]] = defaultdict(list)
    for s_idx in range(len(steam_records)):
        if s_idx not in matched_steam_indices:
            unmatched_steam_by_key[steam_records[s_idx]["match_key"]].append(s_idx)

    for match_key, r_indices in unmatched_rawg_by_key.items():
        if len(match_key) < MIN_UNIQUE_KEY_LENGTH or len(r_indices) != 1:
            continue
        s_indices = unmatched_steam_by_key.get(match_key, [])
        if len(s_indices) != 1:
            continue
        r_idx = r_indices[0]
        s_idx = s_indices[0]
        matched_rawg_indices.add(r_idx)
        matched_steam_indices.add(s_idx)
        merged_results.append(merge_record_pair(rawg_records[r_idx], steam_records[s_idx]))

    for r_idx, rawg_rec in enumerate(rawg_records):
        if r_idx not in matched_rawg_indices:
            merged_results.append(rawg_rec)

    for s_idx, steam_rec in enumerate(steam_records):
        if s_idx not in matched_steam_indices:
            merged_results.append(steam_rec)

    merged_results.sort(key=lambda item: item["popularity_score"], reverse=True)
    return _assign_unique_identifiers(merged_results)


def _assign_unique_identifiers(records: list[dict[str, object]]) -> list[dict[str, object]]:
    used_slugs: set[str] = set()
    final_records: list[dict[str, object]] = []

    for game_id, rec in enumerate(records, start=1):
        base_slug = rec.get("slug") or slugify_title(rec["title"])
        slug = base_slug
        if slug in used_slugs:
            suffix = rec["steam_appid"] or rec["rawg_id"] or game_id
            slug = f"{base_slug}-{suffix}"
            if slug in used_slugs:
                slug = f"{base_slug}-{game_id}"
        used_slugs.add(slug)

        final_row = {col: rec.get(col) for col in MERGED_COLUMNS}
        final_row["game_id"] = game_id
        final_row["slug"] = slug
        final_records.append(final_row)

    return final_records


def build_final_dataframe(records: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=MERGED_COLUMNS)
    dtype_map = {
        "game_id": "int64[pyarrow]",
        "steam_appid": "int64[pyarrow]",
        "rawg_id": "int64[pyarrow]",
        "slug": "string[pyarrow]",
        "title": "string[pyarrow]",
        "release_date": "string[pyarrow]",
        "release_year": "int32[pyarrow]",
        "release_decade": "string[pyarrow]",
        "description": "string[pyarrow]",
        "cover_url": "string[pyarrow]",
        "website": "string[pyarrow]",
        "platforms": "string[pyarrow]",
        "platform_families": "string[pyarrow]",
        "genres": "string[pyarrow]",
        "tags": "string[pyarrow]",
        "game_modes": "string[pyarrow]",
        "developers": "string[pyarrow]",
        "publishers": "string[pyarrow]",
        "age_rating": "string[pyarrow]",
        "is_part_of_series": "bool[pyarrow]",
        "series_games_count": "int32[pyarrow]",
        "metacritic_score": "int32[pyarrow]",
        "metacritic_url": "string[pyarrow]",
        "user_rating": "float32[pyarrow]",
        "steam_positive": "int64[pyarrow]",
        "steam_negative": "int64[pyarrow]",
        "rawg_added": "int64[pyarrow]",
        "playtime_hours": "int32[pyarrow]",
        "price_usd": "float32[pyarrow]",
        "is_free_to_play": "bool[pyarrow]",
        "popularity_score": "float32[pyarrow]",
        "source": "string[pyarrow]",
    }
    return df.astype(dtype_map)


def save_merged_parquet(df: pd.DataFrame, output_path: Path) -> None:
    df.to_parquet(output_path, engine="pyarrow", index=False)