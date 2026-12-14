from collections import Counter
import pandas as pd

try:
    from .merge_config import (
        JUNK_TITLE_REGEX,
        LITERAL_NULL_VALUES,
        MIN_RAWG_RATINGS_FOR_RATING,
        MIN_RAWG_TAG_FREQUENCY,
        MIN_STEAM_REVIEWS_FOR_RATING,
        MODE_CANONICAL_ORDER,
        NON_GAME_STEAM_GENRES,
        PLATFORM_FAMILY_ORDER,
        STEAM_DESCRIPTOR_GENRES,
    )
    from .normalizers import (
        build_match_key,
        clean_text,
        compute_rawg_raw_popularity,
        compute_steam_raw_popularity,
        detect_series_info,
        extract_game_modes,
        join_pipe,
        map_steam_age,
        merge_pipe_strings,
        normalize_popularity_scores,
        normalize_rawg_platforms,
        normalize_steam_platforms,
        normalize_tokens,
        parse_rawg_esrb,
        parse_release_date,
        slugify_title,
        split_delimited_list,
        split_steam_companies,
        to_float_or_none,
        to_int_or_none,
    )
except ImportError:
    from merge_config import (
        JUNK_TITLE_REGEX,
        LITERAL_NULL_VALUES,
        MIN_RAWG_RATINGS_FOR_RATING,
        MIN_RAWG_TAG_FREQUENCY,
        MIN_STEAM_REVIEWS_FOR_RATING,
        MODE_CANONICAL_ORDER,
        NON_GAME_STEAM_GENRES,
        PLATFORM_FAMILY_ORDER,
        STEAM_DESCRIPTOR_GENRES,
    )
    from normalizers import (
        build_match_key,
        clean_text,
        compute_rawg_raw_popularity,
        compute_steam_raw_popularity,
        detect_series_info,
        extract_game_modes,
        join_pipe,
        map_steam_age,
        merge_pipe_strings,
        normalize_popularity_scores,
        normalize_rawg_platforms,
        normalize_steam_platforms,
        normalize_tokens,
        parse_rawg_esrb,
        parse_release_date,
        slugify_title,
        split_delimited_list,
        split_steam_companies,
        to_float_or_none,
        to_int_or_none,
    )


def _is_valid_text_mask(series: pd.Series) -> pd.Series:
    not_na = series.notna()
    short_mask = not_na & (series.str.len() <= 10)
    short_lowered = series.loc[short_mask].str.strip().str.lower()
    invalid_short_index = short_lowered.index[short_lowered.isin(LITERAL_NULL_VALUES)]

    valid_mask = not_na.copy()
    valid_mask.loc[invalid_short_index] = False
    return valid_mask


def filter_steam_junk(df: pd.DataFrame) -> pd.DataFrame:
    has_name = _is_valid_text_mask(df["Name"])
    not_junk_title = ~df["Name"].fillna("").str.contains(JUNK_TITLE_REGEX, case=False, regex=True)

    positive = df["Positive"].fillna(0).astype("int64")
    negative = df["Negative"].fillna(0).astype("int64")
    total_reviews = positive + negative

    has_genres = _is_valid_text_mask(df["Genres"])
    has_tags = _is_valid_text_mask(df["Tags"])
    has_about = _is_valid_text_mask(df["About the game"])
    owners = df["Estimated owners"].fillna("0 - 0").str.strip()

    not_empty_shell = (total_reviews > 0) | has_genres | has_tags
    not_dead_entry = (total_reviews > 0) | (owners != "0 - 0") | has_about

    mask = has_name & not_junk_title & not_empty_shell & not_dead_entry
    return df.loc[mask].copy()


def filter_rawg_junk(df: pd.DataFrame) -> pd.DataFrame:
    has_name = _is_valid_text_mask(df["name"])
    not_tba = df["tba"].fillna(0).astype("float64") <= 0
    not_dlc = df["parents_count"].fillna(0).astype("float64") <= 0

    added = df["added"].fillna(0).astype("float64")
    has_metacritic = df["metacritic"].notna()
    has_rating = df["rating"].notna()

    has_signal = (added > 0) | has_metacritic | has_rating
    mask = has_name & not_tba & not_dlc & has_signal
    return df.loc[mask].copy()


def _collect_frequent_rawg_tags(df: pd.DataFrame) -> set[str]:
    tag_counter: Counter[str] = Counter()
    valid_tags = df["tags"][_is_valid_text_mask(df["tags"])]
    for cell in valid_tags.tolist():
        for part in str(cell).split("|"):
            cleaned = part.strip().lower()
            if cleaned and cleaned not in LITERAL_NULL_VALUES:
                tag_counter[cleaned] += 1
    return {
        tag
        for tag, count in tag_counter.items()
        if count >= MIN_RAWG_TAG_FREQUENCY
    }


def clean_steam_games(raw_df: pd.DataFrame) -> list[dict[str, object]]:
    filtered = filter_steam_junk(raw_df)
    records: list[dict[str, object]] = []
    raw_popularities: list[float] = []

    rows = zip(
        filtered["AppID"].tolist(),
        filtered["Name"].tolist(),
        filtered["Release date"].tolist(),
        filtered["About the game"].tolist(),
        filtered["Header image"].tolist(),
        filtered["Website"].tolist(),
        filtered["Metacritic score"].tolist(),
        filtered["Metacritic url"].tolist(),
        filtered["Windows"].tolist(),
        filtered["Mac"].tolist(),
        filtered["Linux"].tolist(),
        filtered["Genres"].tolist(),
        filtered["Tags"].tolist(),
        filtered["Categories"].tolist(),
        filtered["Developers"].tolist(),
        filtered["Publishers"].tolist(),
        filtered["Required age"].tolist(),
        filtered["Price"].tolist(),
        filtered["Positive"].tolist(),
        filtered["Negative"].tolist(),
        filtered["Estimated owners"].tolist(),
        filtered["Peak CCU"].tolist(),
    )

    for (
        app_id,
        raw_name,
        raw_release_date,
        raw_about,
        raw_header_image,
        raw_website,
        raw_metacritic_score,
        raw_metacritic_url,
        windows,
        mac,
        linux,
        raw_genres_val,
        raw_tags_val,
        raw_categories_val,
        raw_developers,
        raw_publishers,
        raw_required_age,
        raw_price,
        raw_positive,
        raw_negative,
        raw_owners,
        raw_peak_ccu,
    ) in rows:
        title = clean_text(raw_name)
        if title is None:
            continue

        match_key = build_match_key(title)
        if not match_key:
            continue

        raw_genres = split_delimited_list(raw_genres_val, ",")
        if raw_genres and all(g.lower() in NON_GAME_STEAM_GENRES for g in raw_genres):
            continue

        core_genres = [g for g in raw_genres if g.lower() not in STEAM_DESCRIPTOR_GENRES]
        descriptor_tags = [g for g in raw_genres if g.lower() in STEAM_DESCRIPTOR_GENRES]

        release_date, release_year, release_decade = parse_release_date(raw_release_date)
        platforms, platform_families = normalize_steam_platforms(windows, mac, linux)

        raw_categories = split_delimited_list(raw_categories_val, ",")
        raw_tags = split_delimited_list(raw_tags_val, ",")

        genres = normalize_tokens(core_genres, exclude_noise=False)
        filtered_categories = normalize_tokens(raw_categories, exclude_noise=True)
        normalized_tags = normalize_tokens(
            raw_tags + descriptor_tags + filtered_categories,
            exclude_noise=True,
        )
        game_modes = extract_game_modes(raw_categories + raw_tags + raw_genres)

        developers = split_steam_companies(raw_developers)
        publishers = split_steam_companies(raw_publishers)

        required_age = to_int_or_none(raw_required_age)
        age_rating = map_steam_age(required_age)
        is_series, series_count = detect_series_info(title, None)

        metacritic_raw = to_int_or_none(raw_metacritic_score)
        metacritic_score = metacritic_raw if metacritic_raw and metacritic_raw > 0 else None

        positive = to_int_or_none(raw_positive) or 0
        negative = to_int_or_none(raw_negative) or 0
        total_reviews = positive + negative
        user_rating = (
            round(10.0 * positive / total_reviews, 2)
            if total_reviews >= MIN_STEAM_REVIEWS_FOR_RATING
            else None
        )

        price_usd = to_float_or_none(raw_price)
        is_free = bool(
            (price_usd is not None and price_usd == 0.0)
            or any(tag.lower() == "free to play" for tag in normalized_tags)
        )

        raw_pop = compute_steam_raw_popularity(
            positive=positive,
            negative=negative,
            owners_text=raw_owners,
            peak_ccu=to_int_or_none(raw_peak_ccu) or 0,
        )
        raw_popularities.append(raw_pop)

        records.append(
            {
                "match_key": match_key,
                "steam_appid": to_int_or_none(app_id),
                "rawg_id": None,
                "slug": slugify_title(title),
                "title": title,
                "release_date": release_date,
                "release_year": release_year,
                "release_decade": release_decade,
                "description": clean_text(raw_about),
                "cover_url": clean_text(raw_header_image),
                "website": clean_text(raw_website),
                "platforms": platforms,
                "platform_families": platform_families,
                "genres": join_pipe(genres),
                "tags": join_pipe(normalized_tags),
                "game_modes": join_pipe(game_modes),
                "developers": join_pipe(developers),
                "publishers": join_pipe(publishers),
                "age_rating": age_rating,
                "is_part_of_series": is_series,
                "series_games_count": series_count,
                "metacritic_score": metacritic_score,
                "metacritic_url": clean_text(raw_metacritic_url),
                "user_rating": user_rating,
                "rating_weight": total_reviews if total_reviews >= MIN_STEAM_REVIEWS_FOR_RATING else 0,
                "steam_positive": positive,
                "steam_negative": negative,
                "rawg_added": None,
                "playtime_hours": None,
                "price_usd": round(price_usd, 2) if price_usd is not None else None,
                "is_free_to_play": is_free,
                "popularity_score": 0.0,
                "source": "steam_only",
            }
        )

    normalized_scores = normalize_popularity_scores(raw_popularities)
    for record, score in zip(records, normalized_scores):
        record["popularity_score"] = score

    return deduplicate_internal(records)


def clean_rawg_games(raw_df: pd.DataFrame) -> list[dict[str, object]]:
    filtered = filter_rawg_junk(raw_df)
    frequent_tags = _collect_frequent_rawg_tags(filtered)
    records: list[dict[str, object]] = []
    raw_popularities: list[float] = []

    rows = zip(
        filtered["id"].tolist(),
        filtered["slug"].tolist(),
        filtered["name"].tolist(),
        filtered["released"].tolist(),
        filtered["description_raw"].tolist(),
        filtered["background_image"].tolist(),
        filtered["website"].tolist(),
        filtered["metacritic"].tolist(),
        filtered["metacritic_url"].tolist(),
        filtered["rating"].tolist(),
        filtered["platforms"].tolist(),
        filtered["parent_platforms"].tolist(),
        filtered["genres"].tolist(),
        filtered["tags"].tolist(),
        filtered["developers"].tolist(),
        filtered["publishers"].tolist(),
        filtered["esrb_rating"].tolist(),
        filtered["added"].tolist(),
        filtered["ratings_count"].tolist(),
        filtered["playtime"].tolist(),
        filtered["game_series_count"].tolist(),
    )

    for (
        rawg_id_val,
        raw_slug,
        raw_name,
        raw_released,
        raw_description,
        raw_bg_image,
        raw_website,
        raw_metacritic,
        raw_metacritic_url,
        raw_rating,
        raw_platforms_val,
        raw_parent_platforms_val,
        raw_genres_val,
        raw_tags_val,
        raw_developers_val,
        raw_publishers_val,
        raw_esrb,
        raw_added,
        raw_ratings_count,
        raw_playtime,
        raw_series_count,
    ) in rows:
        title = clean_text(raw_name)
        if title is None:
            continue

        match_key = build_match_key(title)
        if not match_key:
            continue

        release_date, release_year, release_decade = parse_release_date(raw_released)
        platforms, platform_families = normalize_rawg_platforms(raw_platforms_val, raw_parent_platforms_val)

        raw_genres = split_delimited_list(raw_genres_val, "|")
        raw_tags = split_delimited_list(raw_tags_val, "|")

        genres = normalize_tokens(raw_genres, exclude_noise=False)
        game_modes = extract_game_modes(raw_tags + raw_genres)
        normalized_tags = normalize_tokens(
            raw_tags,
            exclude_noise=True,
            allowed_lowercase=frequent_tags,
        )

        developers = split_delimited_list(raw_developers_val, "|")
        publishers = split_delimited_list(raw_publishers_val, "|")

        age_rating = parse_rawg_esrb(raw_esrb)
        is_series, series_count = detect_series_info(title, raw_series_count)

        metacritic_score = to_int_or_none(raw_metacritic)
        if metacritic_score is not None and metacritic_score <= 0:
            metacritic_score = None

        rating_val = to_float_or_none(raw_rating)
        ratings_count = to_int_or_none(raw_ratings_count) or 0
        user_rating = (
            round(rating_val * 2.0, 2)
            if rating_val is not None and ratings_count >= MIN_RAWG_RATINGS_FOR_RATING
            else None
        )

        added_val = to_int_or_none(raw_added)
        playtime_val = to_int_or_none(raw_playtime)
        is_free = True if any(tag.lower() == "free to play" for tag in normalized_tags) else None

        raw_pop = compute_rawg_raw_popularity(
            added=float(added_val) if added_val is not None else 0.0,
            ratings_count=float(ratings_count),
        )
        raw_popularities.append(raw_pop)

        slug = clean_text(raw_slug) or slugify_title(title)

        records.append(
            {
                "match_key": match_key,
                "steam_appid": None,
                "rawg_id": to_int_or_none(rawg_id_val),
                "slug": slug,
                "title": title,
                "release_date": release_date,
                "release_year": release_year,
                "release_decade": release_decade,
                "description": clean_text(raw_description),
                "cover_url": clean_text(raw_bg_image),
                "website": clean_text(raw_website),
                "platforms": platforms,
                "platform_families": platform_families,
                "genres": join_pipe(genres),
                "tags": join_pipe(normalized_tags),
                "game_modes": join_pipe(game_modes),
                "developers": join_pipe(developers),
                "publishers": join_pipe(publishers),
                "age_rating": age_rating,
                "is_part_of_series": is_series,
                "series_games_count": series_count,
                "metacritic_score": metacritic_score,
                "metacritic_url": clean_text(raw_metacritic_url),
                "user_rating": user_rating,
                "rating_weight": ratings_count if ratings_count >= MIN_RAWG_RATINGS_FOR_RATING else 0,
                "steam_positive": None,
                "steam_negative": None,
                "rawg_added": added_val,
                "playtime_hours": playtime_val if playtime_val and playtime_val > 0 else None,
                "price_usd": None,
                "is_free_to_play": is_free,
                "popularity_score": 0.0,
                "source": "rawg_only",
            }
        )

    normalized_scores = normalize_popularity_scores(raw_popularities)
    for record, score in zip(records, normalized_scores):
        record["popularity_score"] = score

    return deduplicate_internal(records)


def _merge_same_source_records(primary: dict[str, object], duplicate: dict[str, object]) -> dict[str, object]:
    merged = dict(primary)
    for field in ("description", "cover_url", "website", "metacritic_url", "release_date"):
        if merged[field] is None and duplicate[field] is not None:
            merged[field] = duplicate[field]

    if merged["release_year"] is None and duplicate["release_year"] is not None:
        merged["release_year"] = duplicate["release_year"]
        merged["release_decade"] = duplicate["release_decade"]

    if merged["metacritic_score"] is None:
        merged["metacritic_score"] = duplicate["metacritic_score"]

    if merged["age_rating"] == "Unrated" and duplicate["age_rating"] != "Unrated":
        merged["age_rating"] = duplicate["age_rating"]

    merged["platforms"] = merge_pipe_strings(merged["platforms"], duplicate["platforms"])
    merged["platform_families"] = merge_pipe_strings(
        merged["platform_families"],
        duplicate["platform_families"],
        ordered_canonical=PLATFORM_FAMILY_ORDER,
    )
    merged["genres"] = merge_pipe_strings(merged["genres"], duplicate["genres"])
    merged["tags"] = merge_pipe_strings(merged["tags"], duplicate["tags"])
    merged["game_modes"] = merge_pipe_strings(
        merged["game_modes"],
        duplicate["game_modes"],
        ordered_canonical=MODE_CANONICAL_ORDER,
    )
    merged["developers"] = merge_pipe_strings(merged["developers"], duplicate["developers"])
    merged["publishers"] = merge_pipe_strings(merged["publishers"], duplicate["publishers"])
    merged["popularity_score"] = max(merged["popularity_score"], duplicate["popularity_score"])
    return merged


def deduplicate_internal(records: list[dict[str, object]]) -> list[dict[str, object]]:
    sorted_records = sorted(
        records,
        key=lambda item: (item["popularity_score"], len(item["description"] or "")),
        reverse=True,
    )
    deduped_by_key: dict[tuple[str, int | None], dict[str, object]] = {}
    for record in sorted_records:
        key = (record["match_key"], record["release_year"])
        if key not in deduped_by_key:
            deduped_by_key[key] = record
        else:
            deduped_by_key[key] = _merge_same_source_records(deduped_by_key[key], record)
    return list(deduped_by_key.values())