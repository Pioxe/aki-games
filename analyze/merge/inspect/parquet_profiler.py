from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd


def summarize_schema_and_nulls(df: pd.DataFrame, file_path: Path | None = None) -> dict[str, object]:
    total_rows = len(df)
    ram_mb = round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2)
    disk_mb = round(file_path.stat().st_size / (1024 ** 2), 2) if file_path and file_path.exists() else None
    columns_info = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        non_null_count = total_rows - null_count
        null_pct = round((null_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        columns_info.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null": non_null_count,
                "nulls": null_count,
                "null_pct": null_pct,
            }
        )
    return {
        "total_rows": total_rows,
        "total_columns": len(df.columns),
        "ram_mb": ram_mb,
        "disk_mb": disk_mb,
        "columns": columns_info,
    }


def check_uniqueness_and_constraints(df: pd.DataFrame) -> dict[str, object]:
    total_rows = len(df)
    game_id_non_null = df["game_id"].dropna()
    slug_non_null = df["slug"].dropna()
    steam_non_null = df["steam_appid"].dropna()
    rawg_non_null = df["rawg_id"].dropna()
    title_non_null = df["title"].dropna()

    source_col = df["source"]
    steam_only_mask = source_col == "steam_only"
    rawg_only_mask = source_col == "rawg_only"
    merged_mask = source_col == "merged"

    free_price_mask = df["price_usd"].notna() & (df["price_usd"] == 0.0)
    paid_price_mask = df["price_usd"].notna() & (df["price_usd"] > 0.0)

    valid_dates = df["release_date"].dropna()
    iso_matches = valid_dates.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)

    return {
        "game_id_unique": int(game_id_non_null.nunique()) == total_rows,
        "game_id_min": int(game_id_non_null.min()) if len(game_id_non_null) else None,
        "game_id_max": int(game_id_non_null.max()) if len(game_id_non_null) else None,
        "slug_unique": int(slug_non_null.nunique()) == total_rows,
        "steam_appid_non_null": int(len(steam_non_null)),
        "steam_appid_unique": int(steam_non_null.nunique()),
        "rawg_id_non_null": int(len(rawg_non_null)),
        "rawg_id_unique": int(rawg_non_null.nunique()),
        "title_unique": int(title_non_null.nunique()),
        "steam_only_rows": int(steam_only_mask.sum()),
        "steam_only_missing_steam_id": int(df.loc[steam_only_mask, "steam_appid"].isna().sum()),
        "steam_only_has_rawg_id": int(df.loc[steam_only_mask, "rawg_id"].notna().sum()),
        "rawg_only_rows": int(rawg_only_mask.sum()),
        "rawg_only_missing_rawg_id": int(df.loc[rawg_only_mask, "rawg_id"].isna().sum()),
        "rawg_only_has_steam_id": int(df.loc[rawg_only_mask, "steam_appid"].notna().sum()),
        "merged_rows": int(merged_mask.sum()),
        "merged_missing_either_id": int(
            (df.loc[merged_mask, "steam_appid"].isna() | df.loc[merged_mask, "rawg_id"].isna()).sum()
        ),
        "release_date_iso_valid": int(iso_matches.sum()),
        "release_date_iso_invalid": int((~iso_matches).sum()),
        "release_date_min": str(valid_dates.min()) if len(valid_dates) else None,
        "release_date_max": str(valid_dates.max()) if len(valid_dates) else None,
        "price_zero_but_not_free": int((free_price_mask & (df["is_free_to_play"] != True)).sum()),
        "price_positive_but_free": int((paid_price_mask & (df["is_free_to_play"] == True)).sum()),
        "metacritic_url_without_score": int(
            (df["metacritic_url"].notna() & df["metacritic_score"].isna()).sum()
        ),
    }


def extract_scalar_distributions(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, int]]:
    distributions: dict[str, dict[str, int]] = {}
    for col in columns:
        counts = df[col].value_counts(dropna=False)
        col_dist: dict[str, int] = {}
        for key, val in counts.items():
            label = "<NA>" if pd.isna(key) else str(key)
            col_dist[label] = int(val)
        distributions[col] = col_dist
    return distributions


def extract_pipe_token_frequencies(
    df: pd.DataFrame,
    column: str,
    top_n: int | None = None,
) -> dict[str, object]:
    counter: Counter[str] = Counter()
    non_null_values = df[column].dropna().tolist()
    for cell in non_null_values:
        for token in str(cell).split("|"):
            cleaned = token.strip()
            if cleaned:
                counter[cleaned] += 1
    ordered = counter.most_common(top_n)
    return {
        "column": column,
        "non_null_rows": len(non_null_values),
        "total_unique_tokens": len(counter),
        "items": ordered,
    }


def summarize_numeric_columns(df: pd.DataFrame, columns: list[str]) -> list[dict[str, object]]:
    summaries = []
    for col in columns:
        series = df[col].dropna().astype("float64")
        if series.empty:
            summaries.append({"column": col, "count": 0})
            continue
        arr = series.to_numpy()
        summaries.append(
            {
                "column": col,
                "count": int(arr.size),
                "zeros": int(np.sum(arr == 0.0)),
                "negatives": int(np.sum(arr < 0.0)),
                "min": round(float(np.min(arr)), 2),
                "p25": round(float(np.quantile(arr, 0.25)), 2),
                "median": round(float(np.median(arr)), 2),
                "p75": round(float(np.quantile(arr, 0.75)), 2),
                "p95": round(float(np.quantile(arr, 0.95)), 2),
                "max": round(float(np.max(arr)), 2),
            }
        )
    return summaries


def summarize_popularity_by_source(df: pd.DataFrame) -> list[dict[str, object]]:
    results = []
    for src in ("merged", "steam_only", "rawg_only"):
        subset = df.loc[df["source"] == src, "popularity_score"].dropna().astype("float64")
        if subset.empty:
            continue
        arr = subset.to_numpy()
        results.append(
            {
                "source": src,
                "count": int(arr.size),
                "min": round(float(np.min(arr)), 2),
                "median": round(float(np.median(arr)), 2),
                "p90": round(float(np.quantile(arr, 0.90)), 2),
                "max": round(float(np.max(arr)), 2),
            }
        )
    return results