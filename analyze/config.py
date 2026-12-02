from pathlib import Path

PC_CSV_PATH = Path("gamesPC.csv")
CONSOLE_PARQUET_PATH = Path("gamesConsole.parquet")

PC_IGNORED_COLUMNS = {
    "About the game",
    "Reviews",
    "Header image",
    "Website",
    "Support url",
    "Support email",
    "Screenshots",
    "Movies",
    "Notes",
}