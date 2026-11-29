"""Minimalist Riot Match-V5 crawler for EUW Diamond+ on a single patch."""
from collections import deque
import os
import sqlite3
import sys
import time
import requests

DB_PATH = os.environ.get("DB_PATH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "lol_draft.db")
ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
EUW = "https://euw1.api.riotgames.com"
EUROPE = "https://europe.api.riotgames.com"
DDRAGON = "https://ddragon.leagueoflegends.com"


def patch_tuple(version: str) -> tuple[int, int]:
    """Parse 'major.minor' from a version string like '16.23.625.1234'."""
    parts = version.split(".")[:2]
    return (int(parts[0]), int(parts[1])) if len(parts) == 2 and all(p.isdigit() for p in parts) else (0, 0)


def sync_champions(conn: sqlite3.Connection) -> str:
    """Fetch current patch version and champion primary classes from Data Dragon."""
    latest = requests.get(f"{DDRAGON}/api/versions.json", timeout=15).json()[0]
    patch = os.environ.get("LOL_PATCH") or ".".join(latest.split(".")[:2])
    champs = requests.get(f"{DDRAGON}/cdn/{latest}/data/en_US/champion.json", timeout=15).json()["data"]
    conn.executemany(
        "INSERT OR REPLACE INTO champions (name, primary_class) VALUES (?, ?)",
        [(name, info["tags"][0]) for name, info in champs.items()],
    )
    conn.commit()
    return patch


def init_db(db_path: str) -> sqlite3.Connection:
    """Create SQLite tables for matches, champions, and crawler resume state."""
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS matches (
            match_id TEXT PRIMARY KEY,
            patch TEXT NOT NULL,
            duration INTEGER NOT NULL,
            blue_win INTEGER NOT NULL,
            blue_top TEXT NOT NULL, blue_jungle TEXT NOT NULL, blue_mid TEXT NOT NULL,
            blue_adc TEXT NOT NULL, blue_sup TEXT NOT NULL,
            red_top TEXT NOT NULL,  red_jungle TEXT NOT NULL,  red_mid TEXT NOT NULL,
            red_adc TEXT NOT NULL,  red_sup TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS champions (name TEXT PRIMARY KEY, primary_class TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS seen_matches (match_id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS seen_players (puuid TEXT PRIMARY KEY);
    """)
    return conn


def riot_get(session: requests.Session, url: str) -> dict | list | None:
    """Rate-limited GET (<= 100 req / 2 min dev limit) with 429 Retry-After handling."""
    for attempt in range(5):
        time.sleep(1.22)
        resp = session.get(url, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (401, 403):
            raise SystemExit(f"Riot API auth error ({resp.status_code}). Check RIOT_API_KEY.")
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 5)) + 1
            print(f"[429] Rate limit hit, sleeping {wait}s...")
            time.sleep(wait)
        elif resp.status_code >= 500:
            time.sleep(2 ** attempt)
        else:
            return None
    return None


def parse_match(data: dict, target_patch: str) -> tuple[tuple | None, str]:
    """Validate Queue 420, patch, >=10m non-remake, and 5 distinct roles per team."""
    info = data.get("info", {})
    gv = info.get("gameVersion", "")
    if patch_tuple(gv) < patch_tuple(target_patch):
        return None, "older_patch"
    if not gv.startswith(target_patch + "."):
        return None, "wrong_patch"
    if info.get("queueId") != 420 or info.get("gameDuration", 0) < 600:
        return None, "invalid_queue_or_short"

    participants = info.get("participants", [])
    if len(participants) != 10 or any(p.get("gameEndedInEarlySurrender") for p in participants):
        return None, "remake"

    teams = {100: {}, 200: {}}
    for p in participants:
        tid, pos = p.get("teamId"), p.get("teamPosition")
        if tid in teams and pos in ROLES:
            champ = "Fiddlesticks" if p["championName"] == "FiddleSticks" else p["championName"]
            teams[tid][pos] = champ

    if len(teams[100]) != 5 or len(teams[200]) != 5:
        return None, "invalid_roles"

    blue_win = int(next(p["win"] for p in participants if p["teamId"] == 100))
    row = (
        data["metadata"]["matchId"], target_patch, info["gameDuration"], blue_win,
        *(teams[100][r] for r in ROLES),
        *(teams[200][r] for r in ROLES),
    )
    return row, "ok"


def seed_diamond_players(session: requests.Session, seen_players: set[str]) -> deque[str]:
    """Fetch unseen Diamond+ PUUIDs from EUW Ranked Solo/Duo ladder."""
    queue = deque()
    for page in range(1, 10):
        for div in ("I", "II", "III", "IV"):
            entries = riot_get(session, f"{EUW}/lol/league/v4/entries/RANKED_SOLO_5x5/DIAMOND/{div}?page={page}") or []
            queue.extend(e["puuid"] for e in entries if "puuid" in e and e["puuid"] not in seen_players)
            if len(queue) >= 200:
                return queue
    return queue


def crawl(target_matches: int = 5000) -> None:
    """Collect valid EUW Diamond+ matches into SQLite with automatic resume."""
    api_key = os.environ.get("RIOT_API_KEY")
    if not api_key:
        raise SystemExit("Set RIOT_API_KEY first (e.g. $env:RIOT_API_KEY='RGAPI-...').")

    conn = init_db(DB_PATH)
    patch = sync_champions(conn)
    saved = conn.execute("SELECT COUNT(*) FROM matches WHERE patch = ?", (patch,)).fetchone()[0]
    print(f"DB={DB_PATH} | Patch={patch} | Already saved={saved}/{target_matches}")
    if saved >= target_matches:
        conn.close()
        return

    seen_matches = {r[0] for r in conn.execute("SELECT match_id FROM seen_matches")}
    seen_players = {r[0] for r in conn.execute("SELECT puuid FROM seen_players")}

    session = requests.Session()
    session.headers["X-Riot-Token"] = api_key
    queue = seed_diamond_players(session, seen_players)

    try:
        while queue and saved < target_matches:
            puuid = queue.popleft()
            if puuid in seen_players:
                continue
            seen_players.add(puuid)
            conn.execute("INSERT OR IGNORE INTO seen_players VALUES (?)", (puuid,))

            match_ids = riot_get(session, f"{EUROPE}/lol/match/v5/matches/by-puuid/{puuid}/ids?queue=420&start=0&count=100") or []
            for mid in match_ids:
                if mid in seen_matches:
                    continue
                seen_matches.add(mid)
                conn.execute("INSERT OR IGNORE INTO seen_matches VALUES (?)", (mid,))

                data = riot_get(session, f"{EUROPE}/lol/match/v5/matches/{mid}")
                if not data:
                    continue
                row, status = parse_match(data, patch)
                if status == "older_patch":
                    break
                if status == "ok":
                    conn.execute("INSERT OR IGNORE INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
                    saved += 1
                    if len(queue) < 500:
                        queue.extend(p for p in data["metadata"]["participants"] if p not in seen_players)
                    if saved % 25 == 0 or saved == target_matches:
                        conn.commit()
                        print(f"[{saved}/{target_matches}] saved")
                    if saved >= target_matches:
                        break
            conn.commit()
    except KeyboardInterrupt:
        conn.commit()
        print(f"\nPaused safely. Saved so far on patch {patch}: {saved}")
    finally:
        conn.close()
    print(f"Done! Total saved on patch {patch}: {saved}")


if __name__ == "__main__":
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    crawl(target)
