"""Step 1 (optional): download matches from Riot into lol_draft.db.

You only need this to collect new matches, because the repo already includes 5,000.

How it works:
    1. Start with about 200 Diamond players from the EUW ladder.
    2. Look at the ranked matches of each player and keep the valid ones.
    3. Add the other players from those matches to the list, and repeat.

Only the first players are guaranteed to be Diamond: the rank of the others is not checked.
Everything is saved as it goes, so you can stop with Ctrl+C and continue later.
"""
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
    """Turn a version like '16.23.625.1234' into (16, 23), so patches can be compared."""
    parts = version.split(".")[:2]
    return (int(parts[0]), int(parts[1])) if len(parts) == 2 and all(p.isdigit() for p in parts) else (0, 0)


def sync_champions(conn: sqlite3.Connection) -> str:
    """Save the main class of every champion (Mage, Tank...) and return the current patch."""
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
    """Open the database and create its tables. The seen_ tables let us continue after a stop."""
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
    """Ask Riot for something, slowly: the limit is 100 requests every 2 minutes."""
    for attempt in range(5):
        time.sleep(1.22)
        resp = session.get(url, timeout=15)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (401, 403):
            raise SystemExit(f"Riot API auth error ({resp.status_code}). Check RIOT_API_KEY.")
        if resp.status_code == 429:  # too many requests: wait as long as Riot asks
            wait = int(resp.headers.get("Retry-After", 5)) + 1
            print(f"[429] Rate limit hit, sleeping {wait}s...")
            time.sleep(wait)
        elif resp.status_code >= 500:  # problem on Riot's side: wait and try again
            time.sleep(2 ** attempt)
        else:
            return None
    return None


def parse_match(data: dict, target_patch: str) -> tuple[tuple | None, str]:
    """Keep a match only if it is usable, and turn it into one database row.

    Usable means: ranked solo/duo (queue 420), the right patch, at least 10 minutes,
    not a remake, and exactly one player in each of the 5 roles on both teams.
    """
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

    teams = {100: {}, 200: {}}  # Riot calls the blue team 100 and the red team 200
    for p in participants:
        tid, pos = p.get("teamId"), p.get("teamPosition")
        if tid in teams and pos in ROLES:
            # Riot spells this champion in two ways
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
    """Get the first players (about 200) from the Diamond ladder. A puuid is a player's id."""
    queue = deque()
    for page in range(1, 10):
        for div in ("I", "II", "III", "IV"):
            entries = riot_get(session, f"{EUW}/lol/league/v4/entries/RANKED_SOLO_5x5/DIAMOND/{div}?page={page}") or []
            queue.extend(e["puuid"] for e in entries if "puuid" in e and e["puuid"] not in seen_players)
            if len(queue) >= 200:
                return queue
    return queue


def crawl(target_matches: int = 5000) -> None:
    """Go from player to player and save valid matches until we have enough."""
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
                if status == "older_patch":  # newest first, so the rest are older too
                    break
                if status == "ok":
                    conn.execute("INSERT OR IGNORE INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
                    saved += 1
                    if len(queue) < 500:  # also visit the other players from this match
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
