"""Weekly data refresh for FPL predictions.

Regenerates ``data/last_5.csv`` (pre-match feature snapshot) and
``data/next_5.csv`` (upcoming fixture/FPL info) from live sources:

* Fantasy Premier League API (bootstrap-static, fixtures, per-gameweek live)
* FotMob (Premier League match details, cached on disk)

The output is byte-for-byte compatible with the hand-built CSVs the rest of the
pipeline consumes. It is deliberately self-contained (standard library + the
``pandas`` already required elsewhere is *not* used here) so it cannot affect the
existing training/prediction code.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Endpoints / constants
# --------------------------------------------------------------------------- #
FPL_BOOTSTRAP = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES = "https://fantasy.premierleague.com/api/fixtures/"
FPL_EVENT_LIVE = "https://fantasy.premierleague.com/api/event/{gw}/live/"
FOTMOB_LEAGUE = "https://www.fotmob.com/api/data/leagues?id=47"
FOTMOB_MATCH = "https://www.fotmob.com/api/data/matchDetails?matchId={mid}"
FOTMOB_LEAGUE_PAGE = "https://www.fotmob.com/leagues/47/overview/premier-league"

PREMIER_LEAGUE_FOTMOB_ID = 47
HORIZON = 5  # next-5 fixtures / last-5 rolling window
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# FPL per-fixture stat fields carried as rolling features (mirrors the builder).
FPL_FEATURES = [
    "minutes", "starts", "goals_scored", "assists", "total_points", "bonus", "bps",
    "influence", "creativity", "threat", "ict_index", "expected_goals",
    "expected_assists", "expected_goal_involvements", "expected_goals_conceded",
    "goals_conceded", "clean_sheets", "saves", "penalties_saved", "penalties_missed",
    "own_goals", "yellow_cards", "red_cards", "tackles", "recoveries",
    "clearances_blocks_interceptions", "defensive_contribution", "defcon_points",
]
TARGETS = [
    "total_points", "goals_scored", "assists", "minutes", "bonus", "clean_sheets",
    "defcon_points", "yellow_cards", "goals_conceded", "saves", "red_cards",
    "own_goals", "penalties_missed", "penalties_saved",
]
# FotMob labels that duplicate an FPL metric (dropped) + the non-scalar Shotmap.
DROP_FM = {
    "Minutes played", "Goals", "Assists", "Expected goals (xG)",
    "Expected assists (xA)", "xG + xA", "Saves", "Goals conceded", "Tackles",
    "Recoveries", "Fantasy points", "Shotmap",
}


# --------------------------------------------------------------------------- #
# HTTP helpers (standard library only)
# --------------------------------------------------------------------------- #
def _get(url: str, *, headers: dict[str, str] | None = None, retries: int = 4) -> bytes:
    request = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _get_json(url: str, *, headers: dict[str, str] | None = None) -> Any:
    return json.loads(_get(url, headers=headers).decode("utf-8"))


_FOTMOB_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": FOTMOB_LEAGUE_PAGE,
}
_FOTMOB_AUTH_DEFAULT = {
    "foo": "production:209cc7cf6914ff1861d761c688b4e41373288c51",
    "build_time": "1796135052330",
    "salt": "78857cb2c2a2f49ae6a2fdb7e4046c4099caa8e06da4950a30da923a85ac247e",
}
_FOTMOB_AUTH: dict[str, str] | None = None
_FOTMOB_CLOCK_SKEW_MS = 0


def _md5_upper(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest().upper()


def _fotmob_path(url: str) -> str:
    split = urllib.parse.urlsplit(url)
    if split.scheme and split.netloc:
        path = split.path or "/"
        if split.query:
            path = f"{path}?{split.query}"
        return path
    return url


def _discover_fotmob_auth() -> dict[str, str]:
    try:
        html = _get(FOTMOB_LEAGUE_PAGE, headers={"User-Agent": _FOTMOB_HEADERS["User-Agent"]}).decode(
            "utf-8", errors="ignore"
        )
        app_chunk = re.search(
            r'https://static\.fotmob\.com/_next/static/chunks/pages/_app-[^"]+\.js',
            html,
        )
        if not app_chunk:
            return dict(_FOTMOB_AUTH_DEFAULT)
        bundle = _get(app_chunk.group(0), headers={"User-Agent": _FOTMOB_HEADERS["User-Agent"]}).decode(
            "utf-8", errors="ignore"
        )
        foo = re.search(r'foo:"([^"]+)"', bundle)
        build_time = re.search(r'buildTime:"([^"]+)"', bundle)
        salt = re.search(r"JSON\.stringify\(n\)\}([0-9a-f]{64})`", bundle)
        if not foo or not build_time or not salt:
            return dict(_FOTMOB_AUTH_DEFAULT)
        return {
            "foo": foo.group(1),
            "build_time": build_time.group(1),
            "salt": salt.group(1),
        }
    except RuntimeError:
        return dict(_FOTMOB_AUTH_DEFAULT)


def _fotmob_auth(*, refresh: bool = False) -> dict[str, str]:
    global _FOTMOB_AUTH
    if _FOTMOB_AUTH is None or refresh:
        _FOTMOB_AUTH = _discover_fotmob_auth()
    return _FOTMOB_AUTH


def _make_x_mas(url: str, *, auth: dict[str, str]) -> str:
    now_ms = int(time.time() * 1000) + _FOTMOB_CLOCK_SKEW_MS
    body = {
        "url": _fotmob_path(url),
        "code": now_ms,
        "foo": auth["foo"],
        "buildTime": auth["build_time"],
    }
    payload = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    signature = _md5_upper(f"{payload}{auth['salt']}")
    encoded = json.dumps({"body": body, "signature": signature}, separators=(",", ":"), ensure_ascii=False)
    return base64.b64encode(encoded.encode("utf-8")).decode("ascii")


def _server_epoch_ms(date_header: str | None) -> int | None:
    if not date_header:
        return None
    try:
        return int(parsedate_to_datetime(date_header).timestamp() * 1000)
    except (TypeError, ValueError, OverflowError):
        return None


def _get_fotmob(url: str, *, retries: int = 4) -> bytes:
    global _FOTMOB_CLOCK_SKEW_MS
    last: Exception | None = None
    for attempt in range(retries):
        auth = _fotmob_auth()
        headers = dict(_FOTMOB_HEADERS)
        headers["x-mas"] = _make_x_mas(url, auth=auth)
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except urllib.error.HTTPError as exc:  # pragma: no cover - network
            last = exc
            if exc.code == 401:
                reason = (exc.headers.get("x-mas-rejected") or "").strip().lower()
                if reason == "code-expired":
                    server_ms = _server_epoch_ms(exc.headers.get("date"))
                    if server_ms is not None:
                        _FOTMOB_CLOCK_SKEW_MS = server_ms - int(time.time() * 1000)
                _fotmob_auth(refresh=True)
            time.sleep(0.8 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _get_fotmob_json(url: str) -> Any:
    return json.loads(_get_fotmob(url).decode("utf-8"))


# --------------------------------------------------------------------------- #
# Formatting helpers (mirror the JavaScript builder exactly)
# --------------------------------------------------------------------------- #
def _round4(value: float) -> str:
    """Reproduce JS ``+(x).toFixed(4)`` then string conversion (drops zeros)."""
    text = f"{value:.4f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return text


def _price(now_cost: int) -> str:
    return f"{now_cost / 10:.1f}"


def _num(value: Any) -> float:
    if value == "" or value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _esc(value: Any) -> str:
    text = "" if value is None else str(value)
    if any(ch in text for ch in ('"', ",", "\n")):
        return '"' + text.replace('"', '""') + '"'
    return text


# --------------------------------------------------------------------------- #
# Name normalisation, matching and collation (mirror the builder)
# --------------------------------------------------------------------------- #
_FOLD = str.maketrans({
    "ı": "i", "İ": "i", "ğ": "g", "Ğ": "g", "ş": "s", "Ş": "s", "ç": "c", "Ç": "c",
    "ö": "o", "Ö": "o", "ü": "u", "Ü": "u", "ø": "o", "Ø": "o", "đ": "d", "Đ": "d",
    "ł": "l", "Ł": "l", "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe",
})


def _strip_accents(text: str) -> str:
    folded = (text or "").translate(_FOLD).replace("ß", "ss")
    decomposed = unicodedata.normalize("NFD", folded)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _norm(text: str) -> str:
    stripped = _strip_accents(text).lower()
    kept = [ch if (ch.isascii() and (ch.isalnum() or ch == " ")) else " " for ch in stripped]
    return " ".join("".join(kept).split())


def _tokens(text: str) -> list[str]:
    return [token for token in _norm(text).split(" ") if token]


def name_score(left: str, right: str) -> int:
    a, b = _norm(left), _norm(right)
    if not a or not b:
        return 0
    if a == b:
        return 100
    ta, tb = set(_tokens(left)), set(_tokens(right))
    if len(ta) == len(tb) and all(token in tb for token in ta):
        return 96
    if a in b or b in a:
        return 90
    tokens_a, tokens_b = _tokens(left), _tokens(right)
    last_a = tokens_a[-1] if tokens_a else ""
    last_b = tokens_b[-1] if tokens_b else ""
    score = 0
    shared = [token for token in ta if token in tb]
    if shared:
        score = 60 + len(shared) * 8
    if last_a and last_b and last_a == last_b:
        score = max(score, 80)
    if any(len(token) >= 4 for token in shared):
        score = max(score, 70)
    return score


def canon_team(name: str) -> str:
    n = (name or "").lower()
    table = [
        ("bournemouth", "BOU"), ("brighton", "BHA"), ("nottingham", "NFO"),
        ("nott'm", "NFO"), ("tottenham", "TOT"), ("spurs", "TOT"), ("wolver", "WOL"),
        ("west ham", "WHU"), ("manchester city", "MCI"), ("man city", "MCI"),
        ("manchester united", "MUN"), ("man utd", "MUN"), ("man united", "MUN"),
        ("newcastle", "NEW"), ("leeds", "LEE"), ("leicester", "LEI"), ("ipswich", "IPS"),
        ("coventry", "COV"), ("hull", "HUL"), ("crystal", "CRY"), ("palace", "CRY"),
        ("aston", "AVL"), ("villa", "AVL"), ("liverpool", "LIV"), ("arsenal", "ARS"),
        ("brentford", "BRE"), ("chelsea", "CHE"), ("everton", "EVE"), ("fulham", "FUL"),
        ("burnley", "BUR"), ("sunderland", "SUN"), ("southampton", "SOU"),
    ]
    if n == "wolves":
        return "WOL"
    for needle, code in table:
        if needle in n:
            return code
    return n[:3].upper()


def _locale_cmp(a: str, b: str) -> int:
    ka, kb = _strip_accents(a).casefold(), _strip_accents(b).casefold()
    if ka != kb:
        return -1 if ka < kb else 1
    if a != b:
        return -1 if a < b else 1
    return 0


def _row_sort_key(team_getter, player_getter):
    def compare(r1, r2):
        team = _locale_cmp(team_getter(r1), team_getter(r2))
        if team:
            return team
        return _locale_cmp(player_getter(r1), player_getter(r2))

    return functools.cmp_to_key(compare)


def defcon_points(position: str, contribution: Any) -> int:
    dc = _num(contribution)
    if position == "DEF":
        return 2 if dc >= 10 else 0
    if position in ("MID", "FWD"):
        return 2 if dc >= 12 else 0
    return 0


# --------------------------------------------------------------------------- #
# Fetch: FPL
# --------------------------------------------------------------------------- #
def _fetch_fpl() -> dict[str, Any]:
    bootstrap = _get_json(FPL_BOOTSTRAP)
    fixtures = _get_json(FPL_FIXTURES)
    upcoming = [f["event"] for f in fixtures if not f["finished"] and f["event"] is not None]
    next_event = min(upcoming)
    finished_gws = sorted(
        {int(f["event"]) for f in fixtures
         if f["finished"] and f["event"] is not None and int(f["event"]) < next_event}
    )
    live = {gw: _get_json(FPL_EVENT_LIVE.format(gw=gw)) for gw in finished_gws}
    return {
        "bootstrap": bootstrap,
        "fixtures": fixtures,
        "next_event": int(next_event),
        "finished_gws": finished_gws,
        "live": live,
    }


def _build_fpl_gamelog(fpl: dict[str, Any], season: str) -> list[dict[str, Any]]:
    """Per-player, per-fixture rows for the current season's completed rounds."""
    bootstrap = fpl["bootstrap"]
    fixtures = fpl["fixtures"]
    team_by_id = {t["id"]: t for t in bootstrap["teams"]}
    rows: list[dict[str, Any]] = []
    for gw in fpl["finished_gws"]:
        live = fpl["live"][gw]
        stats_by_id = {e["id"]: e["stats"] for e in live["elements"]}
        gw_fixtures = [f for f in fixtures if f["event"] == gw]
        for element in bootstrap["elements"]:
            stats = stats_by_id.get(element["id"])
            if stats is None:
                continue
            tid = element["team"]
            for fixture in gw_fixtures:
                if fixture["team_h"] != tid and fixture["team_a"] != tid:
                    continue
                home = fixture["team_h"] == tid
                opp = fixture["team_a"] if home else fixture["team_h"]
                row = {
                    "season": season,
                    "round": gw,
                    "kickoff": fixture["kickoff_time"],
                    "element": element["id"],
                    "name": f"{element['first_name']} {element['second_name']}",
                    "team": team_by_id[tid]["name"],
                    "position": POS[element["element_type"]],
                    "opponent": team_by_id[opp]["name"],
                    "was_home": home,
                    "fdr": fixture["team_h_difficulty"] if home else fixture["team_a_difficulty"],
                }
                for field in FPL_FEATURES:
                    if field == "defcon_points":
                        continue
                    row[field] = _num(stats[field]) if field in stats else ""
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Fetch + parse: FotMob
# --------------------------------------------------------------------------- #
def _num_stat(stat: dict[str, Any] | None) -> dict[str, Any] | None:
    if not stat or stat.get("value") is None:
        return None
    value = float(stat["value"])
    total = stat.get("total")
    if total is not None and float(total) != 0:
        return {"base": value, "pct": round((value / float(total)) * 100)}
    return {"base": value, "pct": None}


def _fetch_fotmob(
    next_event: int, season: str, cache_dir: Path, *, throttle: float = 0.3
) -> dict[str, Any]:
    """Return {'rows': [...], 'unavailable': {...}} for completed PL matches this season."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    league = _get_fotmob_json(FOTMOB_LEAGUE)
    all_matches = league.get("fixtures", {}).get("allMatches", [])
    manifest = [
        {"id": m["id"], "round": int(m["round"]),
         "home": m["home"]["name"], "away": m["away"]["name"]}
        for m in all_matches
        if m["status"]["finished"] and int(m["round"]) < next_event
    ]

    rows: list[dict[str, Any]] = []
    unavailable: dict[str, list[dict[str, Any]]] = {}
    for match in manifest:
        path = cache_dir / f"{match['id']}.json"
        if path.exists() and path.stat().st_size > 1000:
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = _get_fotmob(FOTMOB_MATCH.format(mid=match["id"]))
            path.write_bytes(raw)
            data = json.loads(raw.decode("utf-8"))
            time.sleep(throttle)

        content = data.get("content") or {}
        player_stats = content.get("playerStats") or {}
        for player in player_stats.values():
            flat: dict[str, Any] = {}
            featured = False
            for group in player.get("stats") or []:
                group_stats = group.get("stats")
                if not group_stats:
                    continue
                for label, obj in group_stats.items():
                    stat = obj.get("stat")
                    if label == "Minutes played" and stat and stat.get("value") is not None:
                        featured = True
                    if label in DROP_FM:
                        continue
                    parsed = _num_stat(stat)
                    if parsed is None:
                        continue
                    flat[label] = parsed["base"]
                    if parsed["pct"] is not None:
                        flat[f"{label} %"] = parsed["pct"]
            if not featured:
                continue
            rows.append({
                "season": season,
                "round": match["round"],
                "teamCanon": canon_team(player.get("teamName", "")),
                "name": player.get("name", ""),
                "flat": flat,
            })

        lineup = content.get("lineup") or {}
        for side in ("homeTeam", "awayTeam"):
            team = lineup.get(side)
            if not team:
                continue
            key = f"{season}|{match['round']}|{canon_team(team.get('name', ''))}"
            bucket = unavailable.setdefault(key, [])
            for person in team.get("unavailable") or []:
                name = person.get("name") or (
                    f"{person.get('firstName', '')} {person.get('lastName', '')}".strip()
                )
                bucket.append({"id": person.get("id"), "name": name})

    return {"rows": rows, "unavailable": unavailable}


# --------------------------------------------------------------------------- #
# Build: last_5 / next_5 (validated byte-identical to the reference builder)
# --------------------------------------------------------------------------- #
def _read_header(training_path: Path) -> list[str]:
    with training_path.open("r", encoding="utf-8") as handle:
        return handle.readline().rstrip("\n").rstrip("\r").split(",")


def _build_last5(
    fpl_rows: list[dict[str, Any]],
    fotmob: dict[str, Any],
    bootstrap: dict[str, Any],
    fixtures: list[dict[str, Any]],
    season: str,
    pred_gw: int,
    header: list[str],
) -> str:
    fm_metrics = [c[len("avg_FM_"):] for c in header if c.startswith("avg_FM_")]
    fm_set = set(fm_metrics)
    all_features = FPL_FEATURES + fm_metrics
    team_by_id = {t["id"]: t for t in bootstrap["teams"]}
    web = {e["id"]: e.get("web_name", "") for e in bootstrap["elements"]}

    fm_idx: dict[str, list[dict[str, Any]]] = {}
    for row in fotmob["rows"]:
        if row["season"] != season:
            continue
        fm_idx.setdefault(f"{row['round']}|{row['teamCanon']}", []).append(row)

    for row in fpl_rows:
        row["canon"] = canon_team(row["team"])
        row["defcon_points"] = defcon_points(row["position"], row.get("defensive_contribution"))
        candidates = fm_idx.get(f"{row['round']}|{row['canon']}", [])
        alias = web.get(row["element"], "")
        best, best_score = None, -1
        for candidate in candidates:
            score = max(
                name_score(row["name"], candidate["name"]),
                name_score(alias, candidate["name"]) if alias else 0,
            )
            if score > best_score:
                best_score, best = score, candidate
        row["FM"] = {
            metric: (best["flat"][metric] if best_score >= 80 and best and metric in best["flat"] else 0)
            for metric in fm_metrics
        }

    row_idx = {f"{r['element']}||{r['canon']}||{r['round']}": r for r in fpl_rows}

    def value(row: dict[str, Any], metric: str) -> float:
        if metric in fm_set:
            return _num(row["FM"].get(metric, 0))
        return _num(row.get(metric, ""))

    team_games: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for row in fpl_rows:
        key = f"{row['canon']}||{row['round']}"
        if key in seen:
            continue
        seen.add(key)
        team_games.setdefault(row["canon"], []).append(
            {"round": row["round"], "kickoff": row["kickoff"]}
        )
    for games in team_games.values():
        games.sort(key=lambda g: (g["kickoff"], g["round"]))

    unavailable = fotmob["unavailable"]

    def was_unavailable(rnd: int, canon: str, name: str) -> bool:
        listed = unavailable.get(f"{season}|{rnd}|{canon}")
        if not listed:
            return False
        return max((name_score(name, u["name"]) for u in listed), default=-1) >= 80

    pred_fixtures = [f for f in fixtures if f["event"] == pred_gw]
    rows: list[dict[str, Any]] = []
    for fixture in pred_fixtures:
        for home_side in (True, False):
            tid = fixture["team_h"] if home_side else fixture["team_a"]
            oid = fixture["team_a"] if home_side else fixture["team_h"]
            canon = canon_team(team_by_id[tid]["name"])
            window = team_games.get(canon, [])[-HORIZON:]
            wl = len(window)
            fdr = fixture["team_h_difficulty"] if home_side else fixture["team_a_difficulty"]
            for element in bootstrap["elements"]:
                if element["team"] != tid:
                    continue
                name = f"{element['first_name']} {element['second_name']}"
                out: dict[str, Any] = {
                    "player": name,
                    "team": team_by_id[tid]["name"],
                    "season": season,
                    "round": pred_gw,
                    "opponent": team_by_id[oid]["name"],
                    "is_home": 1 if home_side else 0,
                    "fdr": fdr,
                    "position": POS[element["element_type"]],
                    "n_prior_games": wl,
                }
                if wl:
                    total = 0.0
                    for game in window:
                        wr = row_idx.get(f"{element['id']}||{canon}||{game['round']}")
                        total += _num(wr["fdr"]) if wr else 0
                    out["avg_fdr"] = _round4(total / wl)
                    unavailable_count = sum(
                        1 for game in window if was_unavailable(game["round"], canon, name)
                    )
                    out["avg_unavailable_last5"] = _round4(unavailable_count / wl)
                    for metric in all_features:
                        total = 0.0
                        for game in window:
                            wr = row_idx.get(f"{element['id']}||{canon}||{game['round']}")
                            total += value(wr, metric) if wr else 0
                        col = ("avg_FM_" if metric in fm_set else "avg_") + metric
                        out[col] = _round4(total / wl)
                else:
                    out["avg_fdr"] = ""
                    out["avg_unavailable_last5"] = ""
                    for metric in all_features:
                        out[("avg_FM_" if metric in fm_set else "avg_") + metric] = ""
                for target in TARGETS:
                    out[f"y_{target}"] = ""
                rows.append(out)

    rows.sort(key=_row_sort_key(lambda r: r["team"], lambda r: r["player"]))
    lines = [",".join(header)]
    lines.extend(",".join(_esc(row.get(col, "")) for col in header) for row in rows)
    return "\n".join(lines) + "\n"


def _build_next5(
    bootstrap: dict[str, Any], fixtures: list[dict[str, Any]], next_event: int
) -> str:
    team_by_id = {t["id"]: t for t in bootstrap["teams"]}

    def availability(element: dict[str, Any]) -> int:
        chance = element.get("chance_of_playing_next_round")
        if chance is not None:
            return chance
        return 100 if element.get("status") == "a" else 0

    def next_fixtures(team_id: int) -> list[dict[str, Any]]:
        upcoming = [
            f for f in fixtures
            if (not f["finished"]) and f["event"] is not None and f["event"] >= next_event
            and (f["team_h"] == team_id or f["team_a"] == team_id)
        ]
        upcoming.sort(key=lambda f: (f["event"], f["kickoff_time"]))
        result = []
        for fixture in upcoming[:HORIZON]:
            home = fixture["team_h"] == team_id
            result.append({
                "fdr": fixture["team_h_difficulty"] if home else fixture["team_a_difficulty"],
                "is_home": 1 if home else 0,
            })
        return result

    fixture_cache = {t["id"]: next_fixtures(t["id"]) for t in bootstrap["teams"]}
    columns = ["player", "team", "price", "form", "availability"]
    for i in range(1, HORIZON + 1):
        columns += [f"fdr_{i}", f"is_home_{i}"]

    rows: list[dict[str, Any]] = []
    for element in bootstrap["elements"]:
        row = {
            "player": f"{element['first_name']} {element['second_name']}",
            "team": team_by_id[element["team"]]["name"],
            "price": _price(element["now_cost"]),
            "form": element["form"],
            "availability": availability(element),
        }
        fx = fixture_cache[element["team"]]
        for i in range(1, HORIZON + 1):
            fixture = fx[i - 1] if i - 1 < len(fx) else None
            row[f"fdr_{i}"] = fixture["fdr"] if fixture else ""
            row[f"is_home_{i}"] = fixture["is_home"] if fixture else ""
        rows.append(row)

    rows.sort(key=_row_sort_key(lambda r: r["team"], lambda r: r["player"]))
    lines = [",".join(columns)]
    lines.extend(",".join(_esc(row.get(col, "")) for col in columns) for row in rows)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def refresh_files(
    *,
    features_path: str | Path = "data/last_5.csv",
    fixtures_path: str | Path = "data/next_5.csv",
    training_path: str | Path = "data/training_data.csv",
    cache_dir: str | Path = "data/.cache/fotmob",
) -> dict[str, Any]:
    """Fetch live data and (re)write ``last_5.csv`` and ``next_5.csv``."""
    features_out = Path(features_path)
    fixtures_out = Path(fixtures_path)
    header = _read_header(Path(training_path))

    fpl = _fetch_fpl()
    bootstrap = fpl["bootstrap"]
    fixtures = fpl["fixtures"]
    next_event = fpl["next_event"]

    league = _get_fotmob_json(FOTMOB_LEAGUE)
    seasons = league.get("allAvailableSeasons") or []
    season = seasons[0] if seasons else "current"

    fpl_rows = _build_fpl_gamelog(fpl, season)
    fotmob = _fetch_fotmob(next_event, season, Path(cache_dir))

    last5_csv = _build_last5(
        fpl_rows, fotmob, bootstrap, fixtures, season, next_event, header
    )
    next5_csv = _build_next5(bootstrap, fixtures, next_event)

    features_out.parent.mkdir(parents=True, exist_ok=True)
    fixtures_out.parent.mkdir(parents=True, exist_ok=True)
    features_out.write_text(last5_csv, encoding="utf-8", newline="")
    fixtures_out.write_text(next5_csv, encoding="utf-8", newline="")

    last5_rows = last5_csv.count("\n") - 1
    next5_rows = next5_csv.count("\n") - 1
    return {
        "last_5": str(features_out),
        "next_5": str(fixtures_out),
        "season": season,
        "upcoming_gameweek": next_event,
        "completed_gameweeks": fpl["finished_gws"],
        "last_5_rows": last5_rows,
        "next_5_rows": next5_rows,
    }
