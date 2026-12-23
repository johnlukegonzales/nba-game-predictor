"""Turn raw NBA injury-report rows into clean per-team entries.

Pure Python on purpose: the PDF parsing (nbainjuries, needs Java and pandas<3) runs in its own
environment, and this module only sees a list of row dicts, so it is easy to test.

Input rows have the columns the NBA report uses:
    Game Date, Game Time, Matchup, Team, Player Name, Current Status, Reason
Only the first row of each team's block may have the date and team filled in, so blanks
are carried forward.
"""
import re
from datetime import datetime

# our abbreviations match the game data (BRK, CHO, PHO), not the NBA's own (BKN, CHA, PHX)
TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BRK": "Brooklyn Nets", "CHI": "Chicago Bulls",
    "CHO": "Charlotte Hornets", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "LA Clippers", "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies", "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHO": "Phoenix Suns", "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}
_key = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
NAME_TO_ABBR = {_key(v): k for k, v in TEAM_NAMES.items()}
NAME_TO_ABBR.update({"losangelesclippers": "LAC", "laclippers": "LAC", "lalakers": "LAL"})

KEEP_STATUS = {"out": "Out", "doubtful": "Doubtful", "questionable": "Questionable", "probable": "Probable"}


def _blank(v):
    return v is None or (isinstance(v, float) and v != v) or str(v).strip().lower() in ("", "nan", "none")


def _clean(v):
    return "" if _blank(v) else str(v).strip()


def team_abbr(name):
    return NAME_TO_ABBR.get(_key(name))


def iso_date(s):
    for f in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, f).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def flip_name(s):
    """'Porter Jr., Michael' -> 'Michael Porter Jr.'"""
    s = _clean(s)
    if ", " in s:
        last, first = s.rsplit(", ", 1)
        return f"{first} {last}".strip()
    return s


_INJ = re.compile(r"injury/illness\s*-\s*(.*?)(?=injury/illness|;|$)", re.I)


def short_reason(reason):
    """'Injury/Illness - Left Knee; Soreness' -> 'left knee'; 'Rest' -> 'rest'.

    The PDF sometimes lets a wrapped cell spill into the next row, giving text like
    'Sprain Injury/Illness - Illness Injury/Illness - Right ACL Repair /'. We keep only the first
    'Injury/Illness - <detail>' segment, which is the best guess at that row's own reason.
    """
    r = _clean(reason)
    m = _INJ.search(r)
    if m:
        return m.group(1).strip(" /;").lower() or "injury/illness"
    if r.lower().startswith("injury/illness"):
        return "injury/illness"
    return r.lower().strip(" /;")


def normalize(rows):
    """Returns a list of {"date", "team", "pending", "players": [{"player","status","reason"}]}."""
    teams, seen_date, seen_team = {}, "", ""
    for row in rows:
        d, t = _clean(row.get("Game Date")), _clean(row.get("Team"))
        seen_date = d or seen_date
        seen_team = t or seen_team
        abbr, date = team_abbr(seen_team), iso_date(seen_date)
        if abbr is None or date is None:
            continue
        entry = teams.setdefault((date, abbr), {"date": date, "team": abbr, "pending": False, "players": []})

        player, status, reason = _clean(row.get("Player Name")), _clean(row.get("Current Status")), _clean(row.get("Reason"))
        if "not yet submitted" in (player.lower(), status.lower(), reason.lower()):
            entry["pending"] = True
            continue
        status = KEEP_STATUS.get(status.lower())
        if not player or status is None or reason.lower().startswith("g league"):
            continue                                   # healthy, or a two-way player on assignment
        entry["players"].append({"player": flip_name(player), "status": status, "reason": short_reason(reason)})
    return sorted(teams.values(), key=lambda e: (e["date"], e["team"]))
