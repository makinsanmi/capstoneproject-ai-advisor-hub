"""Plugin: UK bank holidays & working-day calculator (official gov.uk API, no key needed).

Real problem it solves: statutory deadlines, notice periods, payment and settlement dates in
the UK are counted in *working days*, which skip weekends AND bank holidays — and the three
UK divisions (England & Wales, Scotland, Northern Ireland) have different holidays.
"""

from __future__ import annotations

import datetime as dt
import time

from langchain_core.tools import tool

from advisor.plugins import Plugin
from advisor.tools.common import http_get_json, tool_error

API = "https://www.gov.uk/bank-holidays.json"
DIVISIONS = {"england-and-wales", "scotland", "northern-ireland"}
_cache: dict = {"ts": 0.0, "data": None}


def _data() -> dict:
    if _cache["data"] is None or time.time() - _cache["ts"] > 12 * 3600:
        _cache.update(data=http_get_json(API), ts=time.time())
    return _cache["data"]


def _division(d: str) -> str:
    d = (d or "england-and-wales").strip().lower().replace(" ", "-").replace("&", "and")
    aliases = {"england": "england-and-wales", "wales": "england-and-wales", "uk": "england-and-wales",
               "ni": "northern-ireland"}
    d = aliases.get(d, d)
    if d not in DIVISIONS:
        raise ValueError(f"division must be one of {sorted(DIVISIONS)}")
    return d


def holidays(division: str) -> dict[dt.date, str]:
    events = _data()[_division(division)]["events"]
    return {dt.date.fromisoformat(e["date"]): e["title"] for e in events}


def _parse(d: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(d).strip()[:10])
    except ValueError as exc:
        raise ValueError(f"'{d}' is not a date in YYYY-MM-DD format") from exc


def count_working_days(start: dt.date, end: dt.date, hols: dict) -> int:
    """Working days after `start` up to and including `end` (the usual way notice periods are counted)."""
    step = 1 if end >= start else -1
    n, day = 0, start
    while day != end:
        day += dt.timedelta(days=step)
        if day.weekday() < 5 and day not in hols:
            n += step
    return n


def add_working_days(start: dt.date, days: int, hols: dict) -> dt.date:
    day, left, step = start, abs(days), (1 if days >= 0 else -1)
    while left:
        day += dt.timedelta(days=step)
        if day.weekday() < 5 and day not in hols:
            left -= 1
    return day


@tool
def get_uk_bank_holidays(year: int = 0, division: str = "england-and-wales") -> str:
    """Official UK bank holidays from gov.uk. Use for questions about UK public/bank holidays,
    office closures or settlement dates. `year` = calendar year (0 = the next 10 upcoming);
    `division` = england-and-wales | scotland | northern-ireland.
    """
    try:
        hols = holidays(division)
        today = dt.date.today()
        if year:
            if not 2000 <= int(year) <= 2100:
                raise ValueError("year must be between 2000 and 2100")
            rows = sorted((d, t) for d, t in hols.items() if d.year == int(year))
            if not rows:
                return f"gov.uk has not published {division} bank holidays for {year} yet (it covers about 2 years ahead)."
        else:
            rows = sorted((d, t) for d, t in hols.items() if d >= today)[:10]
        lines = [f"- {d.isoformat()} ({d.strftime('%A')}): {t}" for d, t in rows]
        return f"UK bank holidays — {_division(division)} (source: {API}):\n" + "\n".join(lines)
    except Exception as exc:
        return tool_error("get_uk_bank_holidays", exc)


@tool
def uk_working_days(start_date: str, end_date: str = "", add_days: int = 0,
                    division: str = "england-and-wales") -> str:
    """Count UK working days between two dates, OR find the date N working days after a start date.
    Skips weekends and official gov.uk bank holidays for the division. Dates are YYYY-MM-DD.
    Give end_date to count; give add_days (e.g. 5, or -5 to go back) to compute a deadline.
    """
    try:
        hols = holidays(division)
        start = _parse(start_date)
        if end_date:
            end = _parse(end_date)
            if abs((end - start).days) > 3660:
                raise ValueError("range is limited to 10 years")
            n = count_working_days(start, end, hols)
            skipped = sorted((d, t) for d, t in hols.items() if min(start, end) < d <= max(start, end) and d.weekday() < 5)
            extra = ("\nBank holidays skipped: " + "; ".join(f"{d} {t}" for d, t in skipped)) if skipped else ""
            return (f"{n} working day(s) from {start} to {end} ({_division(division)}; weekends and bank "
                    f"holidays excluded; start day not counted).{extra}")
        if not add_days:
            raise ValueError("give either end_date or add_days")
        if abs(int(add_days)) > 2000:
            raise ValueError("add_days is limited to ±2000")
        result = add_working_days(start, int(add_days), hols)
        return (f"{abs(int(add_days))} working day(s) {'after' if int(add_days) > 0 else 'before'} {start} is "
                f"{result.isoformat()} ({result.strftime('%A')}) in {_division(division)}.")
    except Exception as exc:
        return tool_error("uk_working_days", exc)


PLUGIN = Plugin(
    id="uk_bank_holidays",
    name="UK bank holidays & working days",
    icon="🇬🇧",
    description="Official gov.uk bank holidays and a working-day calculator for UK deadlines, notice "
                "periods and settlement dates (England & Wales, Scotland, Northern Ireland).",
    personas=("legal", "finance", "career"),
    tools=lambda _pid: [get_uk_bank_holidays, uk_working_days],
    sources={"get_uk_bank_holidays": ("gov.uk bank holidays", lambda a: "https://www.gov.uk/bank-holidays"),
             "uk_working_days": ("UK working-day calculation (gov.uk holidays)", lambda a: "https://www.gov.uk/bank-holidays")},
    labels={"get_uk_bank_holidays": "Checking gov.uk bank holidays",
            "uk_working_days": "Counting UK working days"},
)
