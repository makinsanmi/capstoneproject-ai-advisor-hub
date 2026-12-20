"""Plugin: currency conversion with official European Central Bank reference rates (Frankfurter API)."""

from __future__ import annotations

import datetime as dt
import re

from langchain_core.tools import tool

from advisor.plugins import Plugin
from advisor.tools.common import http_get_json, tool_error

API = "https://api.frankfurter.app"
_CODE = re.compile(r"^[A-Z]{3}$")


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str, date: str = "") -> str:
    """Convert money between currencies using European Central Bank reference rates (about 30
    major currencies, e.g. USD, EUR, GBP, JPY, INR, ZAR). Optional historical `date` (YYYY-MM-DD).
    Use for salary comparisons across countries and international investing questions.
    """
    try:
        f, t = from_currency.strip().upper(), to_currency.strip().upper()
        if not (_CODE.match(f) and _CODE.match(t)):
            raise ValueError("currencies must be 3-letter ISO codes, e.g. USD, GBP")
        amount = float(amount)
        if not 0 < amount < 1e12:
            raise ValueError("amount must be positive")
        when = "latest"
        if date:
            when = dt.date.fromisoformat(date[:10]).isoformat()
        if f == t:
            return f"{amount:,.2f} {f} = {amount:,.2f} {t}"
        data = http_get_json(f"{API}/{when}", {"amount": amount, "from": f, "to": t})
        value = data["rates"][t]
        rate = value / amount
        return (f"{amount:,.2f} {f} = {value:,.2f} {t} (ECB reference rate {rate:.4f}, date {data['date']}; "
                "source: Frankfurter/ECB). Banks and card providers add a margin of about 1-3%.")
    except Exception as exc:
        return tool_error("convert_currency", exc)


PLUGIN = Plugin(
    id="currency_converter",
    name="Currency converter (ECB rates)",
    icon="💱",
    description="Convert amounts between ~30 currencies with European Central Bank reference rates, "
                "including historical dates.",
    personas=("finance", "career"),
    tools=lambda _pid: [convert_currency],
    sources={"convert_currency": ("ECB reference rates (Frankfurter)", lambda a: "https://www.frankfurter.app/")},
    labels={"convert_currency": "Converting currency"},
)
