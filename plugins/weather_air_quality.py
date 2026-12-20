"""Plugin: weather, UV and air quality forecast (Open-Meteo, free, no key).

Useful to the Healthcare assistant (heat, UV and pollution advice for asthma, COPD, heart
conditions, outdoor exercise) and the Career assistant (commute / on-site work planning).
"""

from __future__ import annotations

from langchain_core.tools import tool

from advisor.plugins import Plugin
from advisor.tools.common import http_get_json, require_text, tool_error

GEO = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"


def aqi_band(aqi: float | None) -> str:
    """European AQI bands (EEA)."""
    if aqi is None:
        return "unknown"
    for limit, band in ((20, "good"), (40, "fair"), (60, "moderate"), (80, "poor"), (100, "very poor")):
        if aqi <= limit:
            return band
    return "extremely poor"


@tool
def get_weather_and_air_quality(location: str, days: int = 3) -> str:
    """Weather forecast (temperature, rain chance, UV index) plus current air quality (European AQI,
    PM2.5) for a city or place name. Use for health advice that depends on heat, UV or pollution,
    or for planning outdoor activity. `days` = 1-7.
    """
    try:
        location = require_text(location, "location", 100)
        days = max(1, min(int(days), 7))
        geo = http_get_json(GEO, {"name": location, "count": 1, "language": "en", "format": "json"})
        if not geo.get("results"):
            return f"No place called '{location}' was found. Try adding the country."
        g = geo["results"][0]
        lat, lon = g["latitude"], g["longitude"]
        fc = http_get_json(FORECAST, {"latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": days,
                                      "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
                                               "uv_index_max"})
        d = fc["daily"]
        lines = [f"- {d['time'][i]}: {d['temperature_2m_min'][i]}–{d['temperature_2m_max'][i]} °C, "
                 f"rain chance {d['precipitation_probability_max'][i]}%, UV max {d['uv_index_max'][i]}"
                 for i in range(len(d["time"]))]
        try:
            aq = http_get_json(AIR, {"latitude": lat, "longitude": lon, "current": "european_aqi,pm2_5"})["current"]
            air = (f"Air quality now: European AQI {aq.get('european_aqi')} ({aqi_band(aq.get('european_aqi'))}), "
                   f"PM2.5 {aq.get('pm2_5')} µg/m³.")
        except Exception:
            air = "Air quality: unavailable right now."
        place = ", ".join(x for x in (g.get("name"), g.get("admin1"), g.get("country")) if x)
        return f"Forecast for {place} (source: Open-Meteo):\n" + "\n".join(lines) + "\n" + air
    except Exception as exc:
        return tool_error("get_weather_and_air_quality", exc)


PLUGIN = Plugin(
    id="weather_air_quality",
    name="Weather, UV & air quality",
    icon="🌦️",
    description="Open-Meteo forecast with UV index and European air-quality index — for heat, UV and "
                "pollution-aware health advice and outdoor planning.",
    personas=("health", "career"),
    tools=lambda _pid: [get_weather_and_air_quality],
    sources={"get_weather_and_air_quality": ("Open-Meteo forecast & air quality",
                                              lambda a: "https://open-meteo.com/")},
    labels={"get_weather_and_air_quality": "Checking weather & air quality"},
)
