"""Venue weather from Open-Meteo (free, no key): live 'current' samples during matches,
hourly archive values for past matches. Venues are geocoded once (UEFA GPS first, then Open-Meteo geocoding)."""
from __future__ import annotations

import logging
from datetime import timedelta

from .. import bus, db, linker, net

log = logging.getLogger("openpitch.weather")

FIELDS = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "dew_point_2m", "precipitation", "rain",
          "snowfall", "weather_code", "cloud_cover", "surface_pressure", "wind_speed_10m", "wind_direction_10m",
          "wind_gusts_10m", "is_day"]

WMO = {0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Rime fog", 51: "Light drizzle",
       53: "Drizzle", 55: "Dense drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
       67: "Heavy freezing rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Light showers",
       81: "Showers", 82: "Violent showers", 85: "Snow showers", 86: "Heavy snow showers", 95: "Thunderstorm",
       96: "Thunderstorm, hail", 99: "Thunderstorm, heavy hail"}


ISO2 = {"england": "GB", "scotland": "GB", "wales": "GB", "northern ireland": "GB", "united kingdom": "GB", "ireland": "IE",
        "austria": "AT", "azerbaijan": "AZ", "belgium": "BE", "czechia": "CZ", "czech republic": "CZ", "france": "FR",
        "germany": "DE", "greece": "GR", "italy": "IT", "netherlands": "NL", "norway": "NO", "portugal": "PT", "slovakia": "SK",
        "spain": "ES", "turkiye": "TR", "turkey": "TR", "denmark": "DK", "switzerland": "CH", "croatia": "HR", "serbia": "RS",
        "ukraine": "UA", "cyprus": "CY", "kazakhstan": "KZ", "poland": "PL", "sweden": "SE", "hungary": "HU", "romania": "RO",
        "bulgaria": "BG", "israel": "IL", "slovenia": "SI", "moldova": "MD", "belarus": "BY", "georgia": "GE", "armenia": "AM",
        "finland": "FI", "iceland": "IS", "lithuania": "LT", "latvia": "LV", "estonia": "EE", "albania": "AL", "kosovo": "XK",
        "north macedonia": "MK", "bosnia and herzegovina": "BA", "bosnia-herzegovina": "BA", "montenegro": "ME",
        "luxembourg": "LU", "malta": "MT", "andorra": "AD", "san marino": "SM", "gibraltar": "GI", "faroe islands": "FO",
        "russia": "RU", "liechtenstein": "LI"}


def _iso2(country: str | None) -> str | None:
    if not country:
        return None
    import unicodedata
    k = unicodedata.normalize("NFKD", country).encode("ascii", "ignore").decode().lower().strip()
    return ISO2.get(k)


async def venue_coords(match_key: int):
    m = db.query("SELECT venue_id, venue_name, venue_city, venue_country, stadium_lat, stadium_lon FROM matches WHERE match_key=?", (match_key,))
    if not m:
        return None
    m = m[0]
    if m.get("stadium_lat") is not None:
        return m["stadium_lat"], m["stadium_lon"]
    if m.get("venue_id"):
        v = db.query("SELECT lat, lon FROM venues WHERE venue_id=?", (m["venue_id"],))
        if v and v[0].get("lat") is not None:
            return v[0]["lat"], v[0]["lon"]
    city = m.get("venue_city")
    if not city:
        return None
    cc = _iso2(m.get("venue_country"))
    params = {"name": city, "count": 10, "language": "en", "format": "json"}
    if cc:
        params["countryCode"] = cc
    data = await net.get_json("https://geocoding-api.open-meteo.com/v1/search", "open-meteo", params=params)
    res = (data or {}).get("results") or []
    if cc:
        res = [r for r in res if r.get("country_code") == cc]
    elif m.get("venue_country"):  # unknown country name: refuse a result from another country rather than guess
        want = m["venue_country"].lower()
        res = [r for r in res if want in (r.get("country") or "").lower() or (r.get("country") or "").lower() in want]
    if not res:
        return None
    lat, lon = res[0]["latitude"], res[0]["longitude"]
    if m.get("venue_id"):
        db.upsert("venues", [{"venue_id": m["venue_id"], "lat": lat, "lon": lon, "geo_source": "open-meteo-geocoding-city"}])
    return lat, lon


async def sample_live(match_key: int) -> dict | None:
    c = await venue_coords(match_key)
    if not c:
        return None
    data = await net.get_json("https://api.open-meteo.com/v1/forecast", "open-meteo",
                              params={"latitude": c[0], "longitude": c[1], "current": ",".join(FIELDS), "timezone": "UTC"})
    cur = (data or {}).get("current")
    if not cur:
        return None
    row = _row(match_key, cur, c, "live")
    row["captured_at"] = db.now_iso()
    db.upsert("weather", [row], merge=False)
    bus.publish("weather", [row])
    return row


async def backfill(match_key: int) -> int:
    """Hourly values from kickoff -1h to +3h for a past match."""
    m = db.query("SELECT date_start FROM matches WHERE match_key=?", (match_key,))
    if not m or not m[0]["date_start"]:
        return 0
    c = await venue_coords(match_key)
    if not c:
        return 0
    ko = linker.parse_ts(m[0]["date_start"])
    day0, day1 = (ko - timedelta(hours=1)).date().isoformat(), (ko + timedelta(hours=3)).date().isoformat()
    data = None
    if (linker.parse_ts(db.now_iso()) - ko).days < 85:  # forecast API keeps ~92 days of past data
        data = await net.get_json("https://api.open-meteo.com/v1/forecast", "open-meteo", params={
            "latitude": c[0], "longitude": c[1], "hourly": ",".join(FIELDS), "start_date": day0, "end_date": day1, "timezone": "UTC"})
    if not data or "hourly" not in data:
        data = await net.get_json("https://archive-api.open-meteo.com/v1/archive", "open-meteo", params={
            "latitude": c[0], "longitude": c[1], "hourly": ",".join(f for f in FIELDS if f != "is_day"),
            "start_date": day0, "end_date": day1, "timezone": "UTC"})
    h = (data or {}).get("hourly")
    if not h:
        return 0
    rows = []
    lo, hi = ko - timedelta(hours=1), ko + timedelta(hours=3)
    for i, t in enumerate(h.get("time", [])):
        ts = linker.parse_ts(t)
        if lo <= ts <= hi:
            vals = {f: (h.get(f) or [None] * (i + 1))[i] for f in FIELDS if f in h}
            row = _row(match_key, {**vals, "time": t}, c, "hourly")
            row["captured_at"] = ts.strftime("%Y-%m-%dT%H:%M:%S.000Z")
            rows.append(row)
    db.upsert("weather", rows, merge=False)
    return len(rows)


def _row(match_key: int, v: dict, coords, kind: str) -> dict:
    return {"match_key": match_key, "sample_type": kind, "observed_at": v.get("time"),
            "lat": coords[0], "lon": coords[1],
            "temperature_c": v.get("temperature_2m"), "apparent_temperature_c": v.get("apparent_temperature"),
            "humidity_pct": v.get("relative_humidity_2m"), "dew_point_c": v.get("dew_point_2m"),
            "precipitation_mm": v.get("precipitation"), "rain_mm": v.get("rain"), "snowfall_cm": v.get("snowfall"),
            "weather_code": v.get("weather_code"), "weather": WMO.get(v.get("weather_code")),
            "cloud_cover_pct": v.get("cloud_cover"), "pressure_hpa": v.get("surface_pressure"),
            "wind_speed_kmh": v.get("wind_speed_10m"), "wind_direction_deg": v.get("wind_direction_10m"),
            "wind_gusts_kmh": v.get("wind_gusts_10m"), "is_day": v.get("is_day")}
