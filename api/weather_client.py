import os
import requests
from dotenv import load_dotenv

load_dotenv()


def _get_api_key():
    """Check st.secrets first (Streamlit Cloud), then fall back to os.getenv (local)."""
    try:
        import streamlit as st
        return st.secrets.get("OPENWEATHER_API_KEY")
    except Exception:
        pass
    return os.getenv("OPENWEATHER_API_KEY")


class WeatherClient:
    BASE_URL = "http://api.openweathermap.org/data/2.5"

    def __init__(self, api_key=None):
        self.api_key = api_key or _get_api_key()
        if not self.api_key:
            raise ValueError(
                "API Key not found. Set OPENWEATHER_API_KEY in .env (local) "
                "or Streamlit Cloud Secrets (deployed)."
            )

    # ── Public ──────────────────────────────────────────────────────────────

    def get_weather_by_city(self, city_name: str):
        """Fetch current weather + 5-day/3-hour forecast by city name."""
        params = {"q": city_name, "appid": self.api_key, "units": "metric"}
        current = self._fetch_current(params)
        forecast = self._fetch_forecast(params)
        tz = current.get("timezone", 0)
        for item in forecast:
            item["timezone"] = tz
        return current, forecast

    def get_weather_by_coords(self, lat: float, lon: float):
        """Fetch current weather + 5-day/3-hour forecast by coordinates."""
        params = {"lat": lat, "lon": lon, "appid": self.api_key, "units": "metric"}
        current = self._fetch_current(params)
        forecast = self._fetch_forecast(params)
        tz = current.get("timezone", 0)
        for item in forecast:
            item["timezone"] = tz
        return current, forecast

    # ── Private ─────────────────────────────────────────────────────────────

    def _fetch_current(self, params: dict) -> dict:
        resp = requests.get(f"{self.BASE_URL}/weather", params=params, timeout=10)
        resp.raise_for_status()
        return self._parse(resp.json())

    def _fetch_forecast(self, params: dict) -> list:
        resp = requests.get(f"{self.BASE_URL}/forecast", params=params, timeout=10)
        resp.raise_for_status()
        return [self._parse(item) for item in resp.json().get("list", [])]

    def _parse(self, data: dict) -> dict:
        """Normalise a raw OWM response dict."""
        visibility_km = data.get("visibility", 10_000) / 1_000.0
        return {
            "city":         data.get("name", "Unknown"),
            "temp":         data.get("main", {}).get("temp"),
            "humidity":     data.get("main", {}).get("humidity"),
            "pressure":     data.get("main", {}).get("pressure"),
            "wind_speed":   data.get("wind", {}).get("speed"),
            "visibility_km": visibility_km,
            "condition":    data.get("weather", [{}])[0].get("main", "Unknown"),
            "description":  data.get("weather", [{}])[0].get("description", ""),
            "timestamp":    data.get("dt"),
            "dt_txt":       data.get("dt_txt", ""),
            "timezone":     data.get("timezone", 0),
        }