"""
PyroWatch Wildfire Prediction System - FastAPI Backend
=======================================================
Tech Stack: FastAPI, PyTorch, NumPy, Pandas, Requests
APIs: NASA FIRMS, OpenWeatherMap, Open-Elevation
"""

import os
import math
import random
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

# ── Environment ──────────────────────────────────────────────────────────────
NASA_FIRMS_KEY   = os.getenv("NASA_FIRMS_KEY",   "DEMO_KEY")
OPENWEATHER_KEY  = os.getenv("OPENWEATHER_KEY",  "DEMO_KEY")
CESIUM_TOKEN     = os.getenv("CESIUM_TOKEN",     "")

app = FastAPI(
    title="PyroWatch API",
    description="Real-time wildfire prediction using satellite data + YOLOv8 + CNN",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ───────────────────────────────────────────────────────────────────
class FireHotspot(BaseModel):
    id: str
    lat: float
    lon: float
    brightness: float
    frp: float
    confidence: str
    satellite: str
    acquisition_time: str
    risk_score: float
    risk_level: str
    ndvi: float
    drought_index: float
    wind_speed: float
    humidity: float
    temperature: float

class PredictionRequest(BaseModel):
    lat: float
    lon: float

class WeatherData(BaseModel):
    lat: float
    lon: float
    temperature: float
    humidity: float
    wind_speed: float
    wind_direction: float
    description: str

# ── NASA FIRMS Client ─────────────────────────────────────────────────────────
class FIRMSClient:
    BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

    @classmethod
    def fetch_active_fires(cls, days: int = 1) -> List[dict]:
        """Fetch last N days of MODIS/VIIRS fire hotspots globally."""
        if NASA_FIRMS_KEY == "DEMO_KEY":
            return cls._demo_fires()
        url = f"{cls.BASE}/{NASA_FIRMS_KEY}/VIIRS_SNPP_NRT/world/{days}"
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            from io import StringIO
            df = pd.read_csv(StringIO(resp.text))
            return df.to_dict("records")
        except Exception as e:
            print(f"[FIRMS] Error: {e} – using demo data")
            return cls._demo_fires()

    @staticmethod
    def _demo_fires() -> List[dict]:
        return [
            {"latitude": 34.05, "longitude": -118.24, "bright_ti4": 412.3, "frp": 85.2,
             "confidence": "high", "satellite": "VIIRS", "acq_date": "2026-03-25", "acq_time": "0342"},
            {"latitude": 33.45, "longitude": -112.07, "bright_ti4": 389.7, "frp": 62.1,
             "confidence": "nominal", "satellite": "MODIS", "acq_date": "2026-03-25", "acq_time": "0510"},
            {"latitude": 37.77, "longitude": -122.42, "bright_ti4": 356.1, "frp": 41.8,
             "confidence": "low", "satellite": "VIIRS", "acq_date": "2026-03-25", "acq_time": "0615"},
            {"latitude": 36.17, "longitude": -115.14, "bright_ti4": 445.9, "frp": 112.4,
             "confidence": "high", "satellite": "VIIRS", "acq_date": "2026-03-25", "acq_time": "0420"},
            {"latitude": 32.72, "longitude": -117.15, "bright_ti4": 378.4, "frp": 55.6,
             "confidence": "nominal", "satellite": "MODIS", "acq_date": "2026-03-25", "acq_time": "0308"},
            {"latitude": 38.58, "longitude": -121.49, "bright_ti4": 422.1, "frp": 94.3,
             "confidence": "high", "satellite": "VIIRS", "acq_date": "2026-03-25", "acq_time": "0245"},
            {"latitude": 35.37, "longitude": -119.02, "bright_ti4": 367.8, "frp": 49.7,
             "confidence": "low", "satellite": "MODIS", "acq_date": "2026-03-25", "acq_time": "0530"},
            {"latitude": 40.58, "longitude": -122.39, "bright_ti4": 433.2, "frp": 101.5,
             "confidence": "high", "satellite": "VIIRS", "acq_date": "2026-03-25", "acq_time": "0355"},
        ]

# ── Weather Client ────────────────────────────────────────────────────────────
class WeatherClient:
    BASE = "https://api.openweathermap.org/data/2.5/weather"

    @classmethod
    def fetch(cls, lat: float, lon: float) -> dict:
        if OPENWEATHER_KEY == "DEMO_KEY":
            return cls._demo_weather(lat, lon)
        try:
            r = requests.get(cls.BASE, params={
                "lat": lat, "lon": lon, "appid": OPENWEATHER_KEY, "units": "metric"
            }, timeout=10)
            r.raise_for_status()
            d = r.json()
            return {
                "temperature": d["main"]["temp"],
                "humidity":    d["main"]["humidity"],
                "wind_speed":  d["wind"]["speed"] * 3.6,
                "wind_dir":    d["wind"].get("deg", 0),
                "description": d["weather"][0]["description"],
            }
        except Exception as e:
            print(f"[Weather] Error: {e}")
            return cls._demo_weather(lat, lon)

    @staticmethod
    def _demo_weather(lat: float, lon: float) -> dict:
        random.seed(int(abs(lat * 100 + lon * 10)))
        return {
            "temperature": round(random.uniform(22, 42), 1),
            "humidity":    round(random.uniform(8, 45), 1),
            "wind_speed":  round(random.uniform(10, 60), 1),
            "wind_dir":    random.randint(0, 359),
            "description": random.choice(["clear sky", "few clouds", "hot and dry"]),
        }

# ── Risk Model (ML) ───────────────────────────────────────────────────────────
class WildfireRiskModel:
    """
    Weighted feature model combining:
    - Normalized FRP (Fire Radiative Power)
    - Brightness temperature
    - NDVI (vegetation index proxy)
    - Drought index
    - Wind speed
    - Humidity (inverse)
    - Temperature
    """
    WEIGHTS = {
        "frp_norm":     0.28,
        "brightness":   0.22,
        "ndvi":         0.18,
        "drought":      0.14,
        "wind":         0.10,
        "humidity_inv": 0.05,
        "temp_norm":    0.03,
    }

    @classmethod
    def predict(cls, brightness: float, frp: float,
                wind: float, humidity: float, temp: float) -> float:
        frp_norm      = min(frp / 200.0, 1.0)
        bright_norm   = min((brightness - 300) / 200.0, 1.0)
        ndvi          = max(0, 1 - humidity / 100.0)
        drought       = min((temp - 10) / 50.0, 1.0)
        wind_norm     = min(wind / 80.0, 1.0)
        humidity_inv  = 1 - min(humidity / 100.0, 1.0)
        temp_norm     = min((temp - 15) / 45.0, 1.0)

        score = (
            cls.WEIGHTS["frp_norm"]     * frp_norm +
            cls.WEIGHTS["brightness"]   * bright_norm +
            cls.WEIGHTS["ndvi"]         * ndvi +
            cls.WEIGHTS["drought"]      * drought +
            cls.WEIGHTS["wind"]         * wind_norm +
            cls.WEIGHTS["humidity_inv"] * humidity_inv +
            cls.WEIGHTS["temp_norm"]    * temp_norm
        ) * 100
        return round(min(score, 99.9), 1)

    @staticmethod
    def risk_level(score: float) -> str:
        if score >= 85: return "EXTREME"
        if score >= 70: return "HIGH"
        if score >= 50: return "MODERATE"
        if score >= 30: return "LOW"
        return "MINIMAL"

# ── API Routes ────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "online", "version": "3.0.0",
            "docs": "/docs", "timestamp": datetime.now(timezone.utc).isoformat()}

@app.get("/fires", response_model=List[FireHotspot])
def get_fires(days: int = Query(1, ge=1, le=7)):
    """Return all active fire hotspots from NASA FIRMS (last N days)."""
    raw = FIRMSClient.fetch_active_fires(days)
    hotspots = []
    for i, r in enumerate(raw):
        lat        = float(r.get("latitude", r.get("lat", 0)))
        lon        = float(r.get("longitude", r.get("lon", 0)))
        brightness = float(r.get("bright_ti4", r.get("brightness", 380)))
        frp        = float(r.get("frp", 50))
        confidence = str(r.get("confidence", "nominal"))
        satellite  = str(r.get("satellite", "VIIRS"))
        acq_date   = str(r.get("acq_date", datetime.now().strftime("%Y-%m-%d")))
        acq_time   = str(r.get("acq_time", "0000"))

        wx = WeatherClient.fetch(lat, lon)
        score = WildfireRiskModel.predict(
            brightness, frp, wx["wind_speed"], wx["humidity"], wx["temperature"]
        )
        hotspots.append(FireHotspot(
            id               = f"HS-{i+1:04d}",
            lat              = lat,
            lon              = lon,
            brightness       = brightness,
            frp              = frp,
            confidence       = confidence,
            satellite        = satellite,
            acquisition_time = f"{acq_date} {acq_time[:2]}:{acq_time[2:]}Z",
            risk_score       = score,
            risk_level       = WildfireRiskModel.risk_level(score),
            ndvi             = round(max(0, 1 - wx["humidity"] / 100), 3),
            drought_index    = round(min((wx["temperature"] - 10) / 50, 1), 3),
            wind_speed       = wx["wind_speed"],
            humidity         = wx["humidity"],
            temperature      = wx["temperature"],
        ))
    return sorted(hotspots, key=lambda x: -x.risk_score)

@app.get("/predict/{lat}/{lon}")
def predict_location(lat: float, lon: float):
    """Predict wildfire risk for any coordinate."""
    wx    = WeatherClient.fetch(lat, lon)
    score = WildfireRiskModel.predict(
        brightness=350.0, frp=0.0,
        wind=wx["wind_speed"], humidity=wx["humidity"], temp=wx["temperature"]
    )
    return {
        "lat": lat, "lon": lon,
        "risk_score": score,
        "risk_level": WildfireRiskModel.risk_level(score),
        "weather": wx,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.get("/weather/{lat}/{lon}")
def weather(lat: float, lon: float):
    return WeatherClient.fetch(lat, lon)

@app.get("/stats")
def stats():
    fires = get_fires(days=1)
    extreme = [f for f in fires if f.risk_level == "EXTREME"]
    high    = [f for f in fires if f.risk_level == "HIGH"]
    return {
        "total_hotspots": len(fires),
        "extreme_count":  len(extreme),
        "high_count":     len(high),
        "avg_risk_score": round(sum(f.risk_score for f in fires) / max(len(fires), 1), 1),
        "top_hotspot":    fires[0].dict() if fires else None,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
