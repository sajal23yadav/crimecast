"""HTTP API and a Leaflet map.

Endpoints: /risk (scored cells), /plan (patrol plan as GeoJSON),
/backtest (last evaluation), /audit, /healthz, /metrics.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse

from ..config import PATHS, Paths

_MAP_HTML = """<!doctype html><meta charset=utf-8><title>CrimeCast</title>
<link rel=stylesheet href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<style>body{margin:0;font:14px system-ui,sans-serif}#map{height:72vh}
.bar{padding:10px 14px;background:#111;color:#eee;display:flex;gap:16px;align-items:center}
.bar b{color:#fff}input{width:120px}#stats{padding:10px 14px;color:#333}</style>
<div class=bar><b>CrimeCast</b> <span id=month></span>
 <label>coverage <input id=cov type=range min=1 max=20 value=5> <span id=covv>5%</span></label>
 <span id=count></span></div><div id=map></div><div id=stats></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<script>
const map=L.map('map').setView([52.48,-1.90],12);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
 {attribution:'&copy; OpenStreetMap'}).addTo(map);
let layer=L.layerGroup().addTo(map);
function colour(v,max){const t=Math.min(1,v/(max||1));
 return `rgb(${Math.round(60+195*t)},${Math.round(130-110*t)},${Math.round(180-150*t)})`;}
async function load(){const cov=document.getElementById('cov').value/100;
 document.getElementById('covv').textContent=(cov*100).toFixed(0)+'%';
 const r=await fetch('/risk?coverage='+cov);if(!r.ok){document.getElementById('stats')
  .textContent='no model yet - run: python -m crimecast prepare';return;}
 const d=await r.json();layer.clearLayers();
 const max=Math.max(...d.cells.map(c=>c.score));
 d.cells.forEach(c=>L.circleMarker([c.lat,c.lon],{radius:5,weight:0,
  fillOpacity:.75,fillColor:colour(c.score,max)})
  .bindPopup(`<b>${c.cell_id}</b><br>risk ${c.score.toFixed(3)}<br>last month ${c.y}`)
  .addTo(layer));
 if(d.cells.length)map.fitBounds(d.cells.map(c=>[c.lat,c.lon]),{maxZoom:14});
 document.getElementById('month').textContent='forecast month '+d.month;
 document.getElementById('count').textContent=d.cells.length+' cells';
 document.getElementById('stats').textContent=
  'Showing the highest-risk '+(cov*100).toFixed(0)+'% of cells. '+
  'Risk is modelled from recorded crime only.';}
document.getElementById('cov').addEventListener('change',load);load();
</script>"""


def create_app(paths: Paths = PATHS) -> FastAPI:
    app = FastAPI(
        title="CrimeCast",
        version="0.1.0",
        description="Next-month crime risk forecasting and patrol allocation.",
    )
    state: dict = {"rm": None, "started": time.time()}
    counters: dict[str, float] = defaultdict(float)

    def risk_map():
        if state["rm"] is None:
            if not Path(paths.features).exists():
                raise HTTPException(503, f"no features at {paths.features}; run prepare first")
            from ..pipeline import RiskMap

            state["rm"] = RiskMap(paths).fit()
        return state["rm"]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _MAP_HTML

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "ok": Path(paths.features).exists(),
            "uptime_s": round(time.time() - state["started"], 1),
        }

    @app.get("/risk")
    def risk(coverage: float = Query(0.05, gt=0, le=1.0)) -> dict:
        rm = risk_map()
        counters["crimecast_risk_requests_total"] += 1
        top = rm.top(coverage)
        return {
            "month": rm.latest_month(),
            "target": rm.target,
            "coverage": coverage,
            "cells": [
                {
                    "cell_id": r.cell_id,
                    "lon": float(r.lon),
                    "lat": float(r.lat),
                    "score": float(r.score),
                    "y": int(r.y),
                }
                for _, r in top.iterrows()
            ],
        }

    @app.get("/plan")
    def plan(
        coverage: float = Query(0.05, gt=0, le=1.0), separation: int = Query(0, ge=0, le=10)
    ) -> dict:
        from ..allocate import dispersed, top_k

        rm = risk_map()
        scored = rm.score_latest()
        budget = max(1, int(coverage * len(scored)))
        s = scored["score"].to_numpy()
        p = dispersed(scored, s, budget, separation) if separation else top_k(scored, s, budget)
        counters["crimecast_plan_requests_total"] += 1
        return p.to_geojson()

    @app.get("/backtest")
    def backtest() -> dict:
        f = paths.reports / "backtest_summary.csv"
        if not f.exists():
            raise HTTPException(404, "no backtest yet; run `crimecast backtest`")
        return {"summary": pd.read_csv(f).to_dict(orient="records")}

    @app.get("/audit")
    def audit() -> dict:
        f = paths.reports / "audit.json"
        if not f.exists():
            raise HTTPException(404, "no audit yet; run `crimecast audit`")
        return json.loads(f.read_text())

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return "\n".join(f"{k} {v}" for k, v in sorted(counters.items())) + "\n"

    return app
