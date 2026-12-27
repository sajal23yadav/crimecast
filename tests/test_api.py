from fastapi.testclient import TestClient

from crimecast.service.api import create_app


def test_api(prepared):
    paths, _, _ = prepared
    client = TestClient(create_app(paths))
    assert client.get("/healthz").json()["ok"] is True
    assert "CrimeCast" in client.get("/").text

    r = client.get("/risk", params={"coverage": 0.05})
    assert r.status_code == 200
    body = r.json()
    assert body["cells"] and all({"lon", "lat", "score"} <= set(c) for c in body["cells"])

    p = client.get("/plan", params={"coverage": 0.02})
    assert p.status_code == 200 and p.json()["type"] == "FeatureCollection"

    assert client.get("/risk", params={"coverage": 2.0}).status_code == 422
    assert client.get("/backtest").status_code == 404  # none run yet
    assert "crimecast_risk_requests_total" in client.get("/metrics").text
