import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app


client = TestClient(app)


def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


def test_login():

    response = client.post(
        "/api/auth/login",
        json={
            "email": "customer@greenline.app",
            "password": "Customer@123"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert "access_token" in data


def test_carbon():

    response = client.post(
        "/api/carbon",
        params={
            "distance_km": 10,
            "weight": 5,
            "vehicle": "diesel_van",
            "vehicle_age": 3
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["carbon_kg"] > 0


def test_traffic():

    response = client.get(
        "/api/traffic",
        params={
            "distance_km": 10
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert "traffic_factor" in data

    assert data["prediction_type"] == "XGBoost"
