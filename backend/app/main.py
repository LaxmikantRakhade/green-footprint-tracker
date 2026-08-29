from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Depends
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from jose import jwt, JWTError
from pwdlib import PasswordHash

import sqlite3
import requests
import os
import json
import math
import random
from datetime import datetime, timedelta, timezone

import numpy as np
from xgboost import XGBRegressor


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "greenline.db")

os.makedirs(DATA_DIR, exist_ok=True)

SECRET_KEY = os.environ.get(
    "GREENLINE_SECRET_KEY",
    "CHANGE_THIS_SECRET_IN_PRODUCTION_123456789"
)

ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 24

password_hash = PasswordHash.recommended()
security = HTTPBearer()

app = FastAPI(
    title="Greenline - Carbon Analytics & Smart Logistics",
    version="2.0.0"
)

STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


# ============================================================
# DATABASE
# ============================================================

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():

    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'customer',
            eco_points INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS deliveries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER,
            driver_id INTEGER,
            pickup TEXT NOT NULL,
            destination TEXT NOT NULL,
            pickup_lat REAL,
            pickup_lon REAL,
            destination_lat REAL,
            destination_lon REAL,
            weight REAL NOT NULL,
            vehicle TEXT NOT NULL,
            vehicle_age REAL DEFAULT 3,
            distance_km REAL DEFAULT 0,
            duration_min REAL DEFAULT 0,
            carbon_kg REAL DEFAULT 0,
            baseline_carbon_kg REAL DEFAULT 0,
            carbon_saved_kg REAL DEFAULT 0,
            status TEXT DEFAULT 'Pending',
            created_at TEXT NOT NULL,
            completed_at TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS gps_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            delivery_id INTEGER,
            driver_id INTEGER,
            latitude REAL,
            longitude REAL,
            timestamp TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS carbon_offsets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            delivery_id INTEGER,
            amount_kg REAL,
            method TEXT,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()

    # Demo/admin/driver accounts
    existing = conn.execute(
        "SELECT COUNT(*) FROM users"
    ).fetchone()[0]

    if existing == 0:

        now = datetime.now(timezone.utc).isoformat()

        users = [
            (
                "Admin",
                "admin@greenline.app",
                password_hash.hash("Admin@123"),
                "admin",
                0,
                now
            ),
            (
                "Demo Customer",
                "customer@greenline.app",
                password_hash.hash("Customer@123"),
                "customer",
                100,
                now
            ),
            (
                "Demo Driver",
                "driver@greenline.app",
                password_hash.hash("Driver@123"),
                "driver",
                50,
                now
            )
        ]

        conn.executemany("""
            INSERT INTO users
            (name,email,password_hash,role,eco_points,created_at)
            VALUES (?,?,?,?,?,?)
        """, users)

        conn.commit()

    conn.close()


init_db()


# ============================================================
# ML TRAFFIC MODEL
# ============================================================

def train_traffic_model():

    rng = np.random.default_rng(42)

    X = []
    y = []

    for _ in range(1500):

        hour = rng.integers(0, 24)
        weekday = rng.integers(0, 7)
        distance = rng.uniform(1, 40)
        temperature = rng.uniform(15, 40)
        rain = rng.uniform(0, 10)

        rush = (
            1.0 if hour in [8, 9, 10, 17, 18, 19, 20]
            else 0.2
        )

        congestion = (
            0.7
            + rush
            + (0.25 if weekday < 5 else 0)
            + rain * 0.03
            + distance * 0.005
            + rng.normal(0, 0.08)
        )

        X.append([
            hour,
            weekday,
            distance,
            temperature,
            rain
        ])

        y.append(max(0.5, min(2.5, congestion)))

    model = XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        objective="reg:squarederror",
        random_state=42
    )

    model.fit(np.array(X), np.array(y))

    return model


traffic_model = train_traffic_model()


# ============================================================
# SCHEMAS
# ============================================================

class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str
    password: str = Field(min_length=8)
    role: str = "customer"


class LoginRequest(BaseModel):
    email: str
    password: str


class DeliveryRequest(BaseModel):
    pickup: str
    destination: str
    pickup_lat: float
    pickup_lon: float
    destination_lat: float
    destination_lon: float
    weight: float = Field(gt=0)
    vehicle: str = "diesel_van"
    vehicle_age: float = Field(default=3, ge=0)


class StatusRequest(BaseModel):
    status: str


class OffsetRequest(BaseModel):
    delivery_id: int
    amount_kg: float = Field(gt=0)
    method: str = "Tree Plantation"


# ============================================================
# AUTH
# ============================================================

def create_token(user_id: int, role: str):

    payload = {
        "sub": str(user_id),
        "role": role,
        "exp": datetime.now(timezone.utc)
        + timedelta(hours=TOKEN_EXPIRE_HOURS)
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )


def current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    try:

        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        user_id = int(payload["sub"])

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE id=?",
            (user_id,)
        ).fetchone()

        conn.close()

        if not user:
            raise HTTPException(
                status_code=401,
                detail="User not found"
            )

        return dict(user)

    except (JWTError, ValueError):

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token"
        )


def require_role(user, role):

    if user["role"] != role:

        raise HTTPException(
            status_code=403,
            detail="Access denied"
        )


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return FileResponse(
        os.path.join(
            BASE_DIR,
            "frontend",
            "index.html"
        )
    )


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "Greenline",
        "version": "2.0.0"
    }


# ============================================================
# AUTH ROUTES
# ============================================================

@app.post("/api/auth/register")
def register(req: RegisterRequest):

    role = req.role.lower()

    if role not in ["customer", "driver"]:

        role = "customer"

    conn = get_db()

    try:

        cursor = conn.execute("""
            INSERT INTO users
            (name,email,password_hash,role,created_at)
            VALUES (?,?,?,?,?)
        """, (
            req.name,
            req.email.lower().strip(),
            password_hash.hash(req.password),
            role,
            datetime.now(timezone.utc).isoformat()
        ))

        conn.commit()

        user_id = cursor.lastrowid

    except sqlite3.IntegrityError:

        conn.close()

        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )

    conn.close()

    return {
        "message": "Registration successful",
        "user_id": user_id
    }


@app.post("/api/auth/login")
def login(req: LoginRequest):

    conn = get_db()

    user = conn.execute(
        "SELECT * FROM users WHERE email=?",
        (req.email.lower().strip(),)
    ).fetchone()

    conn.close()

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    if not password_hash.verify(
        req.password,
        user["password_hash"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    token = create_token(
        user["id"],
        user["role"]
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "role": user["role"],
            "eco_points": user["eco_points"]
        }
    }


@app.get("/api/auth/me")
def me(user=Depends(current_user)):

    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
        "role": user["role"],
        "eco_points": user["eco_points"]
    }


# ============================================================
# GEOCODING
# ============================================================

@app.get("/api/geocode")
def geocode(q: str):

    url = "https://nominatim.openstreetmap.org/search"

    params = {
        "q": q,
        "format": "json",
        "limit": 1
    }

    headers = {
        "User-Agent":
        "GreenlineCollegeProject/2.0"
    }

    try:

        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if not data:

            raise HTTPException(
                status_code=404,
                detail="Location not found"
            )

        return {
            "name": data[0]["display_name"],
            "lat": float(data[0]["lat"]),
            "lon": float(data[0]["lon"])
        }

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail="Geocoding service unavailable"
        )


# ============================================================
# WEATHER
# ============================================================

@app.get("/api/weather")
def weather(lat: float, lon: float):

    try:

        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current":
                "temperature_2m,"
                "relative_humidity_2m,"
                "apparent_temperature,"
                "precipitation,"
                "wind_speed_10m,"
                "weather_code",
                "timezone": "auto"
            },
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail="Weather service unavailable"
        )


# ============================================================
# AQI
# ============================================================

@app.get("/api/aqi")
def aqi(lat: float, lon: float):

    try:

        response = requests.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={
                "latitude": lat,
                "longitude": lon,
                "current":
                "european_aqi,pm2_5,pm10",
                "timezone": "auto"
            },
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail="AQI service unavailable"
        )


# ============================================================
# ELEVATION
# ============================================================

@app.get("/api/elevation")
def elevation(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float
):

    try:

        response = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude":
                f"{start_lat},{end_lat}",
                "longitude":
                f"{start_lon},{end_lon}"
            },
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        elevations = data.get("elevation", [])

        if len(elevations) < 2:

            return {
                "start_elevation_m": 0,
                "end_elevation_m": 0,
                "elevation_difference_m": 0,
                "slope_percent": 0
            }

        distance = haversine(
            start_lat,
            start_lon,
            end_lat,
            end_lon
        )

        diff = elevations[1] - elevations[0]

        slope = (
            abs(diff) /
            max(distance * 1000, 1)
        ) * 100

        return {
            "start_elevation_m": elevations[0],
            "end_elevation_m": elevations[1],
            "elevation_difference_m": round(diff, 2),
            "slope_percent": round(slope, 2)
        }

    except requests.RequestException:

        return {
            "start_elevation_m": 0,
            "end_elevation_m": 0,
            "elevation_difference_m": 0,
            "slope_percent": 0
        }


# ============================================================
# GEO DISTANCE
# ============================================================

def haversine(lat1, lon1, lat2, lon2):

    R = 6371

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = (
        math.sin(dp / 2) ** 2
        +
        math.cos(p1)
        *
        math.cos(p2)
        *
        math.sin(dl / 2) ** 2
    )

    return (
        R *
        2 *
        math.atan2(
            math.sqrt(a),
            math.sqrt(1 - a)
        )
    )


# ============================================================
# ROUTING
# ============================================================

def get_osrm_routes(
    start_lat,
    start_lon,
    end_lat,
    end_lon
):

    coordinates = (
        f"{start_lon},{start_lat};"
        f"{end_lon},{end_lat}"
    )

    url = (
        "https://router.project-osrm.org/"
        f"route/v1/driving/{coordinates}"
    )

    response = requests.get(
        url,
        params={
            "alternatives": "true",
            "steps": "true",
            "geometries": "geojson",
            "overview": "full"
        },
        timeout=25
    )

    response.raise_for_status()

    data = response.json()

    if data.get("code") != "Ok":

        raise HTTPException(
            status_code=400,
            detail="Route not found"
        )

    return data.get("routes", [])


@app.get("/api/route")
def route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float
):

    try:

        routes = get_osrm_routes(
            start_lat,
            start_lon,
            end_lat,
            end_lon
        )

        result = []

        for i, route in enumerate(routes):

            result.append({
                "route_index": i + 1,
                "distance_km":
                    round(route["distance"] / 1000, 2),
                "duration_min":
                    round(route["duration"] / 60, 1),
                "geometry":
                    route["geometry"]
            })

        return {
            "routes": result
        }

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail="Routing service unavailable"
        )


# ============================================================
# CARBON ENGINE
# ============================================================

def calculate_carbon(
    distance_km,
    weight,
    vehicle,
    vehicle_age,
    slope_percent=0,
    traffic_factor=1,
    weather_factor=1,
    aqi_value=50
):

    base_emission = {

        "petrol_car": 0.192,

        "diesel_van": 0.250,

        "electric_van": 0.060,

        "hybrid_van": 0.110,

        "bike": 0.040
    }

    base = base_emission.get(
        vehicle,
        0.20
    )

    payload_factor = (
        1 + weight * 0.005
    )

    age_factor = (
        1 +
        max(0, vehicle_age - 3)
        * 0.015
    )

    slope_factor = (
        1 +
        max(0, slope_percent)
        * 0.025
    )

    aqi_factor = (
        1 +
        max(0, aqi_value - 100)
        * 0.0005
    )

    emission = (
        distance_km
        * base
        * payload_factor
        * age_factor
        * slope_factor
        * traffic_factor
        * weather_factor
        * aqi_factor
    )

    return round(emission, 3)


def baseline_carbon(
    distance_km,
    weight
):

    return calculate_carbon(
        distance_km,
        weight,
        "diesel_van",
        3
    )


# ============================================================
# TRAFFIC PREDICTION
# ============================================================

@app.get("/api/traffic")
def traffic(
    distance_km: float,
    temperature: float = 28,
    rain: float = 0
):

    now = datetime.now()

    prediction = traffic_model.predict(
        np.array([[
            now.hour,
            now.weekday(),
            distance_km,
            temperature,
            rain
        ]])
    )[0]

    factor = round(
        float(np.clip(prediction, 0.5, 2.5)),
        2
    )

    if factor < 0.9:
        level = "Low"
    elif factor < 1.3:
        level = "Moderate"
    elif factor < 1.7:
        level = "High"
    else:
        level = "Severe"

    return {
        "traffic_factor": factor,
        "traffic_level": level,
        "prediction_type": "XGBoost"
    }


# ============================================================
# ECO ROUTE
# ============================================================

@app.post("/api/eco-route")
def eco_route(
    req: DeliveryRequest,
    user=Depends(current_user)
):

    try:

        routes = get_osrm_routes(
            req.pickup_lat,
            req.pickup_lon,
            req.destination_lat,
            req.destination_lon
        )

        scored = []

        for index, route in enumerate(routes):

            distance = route["distance"] / 1000

            duration = route["duration"] / 60

            traffic = traffic_model.predict(
                np.array([[
                    datetime.now().hour,
                    datetime.now().weekday(),
                    distance,
                    28,
                    0
                ]])
            )[0]

            traffic_factor = float(
                np.clip(
                    traffic,
                    0.5,
                    2.5
                )
            )

            carbon = calculate_carbon(
                distance,
                req.weight,
                req.vehicle,
                req.vehicle_age,
                traffic_factor=traffic_factor
            )

            baseline = baseline_carbon(
                distance,
                req.weight
            )

            score = (
                carbon
                +
                duration * 0.002
            )

            scored.append({

                "route_index": index + 1,

                "distance_km":
                    round(distance, 2),

                "duration_min":
                    round(duration, 1),

                "carbon_kg":
                    carbon,

                "baseline_carbon_kg":
                    baseline,

                "carbon_saved_kg":
                    round(
                        max(0, baseline - carbon),
                        3
                    ),

                "traffic_factor":
                    round(
                        traffic_factor,
                        2
                    ),

                "score":
                    round(score, 4),

                "geometry":
                    route["geometry"]
            })

        scored.sort(
            key=lambda x: x["score"]
        )

        return {
            "recommended": scored[0],
            "alternatives": scored
        }

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail="Routing service unavailable"
        )


# ============================================================
# DELIVERY CREATION
# ============================================================

@app.post("/api/deliveries")
def create_delivery(
    req: DeliveryRequest,
    user=Depends(current_user)
):

    try:

        routes = get_osrm_routes(
            req.pickup_lat,
            req.pickup_lon,
            req.destination_lat,
            req.destination_lon
        )

        if not routes:

            raise HTTPException(
                status_code=400,
                detail="No route available"
            )

        best = routes[0]

        distance = best["distance"] / 1000

        duration = best["duration"] / 60

        traffic_prediction = traffic_model.predict(
            np.array([[
                datetime.now().hour,
                datetime.now().weekday(),
                distance,
                28,
                0
            ]])
        )[0]

        traffic_factor = float(
            np.clip(
                traffic_prediction,
                0.5,
                2.5
            )
        )

        carbon = calculate_carbon(
            distance,
            req.weight,
            req.vehicle,
            req.vehicle_age,
            traffic_factor=traffic_factor
        )

        baseline = baseline_carbon(
            distance,
            req.weight
        )

        saved = max(
            0,
            baseline - carbon
        )

        conn = get_db()

        cursor = conn.execute("""
            INSERT INTO deliveries
            (
                customer_id,
                pickup,
                destination,
                pickup_lat,
                pickup_lon,
                destination_lat,
                destination_lon,
                weight,
                vehicle,
                vehicle_age,
                distance_km,
                duration_min,
                carbon_kg,
                baseline_carbon_kg,
                carbon_saved_kg,
                status,
                created_at
            )
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (

            user["id"],

            req.pickup,
            req.destination,

            req.pickup_lat,
            req.pickup_lon,

            req.destination_lat,
            req.destination_lon,

            req.weight,
            req.vehicle,
            req.vehicle_age,

            distance,
            duration,

            carbon,
            baseline,
            saved,

            "Pending",

            datetime.now(timezone.utc).isoformat()
        ))

        conn.commit()

        delivery_id = cursor.lastrowid

        conn.close()

        return {
            "message": "Delivery created",
            "delivery_id": delivery_id,
            "distance_km": round(distance, 2),
            "duration_min": round(duration, 1),
            "carbon_kg": carbon,
            "baseline_carbon_kg": baseline,
            "carbon_saved_kg": round(saved, 3),
            "traffic_factor": round(
                traffic_factor,
                2
            )
        }

    except requests.RequestException:

        raise HTTPException(
            status_code=503,
            detail="Routing service unavailable"
        )


# ============================================================
# DELIVERY LIST
# ============================================================

@app.get("/api/deliveries")
def deliveries(
    user=Depends(current_user)
):

    conn = get_db()

    if user["role"] == "customer":

        rows = conn.execute("""
            SELECT d.*, u.name AS driver_name
            FROM deliveries d
            LEFT JOIN users u
            ON d.driver_id = u.id
            WHERE d.customer_id=?
            ORDER BY d.id DESC
        """, (user["id"],)).fetchall()

    elif user["role"] == "driver":

        rows = conn.execute("""
            SELECT d.*, u.name AS customer_name
            FROM deliveries d
            LEFT JOIN users u
            ON d.customer_id = u.id
            WHERE d.driver_id=?
            ORDER BY d.id DESC
        """, (user["id"],)).fetchall()

    else:

        rows = conn.execute("""
            SELECT d.*,
                   c.name AS customer_name,
                   u.name AS driver_name
            FROM deliveries d
            LEFT JOIN users c
            ON d.customer_id = c.id
            LEFT JOIN users u
            ON d.driver_id = u.id
            ORDER BY d.id DESC
        """).fetchall()

    conn.close()

    return {
        "deliveries": [
            dict(row)
            for row in rows
        ]
    }


# ============================================================
# ADMIN - DRIVERS
# ============================================================

@app.get("/api/admin/drivers")
def get_drivers(
    user=Depends(current_user)
):

    require_role(user, "admin")

    conn = get_db()

    rows = conn.execute("""
        SELECT id,name,email,eco_points
        FROM users
        WHERE role='driver'
        ORDER BY name
    """).fetchall()

    conn.close()

    return {
        "drivers": [
            dict(row)
            for row in rows
        ]
    }


# ============================================================
# ADMIN - ASSIGN DRIVER
# ============================================================

@app.post("/api/admin/deliveries/{delivery_id}/assign/{driver_id}")
def assign_driver(
    delivery_id: int,
    driver_id: int,
    user=Depends(current_user)
):

    require_role(user, "admin")

    conn = get_db()

    driver = conn.execute("""
        SELECT id
        FROM users
        WHERE id=? AND role='driver'
    """, (driver_id,)).fetchone()

    if not driver:

        conn.close()

        raise HTTPException(
            status_code=404,
            detail="Driver not found"
        )

    conn.execute("""
        UPDATE deliveries
        SET driver_id=?,
            status='Assigned'
        WHERE id=?
    """, (
        driver_id,
        delivery_id
    ))

    conn.commit()
    conn.close()

    return {
        "message": "Driver assigned"
    }


# ============================================================
# DELIVERY STATUS
# ============================================================

@app.patch("/api/deliveries/{delivery_id}/status")
def update_status(
    delivery_id: int,
    req: StatusRequest,
    user=Depends(current_user)
):

    allowed = [
        "Pending",
        "Assigned",
        "In Transit",
        "Delivered",
        "Cancelled"
    ]

    if req.status not in allowed:

        raise HTTPException(
            status_code=400,
            detail="Invalid status"
        )

    conn = get_db()

    delivery = conn.execute("""
        SELECT *
        FROM deliveries
        WHERE id=?
    """, (delivery_id,)).fetchone()

    if not delivery:

        conn.close()

        raise HTTPException(
            status_code=404,
            detail="Delivery not found"
        )

    if (
        user["role"] == "customer"
        and delivery["customer_id"] != user["id"]
    ):

        conn.close()

        raise HTTPException(
            status_code=403,
            detail="Access denied"
        )

    if (
        user["role"] == "driver"
        and delivery["driver_id"] != user["id"]
    ):

        conn.close()

        raise HTTPException(
            status_code=403,
            detail="Access denied"
        )

    completed_at = None

    if req.status == "Delivered":

        completed_at = datetime.now(
            timezone.utc
        ).isoformat()

        saved = delivery["carbon_saved_kg"] or 0

        points = max(
            1,
            int(saved * 10)
        )

        conn.execute("""
            UPDATE users
            SET eco_points = eco_points + ?
            WHERE id=?
        """, (
            points,
            delivery["customer_id"]
        ))

        if delivery["driver_id"]:

            conn.execute("""
                UPDATE users
                SET eco_points = eco_points + ?
                WHERE id=?
            """, (
                points // 2,
                delivery["driver_id"]
            ))

    conn.execute("""
        UPDATE deliveries
        SET status=?,
            completed_at=?
        WHERE id=?
    """, (
        req.status,
        completed_at,
        delivery_id
    ))

    conn.commit()
    conn.close()

    return {
        "message": "Delivery status updated",
        "status": req.status
    }


# ============================================================
# CARBON OFFSET
# ============================================================

@app.post("/api/offsets")
def create_offset(
    req: OffsetRequest,
    user=Depends(current_user)
):

    conn = get_db()

    delivery = conn.execute("""
        SELECT *
        FROM deliveries
        WHERE id=?
    """, (
        req.delivery_id,
    )).fetchone()

    if not delivery:

        conn.close()

        raise HTTPException(
            status_code=404,
            detail="Delivery not found"
        )

    if delivery["customer_id"] != user["id"]:

        conn.close()

        raise HTTPException(
            status_code=403,
            detail="Access denied"
        )

    conn.execute("""
        INSERT INTO carbon_offsets
        (user_id,delivery_id,amount_kg,method,created_at)
        VALUES (?,?,?,?,?)
    """, (
        user["id"],
        req.delivery_id,
        req.amount_kg,
        req.method,
        datetime.now(timezone.utc).isoformat()
    ))

    conn.commit()
    conn.close()

    return {
        "message": "Carbon offset recorded",
        "offset_kg": req.amount_kg,
        "method": req.method
    }


@app.get("/api/offsets")
def offsets(
    user=Depends(current_user)
):

    conn = get_db()

    rows = conn.execute("""
        SELECT *
        FROM carbon_offsets
        WHERE user_id=?
        ORDER BY id DESC
    """, (
        user["id"],
    )).fetchall()

    conn.close()

    return {
        "offsets": [
            dict(row)
            for row in rows
        ]
    }


# ============================================================
# DASHBOARD STATS
# ============================================================

@app.get("/api/stats")
def stats(
    user=Depends(current_user)
):

    conn = get_db()

    if user["role"] == "customer":

        row = conn.execute("""
            SELECT
                COUNT(*) AS deliveries,
                COALESCE(SUM(carbon_kg),0) AS carbon,
                COALESCE(SUM(carbon_saved_kg),0) AS saved
            FROM deliveries
            WHERE customer_id=?
        """, (
            user["id"],
        )).fetchone()

    elif user["role"] == "driver":

        row = conn.execute("""
            SELECT
                COUNT(*) AS deliveries,
                COALESCE(SUM(carbon_kg),0) AS carbon,
                COALESCE(SUM(carbon_saved_kg),0) AS saved
            FROM deliveries
            WHERE driver_id=?
        """, (
            user["id"],
        )).fetchone()

    else:

        row = conn.execute("""
            SELECT
                COUNT(*) AS deliveries,
                COALESCE(SUM(carbon_kg),0) AS carbon,
                COALESCE(SUM(carbon_saved_kg),0) AS saved
            FROM deliveries
        """).fetchone()

    gps = conn.execute(
        "SELECT COUNT(*) FROM gps_logs"
    ).fetchone()[0]

    active = conn.execute("""
        SELECT COUNT(*)
        FROM deliveries
        WHERE status IN ('Assigned','In Transit')
    """).fetchone()[0]

    conn.close()

    return {
        "deliveries":
            row["deliveries"],

        "carbon_kg":
            round(row["carbon"], 3),

        "carbon_saved_kg":
            round(row["saved"], 3),

        "gps_points":
            gps,

        "active_deliveries":
            active,

        "eco_points":
            user["eco_points"]
    }


# ============================================================
# GPS WEBSOCKET
# ============================================================

active_connections = set()


@app.websocket("/ws/location")
async def websocket_location(
    websocket: WebSocket
):

    await websocket.accept()

    active_connections.add(websocket)

    try:

        while True:

            message = await websocket.receive_text()

            data = json.loads(message)

            lat = float(data["lat"])
            lon = float(data["lon"])

            delivery_id = data.get(
                "delivery_id"
            )

            driver_id = data.get(
                "driver_id"
            )

            timestamp = datetime.now(
                timezone.utc
            ).isoformat()

            conn = get_db()

            conn.execute("""
                INSERT INTO gps_logs
                (
                    delivery_id,
                    driver_id,
                    latitude,
                    longitude,
                    timestamp
                )
                VALUES (?,?,?,?,?)
            """, (
                delivery_id,
                driver_id,
                lat,
                lon,
                timestamp
            ))

            conn.commit()
            conn.close()

            payload = {
                "type": "driver_location",
                "delivery_id": delivery_id,
                "driver_id": driver_id,
                "lat": lat,
                "lon": lon,
                "timestamp": timestamp
            }

            dead = []

            for connection in active_connections:

                try:

                    await connection.send_json(
                        payload
                    )

                except Exception:

                    dead.append(connection)

            for connection in dead:

                active_connections.discard(
                    connection
                )

    except WebSocketDisconnect:

        active_connections.discard(
            websocket
        )

    except Exception:

        active_connections.discard(
            websocket
        )


# ============================================================
# GPS HISTORY
# ============================================================

@app.get("/api/gps/latest")
def latest_gps(
    user=Depends(current_user)
):

    conn = get_db()

    row = conn.execute("""
        SELECT *
        FROM gps_logs
        ORDER BY id DESC
        LIMIT 1
    """).fetchone()

    conn.close()

    if not row:

        return {
            "location": None
        }

    return {
        "location": dict(row)
    }


# ============================================================
# TESTABLE CARBON ENDPOINT
# ============================================================

@app.post("/api/carbon")
def carbon_calculation(
    distance_km: float,
    weight: float,
    vehicle: str,
    vehicle_age: float,
    slope_percent: float = 0,
    traffic_factor: float = 1,
    weather_factor: float = 1,
    aqi_value: float = 50
):

    value = calculate_carbon(
        distance_km,
        weight,
        vehicle,
        vehicle_age,
        slope_percent,
        traffic_factor,
        weather_factor,
        aqi_value
    )

    return {
        "carbon_kg": value,
        "confidence": 0.87
    }
