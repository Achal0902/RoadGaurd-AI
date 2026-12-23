# RoadGuard AI - Project Inventory

Updated: 20 Nov 2026

This file lists what is actually implemented in the code.

## 1. Run commands

```
cd F:\pannu\AI-Pothole-Detection-System
venv\Scripts\activate
python -m streamlit run app/app1.py
```

Backend (optional, second terminal):

```
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Tests:

```
python -m pytest tests -q
```

First-time setup:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Architecture

- Streamlit UI: app/app1.py, 7 pages
- FastAPI backend: backend/main.py, 9 endpoints
- Shared layers: services/ and database/
- Persistence: SQLite at data/pothole_events.db
- Model: best.pt (YOLOv8, 6.2 MB)

## 3. Streamlit pages

Pages are selected with the URL parameter ?page=<id>.

| page id | Sidebar label | Purpose |
|---|---|---|
| home | Home | Hero, stats, how it works, features |
| demo | Detection Studio | Image / video / webcam detection, GPS, dashboard |
| map | GPS Map | Folium map, filters, heatmap, clusters |
| routes | Safe Routes | Nominatim + OSRM, safest route recommendation |
| reports | Community Reports | Submit, review, duplicate candidates, analytics |
| history | Detection History | Filters, session summaries, CSV export |
| about | About Project | Objective, tools, future scope |

## 4. File-wise details

### app/

- app1.py: main Streamlit app, all 7 pages, inference loops, dashboard, persistence
- detection.py: Detection and RoadAnalysis types, classify_severity, calculate_road_risk, run_analysis
- ui/components.py: render_sidebar and presentation helpers
- ui/design_system.py: injects global CSS
- ui/styles/theme.css: dark theme, responsive layout

### backend/

- main.py: FastAPI app, CORS, 5 routers, DetectorError -> HTTP 503
- schemas.py: Pydantic validation, GPS pair checks
- dependencies.py: detector injection
- services.py: in-process GPS state, history, map, analytics
- routers/: health.py, gps.py, detections.py, map.py, analytics.py

### database/

- models.py: 3 tables (see section 6)
- connection.py: DB URL override, engine, initialize_database
- repository.py: insert_detection, sessions, filters, nearby candidates
- report_repository.py: create_report, status workflow

### services/

- detector.py: cached YOLO singleton, predict, boxes_to_detections
- events.py: PotholeEvent, bbox IoU, duplicate-frame throttling
- gps.py and gps_component/index.html: browser Geolocation component
- gps_validation.py: coordinate range checks
- gps_track.py: GPX/CSV track parsing, nearest point by video time
- pothole_map.py: Folium map, markers, heatmap, filters
- safe_routing.py: geocoding, OSRM routes, risk scoring
- reporting.py: report validation, image storage, review password, CSV
- history.py: history shaping, stats, CSV export

### tests/

9 test files covering storage, GPS, history, FastAPI, maps, app map page, routing, risk analysis, public reports.

## 5. FastAPI endpoints

- GET /api/health
- GET /api/gps/status
- POST /api/gps/location
- GET /api/detections
- POST /api/detections
- GET /api/detections/history
- GET /api/detections/{id}
- GET /api/map/potholes
- GET /api/analytics/summary

## 6. Database tables

SQLite file: data/pothole_events.db

| Table | Columns | Rows now | Purpose |
|---|---|---|---|
| pothole_detections | 29 | 38 | each detection event |
| detection_sessions | 14 | 3 | run summaries |
| pothole_reports | 14 | 0 | public reports, separate from AI detections |

## 7. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| POTHOLE_DATABASE_URL | data/pothole_events.db | DB path override |
| POTHOLE_REPORT_DUPLICATE_RADIUS_M | 25 | duplicate radius in meters |
| POTHOLE_REPORT_REVIEW_PASSWORD | empty | review gate, empty disables review |
| POTHOLE_REPORT_REVIEWER | authorized-reviewer | reviewer label |

PowerShell example:

```
$env:POTHOLE_REPORT_REVIEW_PASSWORD = "apna-secret"
```

## 8. Assets and config

- best.pt: trained model weights
- assets/alert.wav: alert sound
- requirements.txt: 11 dependencies
- packages.txt: Streamlit Cloud system packages
- runtime.txt: Python 3.11.9
- README.md: full guide
- CURRENT_IMPLEMENTATION.md: old document, not current

## 9. Severity and risk logic

- YOLO detects only the pothole class.
- Severity from relative box area: below 0.005 Minor, 0.005 to 0.025 Moderate, above 0.025 Severe.
- Risk score 0 to 100 from severity weights, confidence, density and repeated locations.
- Risk level: below 35 Low, 35 to 69.9 Moderate, 70 or above High.
- Speed: Low 60, Moderate 40, High 20 km/h.
- Audio alert fires only when condition becomes Poor, with 3 second cooldown.

## 10. Current gaps

- Several old rule-based functions in detection.py are unused.
- Some helpers such as accumulate_analysis and legacy_gps_html are unused.
- FastAPI GPS state is process-local, not stored in SQLite.
- One declared index is missing from the live DB.
- The 95%+ accuracy claim has no evaluation artifacts in the repo.
- runtime.txt pins Python 3.11.9 while the local venv is Python 3.13.

## 11. Summary

Streamlit UI with 7 pages, FastAPI with 9 endpoints, YOLOv8 detector, SQLite with 3 tables, GPS/map/routes/reports/history, and tests are all implemented. Remaining work is doc cleanup, dead code removal, and small DB fixes.
