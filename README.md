# 🚧 RoadGuard AI — AI Pothole Detection and Safe Navigation

An AI-powered real-time pothole detection system built with YOLOv8 and Streamlit. 
The system detects, classifies, and analyzes potholes from images, videos, 
and live webcam feeds with intelligent road condition assessment.

---

## 🌐 Live Demo
🔗 [Click here to view the app](https://ai-pothole-detection-system.streamlit.app/)

---

## 📸 Screenshots

| Home Screen | Detection Result |
|---|---|
| ![Home](screenshots/home.png) | ![Demo](screenshots/demo.png) |

---

## ✨ Features

- 🖼️ **Multiple Input Modes** — Image, Video, and Live Webcam support
- 🔍 **Real-time Pothole Detection** — Powered by custom trained YOLOv8 model
- 📊 **Pothole Classification** — Classifies each pothole as:
  - 🟢 Minor
  - 🟡 Moderate
  - 🔴 Severe
- 🔢 **Pothole Counter** — Counts total potholes detected in frame
- 🛣️ **Road Condition Assessment** — Rates overall road as Poor / Moderate / Good
- 🚗 **Speed Suggestion** — Recommends ideal driving speed based on road condition
- 🔊 **Audio Alert** — Plays alert sound when pothole is detected
- 📦 **Bounding Boxes** — Visual markers with confidence scores on detections
- 📍 **Browser GPS Capture** — Requests permission and displays current coordinates and accuracy
- **Interactive GPS Map** — OpenStreetMap markers colored by severity, with popups, filters, statistics, and a separate current-location marker
- **Public pothole reports** — Separate Pending/Verified/Resolved workflow, optional image and GPS, duplicate candidates, analytics, and CSV export

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 (Ultralytics) | Object detection model |
| Streamlit | Web application framework |
| OpenCV | Image & video processing |
| PyTorch | Deep learning backend |
| Custom Dataset | Self-annotated pothole dataset |

---

## 🧠 Model Details

- **Architecture** → YOLOv8
- **Training** → Custom trained on self-annotated road dataset
- **Dataset** → Custom pothole training data bundled separately from the runtime
- **Output** → Pothole bounding boxes with confidence scores; Minor/Moderate/Severe
  are derived from relative bounding-box area by `app/detection.py`, not separate
  YOLO classes

---

## 📂 Project Structure

```
AI_POTHOLE_DETECTION/
├── app/
│   ├── app1.py                  # Streamlit routes and detection workflows
│   ├── auth.py                  # USER/ADMIN accounts, bcrypt, signed sessions
│   ├── detection.py             # Shared severity and road-analysis rules
│   ├── email.py                 # Optional SMTP notifications
│   ├── notifications.py         # Persistent notification event creation
│   └── ui/
│       ├── admin_dashboard.py   # Admin review, repair evidence, audit view
│       ├── complaint_timeline.py# Shared complaint audit timeline
│       ├── contributions.py     # User points and badges
│       ├── notification_center.py # Read/unread notification center
│       ├── public_analytics.py  # Aggregate-only public analytics
│       └── results.py           # Detection results and complaint links
├── backend/
│   ├── main.py                  # FastAPI application
│   └── routers/health.py        # GET /api/health
├── database/
│   ├── connection.py            # SQLite engine, sessions, migrations
│   ├── models.py                # Detection, complaint, user, audit models
│   ├── complaint_repository.py  # Complaint persistence and queries
│   ├── repository.py            # Detection/session persistence and GPS queries
│   └── report_repository.py     # Separate public report persistence
├── services/
│   ├── admin_complaint_service.py # Admin status workflow and audit logs
│   ├── audit_service.py         # Complaint history
│   ├── complaint_evidence.py    # Original, annotated, repair evidence
│   ├── complaint_service.py     # Complaints from real detections
│   ├── contribution_service.py  # Points and badges
│   ├── detector.py              # Cached YOLO model and inference service
│   ├── duplicate_detection_service.py # Nearby complaint candidates
│   ├── events.py                # GPS event records and webcam throttling
│   ├── notification_service.py  # Recipient-scoped notification queries
│   ├── priority_service.py      # Rule-based complaint priority
│   ├── public_analytics_service.py # Aggregate-only analytics
│   ├── gps.py                   # Browser GPS capture and validation
│   ├── pothole_map.py           # Folium detection map, markers and filters
│   └── reporting.py             # Public report validation and analytics
├── assets/
│   └── alert.wav                # Audio alert sound
├── best.pt                      # Trained YOLOv8 model weights
├── requirements.txt             # Project dependencies
├── tests/                       # Unit, UI, and integration tests
│   └── test_phase7_integration.py # Complete system integration suite
└── .gitignore                   # Git ignore rules
```

## 🏗️ Architecture

The application uses a hybrid architecture:

1. Streamlit renders the Home, Live Demo, GPS Map, Reports, Safe Routes, History,
   User Dashboard, Admin Dashboard, Complaints, Notifications, Contributions,
   Public Analytics, and About pages.
2. `services/detector.py` owns one cached YOLO instance per process and is used
   by image, video, webcam, and FastAPI health checks.
3. `services/gps.py` requests browser geolocation only after user permission.
4. Webcam and manually GPS-associated image detections become event records.
5. `database/repository.py` validates and persists events to SQLite.
6. The GPS Map page reads only records with both valid latitude and longitude,
   then renders them with Folium and OpenStreetMap tiles.
7. The Reports page writes public submissions to `pothole_reports`, separate
   from AI detections, and only authorized reviewers can progress report status.

Uploaded video frames are intentionally not assigned the current browser
location. A synchronized GPS track is required for accurate video mapping.

### Phase 7 final deliverables

- **Project structure:** all Streamlit pages, UI components, services, database
  modules, and the complete integration test module are listed above.
- **Database schema:** users, detection sessions, detections, complaints,
  notifications, audit logs, and public reports with non-destructive migrations.
- **Authentication:** bcrypt password hashing, signed sessions, USER/ADMIN roles,
  protected pages, and environment/secrets-based admin bootstrap.
- **User dashboard:** personalized detection workspace, complaint history,
  contributions, notifications, and complaint status detail.
- **Admin dashboard:** complaint queue, filters, detail view, repair evidence,
  status workflow, public updates, audit history, and admin creation.
- **Complaint workflow:** complaints are created only from persisted AI
  detections, with evidence, GPS/manual location, duplicate candidates, rule-based
  priority, and generated complaint IDs.
- **Notification system:** persistent new-complaint and status notifications with
  recipient-scoped read/unread state and an optional e-mail wrapper.
- **Testing report:** `tests/test_phase7_integration.py` plus the phase-specific
  suites verify the complete flow end to end.
- **README:** setup, run, configuration, workflow rules, and testing coverage are
  documented here.

---

## ⚙️ How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/imakash45/AI-Pothole-Detection-System.git
cd AI-Pothole-Detection-System
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
python -m streamlit run app/app1.py
```

**5. Run the FastAPI backend in a second terminal (optional)**
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Verify the backend:
```bash
curl http://127.0.0.1:8000/api/health
```

The Streamlit UI currently uses the shared detector and database services
directly; the FastAPI service is a separate health/API foundation for future
backend endpoints.

### FastAPI endpoints

The FastAPI backend exposes:

- `GET /api/health`
- `GET /api/detections`
- `POST /api/detections`
- `GET /api/detections/{id}`
- `GET /api/detections/history`
- `GET /api/gps/status`
- `POST /api/gps/location`
- `GET /api/map/potholes`
- `GET /api/analytics/summary`

Detection creation uses Pydantic validation. GPS coordinates must be within
latitude/longitude ranges, GPS accuracy must be non-negative, and paired
latitude/longitude values must be provided together. Invalid requests return
HTTP 422, missing detections return HTTP 404, and detector initialization
failures return HTTP 503.

### Configuration

The default SQLite file is `data/pothole_events.db`. To use another database:

```powershell
$env:POTHOLE_DATABASE_URL = "sqlite:///C:/path/to/pothole_events.db"
```

Public report duplicate candidates use a configurable Haversine distance. The
default matching radius is 25 meters:

```powershell
$env:POTHOLE_REPORT_DUPLICATE_RADIUS_M = "25"
```

Reviewer status changes are disabled unless a server-side shared password is
configured. Do not commit the password or expose it in client-side code:

```powershell
$env:POTHOLE_REPORT_REVIEW_PASSWORD = "set-a-long-random-secret"
$env:POTHOLE_REPORT_REVIEWER = "road-authority-reviewer"
```

This password is a basic review gate for the legacy public Reports page, not
individual account authentication. Complaint workflow accounts are configured
with the following environment variables or equivalent `st.secrets` values:

```powershell
$env:AUTH_SESSION_SECRET = "set-a-long-random-session-secret"
$env:ADMIN_EMAIL = "admin@example.com"
$env:ADMIN_PASSWORD = "set-a-strong-admin-password"
$env:ADMIN_NAME = "Road Authority Admin"
$env:ADMIN_MOBILE = "0000000000"
$env:POTHOLE_COMPLAINT_MEDIA_DIR = "C:/path/to/complaint-evidence"
```

Optional SMTP notifications read `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, and
`SMTP_PASS` from the environment, or the `smtp` section of `st.secrets`. E-mail
is best-effort and is skipped when configuration is incomplete.

Do not commit model weights, database files, secrets, or credentials.

### Browser location requirements

On the Live Demo page, click **Allow location access** to explicitly request
the browser Geolocation API. Browsers allow geolocation on `localhost` and
HTTPS origins; ordinary insecure remote HTTP origins are generally blocked.
The browser or device must provide location data, which may come from GPS,
Wi-Fi, cellular, or another operating-system location provider. A laptop does
not need dedicated GPS hardware, but accuracy may be lower without it.

Permission denial, unavailable location, invalid browser data, and timeout are
reported in the GPS panel. The current browser location is displayed only in
the current Streamlit session and is not automatically associated with uploaded
images or videos.

### Detection database

The application persists pothole events in SQLite using SQLAlchemy. The
default database is `data/pothole_events.db`; set
`POTHOLE_DATABASE_URL` to use another SQLite URL. Records include detection
metadata, optional GPS coordinates, GPS accuracy, location source, road
condition, risk level, status, session ID, object class, bounding box,
frame/image dimensions, video timestamp, recommended speed, original filename,
and optional media references. Events without GPS retain null location fields.

Nearby GPS records can be identified with a configurable Haversine radius for
review, but records are never merged automatically.

### Detection history and session summaries

Each detection event is persisted independently while belonging to a processing
session. Session summaries store frame count, total detections, Minor/Moderate/
Severe counts, road condition, risk level, recommended speed, timestamps, source,
and original filename. Image, video, and webcam runs receive separate session
IDs.

Webcam and video events use event throttling and bounding-box overlap tracking,
so repeated frames do not create repeated database records for the same visible
event. Video processing stores individual accepted detections with frame number
and video timestamp, while the separate session summary provides aggregate
statistics. Detections with unavailable GPS remain persisted with null location
fields.

### GPS track integration

The Video page accepts optional GPX or CSV GPS tracks. CSV tracks require
`timestamp`, `latitude`, and `longitude` columns; optional columns include
`accuracy` or `accuracy_m`. GPX tracks use `<trkpt lat="" lon="">` points and
`<time>` timestamps.

Each accepted video detection is associated only with the nearest track point
inside the configured maximum time gap. The track-to-video offset and maximum
accuracy can be configured in the UI. GPS is never inferred from the current
browser location for uploaded video frames.

Detection records preserve `gps_timestamp` and `location_verified`. Location
sources are `Browser GPS`, `Manually associated location`,
`Imported GPS track`, or `Unavailable`.

### Detection history

The **History** page reads directly from the existing SQLite
`pothole_detections` and `detection_sessions` tables. It provides date, severity,
source, session ID, GPS availability, and Detection ID filters; individual
record details; session summaries; severity totals; and UTF-8 CSV export.
The export is generated only from the currently filtered records and does not
create or duplicate database records.

### Interactive GPS map

Use the **GPS Map** navigation link (`?page=map`) to explore saved GPS-tagged
potholes on a Folium/OpenStreetMap map. Severity is shown with green (Minor),
orange (Moderate), and red (Severe) markers. Each popup lists the detection ID,
latitude, longitude, severity, confidence, timestamp, GPS accuracy, and source
type. Severity and date-range filters narrow the view, totals and per-severity
statistics update with the filters, and the current browser location is drawn
as a separate blue marker when available. Records without valid coordinates
are excluded so they can never appear as real map markers.

The map supports marker clustering, an optional pothole-density heat layer,
GPS accuracy filtering, date/severity filtering, and low/medium/high road-risk
statistics. Use **Refresh map data** to reload newly persisted database
records without restarting Streamlit. The current browser location is always
shown separately and no routing is generated.

### Safe route recommendation

The **Safe Routes** page accepts source and destination names, geocodes them
with public OpenStreetMap Nominatim data, and retrieves alternative routes
from OSRM. Saved GPS-tagged potholes within a configurable route corridor are
associated with each route.

Route risk combines confidence-weighted severity and pothole density.
Recommendation ranking uses 75% recorded risk and 25% relative distance,
because shortest distance alone is not a safety measure. Routes with no nearby
records are marked as having low *recorded* risk only; road sections without
database detections are explicitly unsurveyed and cannot be treated as verified
safe.

### Explainable road-risk analysis

`app/detection.py` calculates a configurable 0–100 road-risk score from:

- Relative bounding-box severity: Minor, Moderate, or Severe
- Detection confidence
- Pothole count/density in the analyzed frame or segment
- Optional repeated GPS location count

The default thresholds categorize scores below 35 as Low, 35–69.9 as
Moderate, and 70 or above as High. Low, Moderate, and High risk map to
documented speed recommendations of 60, 40, and 20 km/h.

Bounding-box area is not physical depth or dimension measurement. It is only
a relative frame-area indicator for severity classification.

### Public pothole reporting and analytics

The **Reports** page stores community submissions in the separate
`pothole_reports` SQLite table; it never creates or modifies rows in
`pothole_detections`. A report may include a decoded image (stored under
`data/reports/` with an application-generated filename), browser GPS, manual
coordinates, or no location. GPS coordinates are range-validated, and absent
GPS remains NULL. Uploaded report images are limited to 10 MB and are decoded
before storage.

Reports are submitted as **Pending** and follow the authorized review workflow
**Pending → Verified → Resolved**, with **Rejected** available for canonical
reports and their linked submissions. Status changes require
`POTHOLE_REPORT_REVIEW_PASSWORD`; the server stores reviewer label and review
timestamp.

Nearby GPS-tagged submissions within `POTHOLE_REPORT_DUPLICATE_RADIUS_M` are
linked automatically to the earliest valid report as a canonical report. Every
citizen submission keeps its original report ID, timestamp, image file, GPS
data, and verification history. Missing or invalid GPS never triggers an
automatic merge. The authorized review section shows consolidated evidence,
citizen submission counts, unlinked nearby candidates, and any linked
complaint. Complaints are never auto-created, auto-resolved, or closed by a
report merge; an existing complaint linked to the canonical report only gains
supporting report references.

Report history and CSV export include report status, review data, canonical
report ID, duplicate flag, and linked report count. Severity counts are
explicitly reporter-assessed. The road-priority heatmap uses only GPS-tagged
Verified/Resolved canonical reports and shows a transparent score based on
reported severity and report density; it is not an AI detection, a physical
road-condition measurement, or proof that unreported roads are safe. Public
reports remain separate from AI detections even after verification.

The report-priority score groups points rounded to four decimal places and is
`min(100, 20 × severity-weight total + 10 × (report count − 1))`, where Minor,
Moderate, and Severe have weights 1, 2, and 3. Scores under 30 are Low, 30–59
are Moderate, and 60 or higher are High. This is a triage heuristic for public
reports, not a measured road-risk score.

The reviewer secret is a shared-password gate, not multi-user authentication.
FastAPI exposes read-only report detail and reviewer-protected consolidated
evidence endpoints; submission, merge, and review remain available through
Streamlit.

### Complaint priority and duplicate rules

AI-detected complaints use a **documented rule-based priority score**, not an
AI-generated prediction. Points are: Severe +35 / Moderate +20 / Minor +8 for
severity; detection confidence >=0.90 +20, >=0.75 +14, >=0.60 +8, otherwise +2;
potholes in the detection session 5+ +15, 3+ +10, 2+ +5; similar verified
reports 3+ +15, 1+ +8; and location quality +15 for verified GPS within 10 m,
+10 for verified GPS or within 25 m, +5 for text location only. The capped score
is classified as **High Priority** at 65+, **Medium Priority** at 35+, otherwise
**Low Priority**. Medium is stored as `Normal` to remain compatible with the
existing complaint workflow. Thresholds can be overridden with
`POTHOLE_HIGH_PRIORITY_MIN` and `POTHOLE_MEDIUM_PRIORITY_MIN`.

Complaint submission checks active complaints within
`POTHOLE_DUPLICATE_RADIUS_KM` (default `0.5`) and `POTHOLE_DUPLICATE_LOOKBACK_DAYS`
(default `30`). Nearby active complaints with matching city/road when available
are displayed as possible duplicates with their IDs, distance, and status. The
user must confirm that a report is genuinely different to continue; nearby
coordinates alone never cause automatic rejection. Rejected complaints are
excluded from duplicate candidates.

### Tests

```bash
python -m pytest tests -q
```

Current result: **123 passed**.

The test suite covers detection history, GPS, maps, routing, public report
persistence and validation, duplicate candidate matching, canonical report
merging and evidence preservation, reviewer status transitions, image handling,
report analytics, CSV export, authentication,
USER/ADMIN authorization, notification delivery, contributions, audit history,
rule-based priority, repair evidence, secure configuration, and SQLite
persistence.

The Phase 7 integration suite adds end-to-end coverage for registration,
login/logout, invalid credentials, admin access, user/admin RBAC, image/video/
webcam detection workflows, complaints created from real detection records,
admin status changes, recipient-scoped notifications, cross-user denials,
evidence validation, engine-restart persistence, and Streamlit rerun behavior.
Detection tests stub only the model and camera boundaries; YOLO logic, the
severity/road-analysis rules, and `best.pt` are unchanged.

Manual smoke checks are still recommended with a real camera and browser because
hardware and browser permission state cannot be fully simulated by tests.

### Webcam event location

Before starting the webcam, capture a valid browser location. Pothole events
then keep confidence, severity, UTC timestamp, source type, GPS accuracy, and
the live GPS coordinates in the current Streamlit session. Repeated detections
with overlapping bounding boxes are throttled for three seconds so the same
visible pothole is not recorded on every frame.

If GPS is denied, unavailable, times out, or exceeds the configured accuracy
limit, webcam detection continues and events are explicitly marked as
location-unavailable rather than GPS-tagged. Uploaded image association is
opt-in through its manual checkbox. Uploaded video frames are never assigned
the current GPS location; synchronized GPS-track support is reserved for a
future phase.

The captured camera/device position is only an approximation of a pothole's
location. A pothole visible ahead may be physically distant from the camera,
and this phase does not estimate distance, driving direction, or road
projection.

### Known limitations

- Browser GPS depends on permission, device location services, and the
  browser's accuracy estimate; a laptop may not have dedicated GPS hardware.
- Webcam events store the camera/device location as an approximate association,
  not the exact pothole position in front of the vehicle.
- Uploaded videos do not receive the current GPS location frame-by-frame.
- The Streamlit app uses the shared detector and database services directly;
  FastAPI is a separate health/API foundation.
- The public **Reports** page still uses a shared server-side review password;
  authenticated USER/ADMIN accounts and audit logs primarily apply to the
  complaint workflow, while report merge actions add report-scoped audit rows.
- Public report submission, merge, and review are available in Streamlit;
  FastAPI only exposes read-only report detail and reviewer-protected evidence.
- Image, video, and webcam integration tests stub the model and camera inputs,
  so they verify workflow wiring rather than real-world visual conditions.

---

## 📄 License
This project is for educational purposes as part of an AI college project.