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
│   ├── app1.py          # Streamlit UI and image/video/webcam workflows
│   └── detection.py     # Shared severity and road-analysis rules
├── backend/
│   ├── main.py          # FastAPI application
│   └── routers/health.py# GET /api/health
├── database/
│   ├── connection.py    # SQLite engine and sessions
│   ├── models.py        # SQLAlchemy detection model
│   └── repository.py    # Insert, retrieval, GPS and duplicate queries
├── services/
│   ├── detector.py      # Cached YOLO model and inference service
│   ├── events.py        # GPS event records and webcam throttling
│   ├── gps.py           # Browser GPS capture and validation
│   └── pothole_map.py   # Folium map, markers and filters
├── assets/
│   └── alert.wav        # Audio alert sound
├── screenshots/
│   ├── home.png         # App homepage screenshot
│   └── demo.png         # Detection result screenshot
├── best.pt              # Trained YOLOv8 model weights
├── requirements.txt     # Project dependencies
├── tests/               # Automated map and database integration tests
└── .gitignore           # Git ignore rules
```

## 🏗️ Architecture

The application uses a hybrid architecture:

1. Streamlit renders the Home, Live Demo, GPS Map, and About pages.
2. `services/detector.py` owns one cached YOLO instance per process and is used
   by image, video, webcam, and FastAPI health checks.
3. `services/gps.py` requests browser geolocation only after user permission.
4. Webcam and manually GPS-associated image detections become event records.
5. `database/repository.py` validates and persists events to SQLite.
6. The GPS Map page reads only records with both valid latitude and longitude,
   then renders them with Folium and OpenStreetMap tiles.

Uploaded video frames are intentionally not assigned the current browser
location. A synchronized GPS track is required for accurate video mapping.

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

### Configuration

The default SQLite file is `data/pothole_events.db`. To use another database:

```powershell
$env:POTHOLE_DATABASE_URL = "sqlite:///C:/path/to/pothole_events.db"
```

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

### Interactive GPS map

Use the **GPS Map** navigation link (`?page=map`) to explore saved GPS-tagged
potholes on a Folium/OpenStreetMap map. Severity is shown with green (Minor),
orange (Moderate), and red (Severe) markers. Each popup lists the detection ID,
latitude, longitude, severity, confidence, timestamp, GPS accuracy, and source
type. Severity and date-range filters narrow the view, totals and per-severity
statistics update with the filters, and the current browser location is drawn
as a separate blue marker when available. Records without valid coordinates
are excluded so they can never appear as real map markers.

### Tests

```bash
python -m pytest tests -q
```

The test suite covers map rendering, marker colors and popups, severity/date
filters, missing-coordinate exclusion, database insertion/retrieval, and map
page behavior. Additional smoke checks should be run manually with a real
camera and browser because hardware and browser permission state cannot be
fully simulated by unit tests.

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
- The current FastAPI surface exposes health readiness only; the Streamlit app
  directly uses the shared detector and database services.
- No interactive routing, authority reporting workflow, or synchronized
  video-GPS track is implemented yet.

---

## 📄 License
This project is for educational purposes as part of an AI college project.