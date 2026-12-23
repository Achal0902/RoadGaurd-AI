"""Browser geolocation and reverse-geocoded address service for the Streamlit interface."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time

import streamlit as st

from services.geocoding import reverse_geocode
from services.gps_validation import GpsLocation, validate_gps_coordinates

_COMPONENT_DIR = Path(__file__).with_name("gps_component")
_COMPONENT = st.components.v2.component(
    "roadguard_ai_gps",
    html=(_COMPONENT_DIR / "index.html").read_text(encoding="utf-8"),
    css=(_COMPONENT_DIR / "styles.css").read_text(encoding="utf-8"),
    js=(_COMPONENT_DIR / "main.js").read_text(encoding="utf-8"),
)

_STATE_KEY = "gps_capture"
_LAST_VIEW_KEY = "gps_capture_last_view"


def _last_view() -> dict[str, object]:
    saved = st.session_state.get(_LAST_VIEW_KEY) or {}
    return {"coords": saved.get("coords"), "address": saved.get("address")}


def _mount_component(data: dict[str, object]):
    if data.get("status") in {"success", "address_unavailable"}:
        st.session_state[_LAST_VIEW_KEY] = {
            "coords": data.get("coords"),
            "address": data.get("address"),
        }
    return _COMPONENT(
        key=_STATE_KEY,
        data={"render_id": time.monotonic_ns(), **data},
        on_fix_change=lambda: None,
        on_status_change=lambda: None,
    )


def capture_gps_location(
    max_accuracy_m: float = 50.0, *, refresh_address: bool = False
) -> GpsLocation | None:
    """Request browser GPS, resolve its address, and return a validated location."""
    component_state = st.session_state.get(_STATE_KEY) or {}
    raw_fix = component_state.get("fix")
    status_event = component_state.get("status")
    status_at = status_event.get("sent_at_ms", 0) if isinstance(status_event, dict) else 0
    fix_at = raw_fix.get("sent_at_ms", 0) if isinstance(raw_fix, dict) else 0
    if (
        isinstance(status_event, dict)
        and status_event.get("status") in {"permission_denied", "error"}
        and status_at >= fix_at
    ):
        _mount_component(
            {
                "status": status_event["status"],
                "message": status_event.get("message"),
                **_last_view(),
            }
        )
        if status_event["status"] == "permission_denied":
            st.error("Location permission denied.")
        else:
            st.error(status_event.get("message") or "Unable to determine browser location.")
        return None

    if not raw_fix:
        _mount_component({"status": "idle", **_last_view()})
        st.caption("GPS status: not captured. Allow location access before webcam detection.")
        return None

    try:
        if isinstance(raw_fix, str):
            raw_fix = json.loads(raw_fix)
        location = validate_gps_coordinates(
            raw_fix["latitude"],
            raw_fix["longitude"],
            raw_fix["accuracy_m"],
            raw_fix["timestamp_ms"],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        _mount_component(
            {
                "status": "error",
                "message": f"GPS data could not be validated: {exc}",
                **_last_view(),
            }
        )
        st.error(f"GPS data could not be validated: {exc}")
        return None

    force = refresh_address or bool(raw_fix.get("refresh"))
    with st.spinner("Fetching address…"):
        address = reverse_geocode(location.latitude, location.longitude, force=force)
    location = replace(location, address=address)
    _mount_component(
        {
            "status": "success" if address is not None else "address_unavailable",
            "coords": {
                "latitude": location.latitude,
                "longitude": location.longitude,
                "accuracy_m": location.accuracy_m,
                "timestamp": location.timestamp,
            },
            "address": address.to_dict() if address is not None else None,
        }
    )
    if address is None:
        st.warning("Unable to retrieve address.")
    if location.accuracy_m is not None and location.accuracy_m > max_accuracy_m:
        st.warning(
            f"GPS accuracy is {location.accuracy_m:.1f} m, above the configured "
            f"maximum of {max_accuracy_m:.1f} m. Detection will continue without "
            "a GPS-tagged event."
        )
        return None
    return location


def render_gps_capture(max_accuracy_m: float = 50.0) -> GpsLocation | None:
    """Render browser GPS capture and return the validated session location."""
    with st.container():
        st.markdown("#### 📍 Current Browser Location")
        max_accuracy_m = st.number_input(
            "Maximum accepted GPS accuracy (meters)",
            min_value=1.0,
            max_value=10000.0,
            value=float(max_accuracy_m),
            step=1.0,
            help="Events are GPS-tagged only when browser accuracy is at or below this value.",
        )
        location = capture_gps_location(max_accuracy_m)
        st.caption(
            "GPS is captured only after permission is granted. It is not automatically "
            "attached to uploaded video frames."
        )
        return location


def legacy_gps_html() -> str:
    """Return the previous standalone GPS UI for reference/testing only."""
    return r"""
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, sans-serif; color: #c8c8c8; background: #1e1e22; }
  .gps-card { border: 1px solid #2e2e2e; border-radius: 12px; padding: 14px 16px; }
  .gps-title { color: #e67e22; font-size: .9rem; font-weight: 700; margin-bottom: 6px; }
  .gps-note { color: #999; font-size: .74rem; line-height: 1.45; margin-bottom: 10px; }
  .gps-status { font-size: .8rem; margin: 8px 0; }
  .gps-values { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; }
  .gps-value { background: #252529; border-radius: 8px; padding: 8px; }
  .gps-label { color: #888; font-size: .62rem; text-transform: uppercase; letter-spacing: 1px; }
  .gps-number { color: #e8e8e8; font-family: monospace; font-size: .78rem; margin-top: 4px; word-break: break-word; }
  button { background: #e67e22; border: 0; border-radius: 7px; color: #111; cursor: pointer; font-weight: 700; padding: 8px 13px; }
  button:disabled { cursor: wait; opacity: .6; }
  @media (max-width: 700px) { .gps-values { grid-template-columns: repeat(2, 1fr); } }
</style>
<div class="gps-card">
  <div class="gps-title">📍 Current Browser Location</div>
  <div class="gps-note">
    Location is requested only after you press the button. Coordinates are
    captured from the browser Geolocation API and are not linked to uploaded
    images or videos automatically.
  </div>
  <button id="gps-request" type="button">Allow location access</button>
  <div id="gps-status" class="gps-status">Permission status: not requested</div>
  <div class="gps-values">
    <div class="gps-value"><div class="gps-label">Latitude</div><div id="gps-lat" class="gps-number">—</div></div>
    <div class="gps-value"><div class="gps-label">Longitude</div><div id="gps-lon" class="gps-number">—</div></div>
    <div class="gps-value"><div class="gps-label">Accuracy</div><div id="gps-accuracy" class="gps-number">—</div></div>
    <div class="gps-value"><div class="gps-label">Timestamp</div><div id="gps-time" class="gps-number">—</div></div>
  </div>
</div>
<script>
(() => {
  const button = document.getElementById("gps-request");
  const status = document.getElementById("gps-status");
  const lat = document.getElementById("gps-lat");
  const lon = document.getElementById("gps-lon");
  const accuracy = document.getElementById("gps-accuracy");
  const timestamp = document.getElementById("gps-time");

  const setStatus = (message, color = "#c8c8c8") => {
    status.textContent = message;
    status.style.color = color;
  };

  const showError = (error) => {
    const messages = {
      1: "Permission denied. Allow location access in browser settings and try again.",
      2: "Location unavailable. Check device location services or network access.",
      3: "Location request timed out. Try again.",
    };
    setStatus(messages[error.code] || "Unable to determine browser location.", "#f87171");
  };

  const showLocation = (position) => {
    const coords = position.coords;
    const values = [coords.latitude, coords.longitude, coords.accuracy, position.timestamp];
    if (!values.every(Number.isFinite) ||
        coords.latitude < -90 || coords.latitude > 90 ||
        coords.longitude < -180 || coords.longitude > 180 ||
        coords.accuracy < 0) {
      setStatus("Invalid location data received from the browser.", "#f87171");
      return;
    }
    lat.textContent = coords.latitude.toFixed(6);
    lon.textContent = coords.longitude.toFixed(6);
    accuracy.textContent = `${coords.accuracy.toFixed(1)} m`;
    timestamp.textContent = new Date(position.timestamp).toISOString();
    setStatus("Location permission granted; current location captured.", "#22c55e");
  };

  const updatePermissionStatus = () => {
    if (!navigator.permissions || !navigator.permissions.query) return;
    navigator.permissions.query({ name: "geolocation" }).then((permission) => {
      setStatus(`Permission status: ${permission.state}`);
      permission.onchange = () => setStatus(`Permission status: ${permission.state}`);
    }).catch(() => {});
  };

  button.addEventListener("click", () => {
    if (!navigator.geolocation) {
      setStatus("Geolocation is unavailable in this browser.", "#f87171");
      return;
    }
    button.disabled = true;
    setStatus("Requesting location permission…", "#f59e0b");
    navigator.geolocation.getCurrentPosition(showLocation, showError, {
      enableHighAccuracy: true,
      timeout: 10000,
      maximumAge: 0,
    });
    window.setTimeout(() => { button.disabled = false; }, 10500);
  });

  updatePermissionStatus();
})();
</script>
"""
