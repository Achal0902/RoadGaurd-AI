const instances = new Map();
const MIN_SEND_INTERVAL_MS = 2000;
const MIN_DISTANCE_M = 20;
const DEBOUNCE_MS = 400;
const EARTH_RADIUS_M = 6371000;
const MISSING = "—";

const distanceMeters = (a, b) => {
  const toRad = (deg) => (deg * Math.PI) / 180;
  const dLat = toRad(b.latitude - a.latitude);
  const dLon = toRad(b.longitude - a.longitude);
  const x =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(a.latitude)) * Math.cos(toRad(b.latitude)) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.sqrt(Math.min(1, x)));
};

const text = (root, id, value) => {
  const node = root.querySelector(id);
  if (node) node.textContent = value || MISSING;
};

const setStatus = (root, message, color) => {
  const node = root.querySelector("#rg-gps-status");
  if (!node) return;
  node.textContent = message;
  node.style.color = color || "var(--st-text-color, #c8c8c8)";
};

export default function (component) {
  const { data, key, parentElement, setStateValue } = component;
  const root = parentElement.querySelector(".rg-gps-card");
  if (!root) return;

  let state = instances.get(key);
  if (!state) {
    state = {
      watchId: null,
      lastSent: null,
      debounceTimer: null,
      localStatus: null,
      localStatusColor: null,
      latestCoords: null,
      lastRenderId: null,
    };
    instances.set(key, state);
  }

  if (data && data.render_id !== undefined && data.render_id !== state.lastRenderId) {
    state.localStatus = null;
    state.localStatusColor = null;
    state.lastRenderId = data.render_id;
  }

  const coords = (data && data.coords) || state.latestCoords;
  if (coords) {
    text(root, "#rg-gps-lat", Number(coords.latitude).toFixed(6));
    text(root, "#rg-gps-lon", Number(coords.longitude).toFixed(6));
    text(
      root,
      "#rg-gps-accuracy",
      coords.accuracy_m === null || coords.accuracy_m === undefined
        ? MISSING
        : `${Number(coords.accuracy_m).toFixed(1)} m`
    );
    text(
      root,
      "#rg-gps-time",
      coords.timestamp ? new Date(coords.timestamp).toISOString() : MISSING
    );
  }

  const address = (data && data.address) || {};
  const addressTargets = {
    full_address: "#rg-addr-full",
    house_number: "#rg-addr-house",
    road: "#rg-addr-road",
    locality: "#rg-addr-locality",
    city: "#rg-addr-city",
    district: "#rg-addr-district",
    state: "#rg-addr-state",
    country: "#rg-addr-country",
    postcode: "#rg-addr-postcode",
  };
  let hasAddress = false;
  root.querySelectorAll("[data-address-field]").forEach((row) => {
    const field = row.getAttribute("data-address-field");
    const value = address[field];
    const target = root.querySelector(addressTargets[field]);
    if (target) target.textContent = value || "";
    row.hidden = !value;
    if (value) hasAddress = true;
  });
  const addressSection = root.querySelector("#rg-gps-address");
  if (addressSection) addressSection.hidden = !hasAddress;

  if (state.localStatus) {
    setStatus(root, state.localStatus, state.localStatusColor);
  } else {
    const status = (data && data.status) || "idle";
    if (status === "success") {
      setStatus(root, "Location detected successfully.", "#22c55e");
    } else if (status === "address_unavailable") {
      setStatus(root, "Unable to retrieve address.", "#f59e0b");
    } else if (status === "permission_denied") {
      setStatus(root, "Location permission denied.", "#f87171");
    } else if (status === "error") {
      setStatus(root, (data && data.message) || "Unable to determine browser location.", "#f87171");
    } else if (status === "detecting") {
      setStatus(root, "Detecting location...", "#f59e0b");
    } else if (status === "loading_address") {
      setStatus(root, "Fetching address...", "#f59e0b");
    } else {
      setStatus(root, "Permission status: not requested", "#c8c8c8");
    }
  }

  const requestButton = root.querySelector("#rg-gps-request");
  const watchButton = root.querySelector("#rg-gps-watch");
  const refreshButton = root.querySelector("#rg-gps-refresh");

  const showError = (error) => {
    state.localStatus = null;
    state.localStatusColor = null;
    const messages = {
      1: "Location permission denied.",
      2: "Location unavailable. Check device location services or network access.",
      3: "Location request timed out. Try again.",
    };
    setStateValue("status", {
      status: error.code === 1 ? "permission_denied" : "error",
      message: messages[error.code] || "Unable to determine browser location.",
      sent_at_ms: Date.now(),
    });
    setStatus(root, messages[error.code] || "Unable to determine browser location.", "#f87171");
  };

  const emitLocation = (position, force) => {
    const c = position.coords;
    const values = [c.latitude, c.longitude, c.accuracy, position.timestamp];
    if (
      !values.every(Number.isFinite) ||
      c.latitude < -90 ||
      c.latitude > 90 ||
      c.longitude < -180 ||
      c.longitude > 180 ||
      c.accuracy < 0
    ) {
      state.localStatus = null;
      setStateValue("status", {
        status: "error",
        message: "Invalid location data received from the browser.",
        sent_at_ms: Date.now(),
      });
      setStatus(root, "Invalid location data received from the browser.", "#f87171");
      return;
    }
    state.latestCoords = {
      latitude: c.latitude,
      longitude: c.longitude,
      accuracy_m: c.accuracy,
      timestamp: new Date(position.timestamp).toISOString(),
    };
    text(root, "#rg-gps-lat", c.latitude.toFixed(6));
    text(root, "#rg-gps-lon", c.longitude.toFixed(6));
    text(root, "#rg-gps-accuracy", `${c.accuracy.toFixed(1)} m`);
    text(root, "#rg-gps-time", new Date(position.timestamp).toISOString());

    const now = Date.now();
    if (!force && state.lastSent) {
      const elapsed = now - state.lastSent.at;
      const moved = distanceMeters(state.lastSent, c);
      if (elapsed < MIN_SEND_INTERVAL_MS || moved < MIN_DISTANCE_M) return;
    }
    clearTimeout(state.debounceTimer);
    state.localStatus = "Fetching address...";
    state.localStatusColor = "#f59e0b";
    setStatus(root, "Fetching address...", "#f59e0b");
    const payload = {
      latitude: c.latitude,
      longitude: c.longitude,
      accuracy_m: c.accuracy,
      timestamp_ms: position.timestamp,
      refresh: Boolean(force),
      sent_at_ms: Date.now(),
    };
    const deliver = () => {
      state.lastSent = { latitude: c.latitude, longitude: c.longitude, at: Date.now() };
      setStateValue("fix", payload);
    };
    if (force) deliver();
    else state.debounceTimer = setTimeout(deliver, DEBOUNCE_MS);
  };

  const requestLocation = (force) => {
    if (!navigator.geolocation) {
      setStatus(root, "Geolocation is unavailable in this browser.", "#f87171");
      return;
    }
    requestButton.disabled = true;
    refreshButton.disabled = true;
    state.localStatus = "Detecting location...";
    state.localStatusColor = "#f59e0b";
    setStatus(root, "Detecting location...", "#f59e0b");
    navigator.geolocation.getCurrentPosition(
      (position) => emitLocation(position, force),
      showError,
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
    );
    setTimeout(() => {
      requestButton.disabled = false;
      refreshButton.disabled = false;
    }, 10500);
  };

  requestButton.onclick = () => requestLocation(true);
  refreshButton.onclick = () => requestLocation(true);
  watchButton.onclick = () => {
    if (!navigator.geolocation) {
      setStatus(root, "Geolocation is unavailable in this browser.", "#f87171");
      return;
    }
    if (state.watchId !== null) {
      navigator.geolocation.clearWatch(state.watchId);
      state.watchId = null;
      clearTimeout(state.debounceTimer);
      watchButton.textContent = "Start live updates";
      state.localStatus = "Live location updates stopped.";
      state.localStatusColor = "#c8c8c8";
      setStatus(root, "Live location updates stopped.", "#c8c8c8");
      return;
    }
    state.watchId = navigator.geolocation.watchPosition(
      (position) => emitLocation(position, false),
      showError,
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 5000 }
    );
    watchButton.textContent = "Stop live updates";
    state.localStatus = "Live location updates started.";
    state.localStatusColor = "#22c55e";
    setStatus(root, "Live location updates started.", "#22c55e");
  };

  if (navigator.permissions && navigator.permissions.query) {
    navigator.permissions.query({ name: "geolocation" }).then((permission) => {
      if (!state.localStatus && (!data || !data.status || data.status === "idle")) {
        setStatus(root, `Permission status: ${permission.state}`, "#c8c8c8");
      }
      permission.onchange = () => {
        if (!state.localStatus && (!data || !data.status || data.status === "idle")) {
          setStatus(root, `Permission status: ${permission.state}`, "#c8c8c8");
        }
      };
    }).catch(() => {});
  }
}
