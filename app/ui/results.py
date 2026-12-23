"""Presentation-only analytics for completed detection results."""

from __future__ import annotations

from html import escape
from collections.abc import Callable
from typing import Literal, NotRequired, TypedDict

import streamlit as st

from app.detection import RoadAnalysis
from app.ui.components import navigate_button


class DetectionResult(TypedDict):
    source_type: str
    filename: str | None
    counts: dict[str, int]
    analysis: RoadAnalysis | None
    confidence_average: float | None
    confidence_count: int
    processing_seconds: float | None
    processing_fps: float | None
    frame_count: int | None
    original_media: bytes | None
    original_media_type: Literal["image", "video"]
    annotated_image: bytes | None
    annotated_filename: str | None
    detection_ids: NotRequired[list[str]]


_SEVERITY_COLORS = {
    "Minor": "#22C55E",
    "Moderate": "#F59E0B",
    "Severe": "#EF4444",
}


def _donut_style(counts: dict[str, int], total: int) -> str:
    if total <= 0:
        return "conic-gradient(#24354C 0deg 360deg)"

    start = 0.0
    segments: list[str] = []
    for severity in ("Minor", "Moderate", "Severe"):
        count = counts[severity.lower()]
        end = start + (count / total * 360)
        segments.append(f"{_SEVERITY_COLORS[severity]} {start:.2f}deg {end:.2f}deg")
        start = end
    return f"conic-gradient({', '.join(segments)})"


def render_results_dashboard(
    result: DetectionResult | None,
    *,
    on_clear: Callable[[], None] | None = None,
) -> None:
    """Render analytics from existing detector outputs, without new predictions."""
    st.markdown(
        '<div class="pp-results-anchor" id="results-analytics"></div>'
        '<div class="pp-results-header"><div><span class="pp-eyebrow">DETECTION REPORT</span>'
        '<h2>Results &amp; Analytics</h2>'
        '<p>Detection counts and safety guidance from the existing analysis output.</p>'
        '</div><span class="pp-results-mark">▥</span></div>',
        unsafe_allow_html=True,
    )

    if result is None:
        st.markdown(
            '<div class="pp-results-empty"><span>◷</span><strong>No completed analysis yet</strong>'
            '<small>Run image, video, or webcam detection to see its results here.</small></div>',
            unsafe_allow_html=True,
        )
        return

    counts = result["counts"]
    total = counts["total"]
    average = result["confidence_average"]
    avg_label = f"{average:.1%}" if average is not None else "Unavailable"
    detection_label = (
        "Frame-level detections"
        if result["source_type"] in {"Video", "Webcam"}
        else "Detections in image"
    )

    metric_values = (
        ("Pothole detections", total),
        ("Severe", counts["severe"]),
        ("Moderate", counts["moderate"]),
        ("Minor", counts["minor"]),
        ("Average confidence", avg_label),
    )
    metric_columns = st.columns(5)
    for column, (label, value) in zip(metric_columns, metric_values):
        column.metric(label, value)

    detection_ids = result.get("detection_ids", [])
    navigate_button(
        "File complaint from this detection",
        "complaints",
        key="results_file_complaint",
        **({"detection_id": detection_ids[0]} if detection_ids else {}),
    )

    chart_col, detail_col = st.columns([1, 1.25], gap="large")
    with chart_col:
        if total:
            ring = _donut_style(counts, total)
            distribution = (
                f'<div class="pp-donut-wrap"><div class="pp-donut" style="background:{ring}" '
                f'role="img" aria-label="Severity distribution: {counts["minor"]} minor, '
                f'{counts["moderate"]} moderate, {counts["severe"]} severe">'
                f'<span><strong>{total}</strong><small>DETECTIONS</small></span></div>'
                '<div class="pp-donut-legend">'
                f'<div><i style="background:{_SEVERITY_COLORS["Minor"]}"></i>Minor'
                f'<b>{counts["minor"]}</b></div>'
                f'<div><i style="background:{_SEVERITY_COLORS["Moderate"]}"></i>Moderate'
                f'<b>{counts["moderate"]}</b></div>'
                f'<div><i style="background:{_SEVERITY_COLORS["Severe"]}"></i>Severe'
                f'<b>{counts["severe"]}</b></div>'
                '</div></div>'
            )
        else:
            distribution = (
                '<div class="pp-no-detections">'
                'No potholes detected in the processed input.</div>'
            )
        st.markdown(
            '<div class="pp-analytics-card"><div class="pp-analytics-title">'
            'Severity distribution</div>'
            f'<p class="pp-analytics-subtitle">{detection_label}; a pothole appearing in multiple frames '
            'can contribute more than one detection.</p>'
            f'{distribution}</div>',
            unsafe_allow_html=True,
        )

    with detail_col:
        analysis = result["analysis"]
        if analysis is None:
            st.markdown(
                '<div class="pp-analytics-card"><div class="pp-analytics-title">Road assessment</div>'
                '<p class="pp-analytics-subtitle">Unavailable because no frame was analyzed.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            condition_tone = {
                "Good": "green",
                "Moderate": "amber",
                "Poor": "red",
            }[analysis.condition]
            st.markdown(
                '<div class="pp-analytics-card pp-road-assessment">'
                '<div class="pp-analytics-title">Road assessment</div>'
                f'<div class="pp-condition-line pp-condition-{condition_tone}">'
                f'<span class="pp-condition-dot"></span>{escape(analysis.condition)} condition'
                f'<b>{analysis.speed_kmh} km/h</b></div>'
                '<div class="pp-analytics-subtitle">Existing recommended speed</div>'
                f'<div class="pp-result-warning" role="status">{escape(analysis.warning)}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    confidence_col, processing_col = st.columns([1, 1.25], gap="large")
    with confidence_col:
        with st.container(border=True):
            st.markdown(
                '<div class="pp-analytics-title pp-confidence-card">Confidence</div>',
                unsafe_allow_html=True,
            )
            if average is None:
                st.caption("Unavailable — no detections to score.")
            else:
                st.progress(average, text=f"Mean detector confidence · {average:.1%}")
                st.caption(f"Based on {result['confidence_count']:,} detected object(s).")

    with processing_col:
        duration = result["processing_seconds"]
        fps = result["processing_fps"]
        frames = result["frame_count"]
        duration_label = (
            "Inference time"
            if result["source_type"] == "Image"
            else "Elapsed time"
        )
        st.markdown(
            '<div class="pp-analytics-card"><div class="pp-analytics-title">'
            f'Processing summary</div><div class="pp-processing-grid"><div><small>{duration_label}</small><b>'
            + (f"{duration:.2f} s" if duration is not None else "Unavailable")
            + '</b></div><div><small>Throughput</small><b>'
            + (f"{fps:.2f} FPS" if fps is not None else "Unavailable")
            + '</b></div><div><small>Frames analyzed</small><b>'
            + (f"{frames:,}" if frames is not None else "Unavailable")
            + "</b></div></div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="pp-analytics-title pp-output-heading">Detection output comparison</div>'
        '<p class="pp-analytics-subtitle">The annotated image is the output generated by the existing detector.</p>',
        unsafe_allow_html=True,
    )
    original_col, annotated_col = st.columns(2, gap="large")
    with original_col:
        st.markdown('<div class="pp-output-label">Original input</div>', unsafe_allow_html=True)
        original_media = result["original_media"]
        if original_media:
            if result["original_media_type"] == "video":
                st.video(original_media)
            else:
                st.image(original_media, use_container_width=True)
        else:
            st.markdown(
                '<div class="pp-output-unavailable">Original media is unavailable.</div>',
                unsafe_allow_html=True,
            )
    with annotated_col:
        st.markdown('<div class="pp-output-label">Annotated detection output</div>', unsafe_allow_html=True)
        annotated_image = result["annotated_image"]
        if annotated_image:
            st.image(annotated_image, use_container_width=True)
            annotated_name = result["annotated_filename"] or "annotated-result.png"
            st.download_button(
                "Download annotated image",
                data=annotated_image,
                file_name=annotated_name,
                mime="image/png",
                key="download_annotated_result",
            )
            if result["source_type"] == "Video":
                st.caption("Video annotations are available as the last processed frame; no annotated video file was produced.")
            elif result["source_type"] == "Webcam":
                st.caption("Download is the latest annotated frame from this camera session.")
        else:
            st.markdown(
                '<div class="pp-output-unavailable">Annotated output is unavailable.</div>',
                unsafe_allow_html=True,
            )

    filename = result["filename"]
    st.caption(
        f"Source: {result['source_type']}"
        + (f" · {filename}" if filename else "")
    )
    action_col, _ = st.columns([1.25, 4])
    with action_col:
        st.button(
            "Clear Results",
            key="clear_studio_results",
            on_click=on_clear,
            disabled=on_clear is None,
        )
    st.markdown(
        '<a class="pp-return-link" href="#detection-workspace">← Return to Detection Workspace</a>',
        unsafe_allow_html=True,
    )
