"""Public-safe aggregate road safety analytics dashboard."""

from __future__ import annotations

import streamlit as st

from app.ui.components import metric_card, page_header, section_header
from services.public_analytics_service import get_public_analytics


def render_public_analytics() -> None:
    analytics = get_public_analytics()
    page_header(
        "Public Road Safety Analytics",
        "Aggregate complaint statistics only. No user names, contact details, or addresses are shown.",
        eyebrow="PUBLIC SAFETY INSIGHTS",
        icon="▦",
    )
    cards = (
        ("Complaints submitted", analytics["total_complaints"], "Real official complaints", "blue"),
        ("Potholes reported", analytics["total_potholes_reported"], "Reported across complaints", "cyan"),
        ("Verified", analytics["verified_complaints"], "Admin-confirmed reports", "green"),
        ("Resolved", analytics["resolved_complaints"], "Repairs marked complete", "green"),
        ("Pending", analytics["pending_complaints"], "Awaiting review", "amber"),
    )
    columns = st.columns(5)
    for column, (label, value, detail, tone) in zip(columns, cards):
        with column:
            metric_card(label, value, detail, tone=tone)

    section_header("Monthly complaint trends", "Counts are grouped by complaint submission month.")
    trends = analytics["monthly_trends"]
    if trends:
        st.line_chart(trends)
    else:
        st.info("No complaint trend data is available yet.")

    section_header("High-priority areas", "Areas with complaints classified High by rule-based priority.")
    areas = analytics["high_priority_areas"]
    if areas:
        st.bar_chart(areas)
        st.dataframe(
            [{"Area": area, "High-priority complaints": count} for area, count in areas.items()],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No high-priority areas have been recorded yet.")

    st.caption(
        "Figures are complaint-based indicators, not measured road condition or AI prediction."
    )
