"""Citizen contribution history page."""

from __future__ import annotations

from typing import Any, Mapping

import streamlit as st

from app.ui.components import metric_card, page_header, section_header
from services.contribution_service import get_contribution_summary


def render_contributions(actor: Mapping[str, Any]) -> None:
    summary = get_contribution_summary(int(actor["id"]))
    page_header(
        "Contribution History",
        "Recognition earned from verified and resolved pothole complaints.",
        eyebrow="CITIZEN CONTRIBUTIONS",
        icon="★",
    )
    metric_card("Total points", summary["total_points"], "Verified and resolved reports", tone="green")
    metric_card("Verified reports", summary["verified_reports"], "Valid reports only", tone="blue")

    section_header("Badges", "Badges are awarded for valid reports, never for rejected ones.")
    if summary["badges"]:
        for badge in summary["badges"]:
            st.markdown(f"**{badge}**")
    else:
        st.info("No badges yet. Admin-verified reports earn recognition.")

    section_header("Earned points", "Each award is stored with its complaint and timestamp.")
    if not summary["history"]:
        st.info("You have not earned contribution points yet.")
        return
    st.dataframe(
        [
            {
                "Complaint ID": item["complaint_id"],
                "Reason": item["title"],
                "Points": item["points"],
                "Badges": ", ".join(item["badges"]) or "—",
                "Timestamp": item["created_at"],
            }
            for item in summary["history"]
        ],
        use_container_width=True,
        hide_index=True,
    )
    for item in summary["history"]:
        with st.expander(f"{item['complaint_id']} · {item['title']}"):
            st.write(item["message"])
