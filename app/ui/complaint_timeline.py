"""Shared complaint audit timeline presentation."""

from __future__ import annotations

import json

import streamlit as st

from app.ui.components import section_header
from services.audit_service import get_complaint_audit_history

_USER_ACTIONS = {
    "complaint.created",
    "complaint.review",
    "complaint.verify",
    "complaint.start_progress",
    "complaint.resolve",
    "complaint.reject",
}
_USER_DETAIL_KEYS = (
    "old_status", "new_status", "reason", "repair_evidence", "repair_evidence_path"
)


def _parse(details: str | None) -> dict:
    if not details:
        return {}
    try:
        value = json.loads(details)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def render_complaint_timeline(complaint_id: str, *, admin_view: bool = False) -> None:
    items = get_complaint_audit_history(complaint_id)
    section_header(
        "Complaint audit history",
        "Actor ID and timestamp are recorded for every important action.",
    )
    if not items:
        st.info("No audit events are recorded for this complaint yet.")
        return
    for item in items:
        if not admin_view and item["action"] not in _USER_ACTIONS:
            continue
        details = _parse(item.get("details"))
        visible = (
            details if admin_view else
            {key: details[key] for key in _USER_DETAIL_KEYS if key in details}
        )
        with st.container(border=True):
            st.markdown(f"**{item['action']}** · {item['timestamp']}")
            st.caption(f"Actor ID: {item['actor_id']} · {item['actor_name']}")
            if visible:
                st.write(
                    " · ".join(f"{key}: {value}" for key, value in visible.items())
                )
