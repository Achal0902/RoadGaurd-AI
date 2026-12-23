"""Notification center for users and administrators."""

from __future__ import annotations

from typing import Any, Mapping

import streamlit as st

from app.auth import ROLE_ADMIN
from app.ui.components import metric_card, navigate_button, page_header, section_header
from services.notification_service import (
    get_notifications,
    mark_all_read,
    mark_notification_read,
    unread_count,
)


def _target_params(
    actor: Mapping[str, Any], complaint_id: str | None
) -> tuple[str, dict[str, str]]:
    if not complaint_id:
        if actor.get("role") == ROLE_ADMIN:
            return "admin_dashboard", {}
        return "dashboard", {}
    if actor.get("role") == ROLE_ADMIN:
        return "admin_dashboard", {"complaint_id": complaint_id}
    return "complaints", {"complaint_id": complaint_id}


def _render_card(actor: Mapping[str, Any], item: dict[str, Any], scope: str) -> None:
    with st.container(border=True):
        status = "Unread" if not item["is_read"] else "Read"
        st.markdown(f"**{item['title']}** · `{status}`")
        st.caption(
            f"Type: {item['notification_type']} · Received: {item['created_at']}"
        )
        if item.get("complaint_id"):
            st.write(f"**Complaint ID:** {item['complaint_id']}")
        if item.get("complaint_title"):
            st.write(f"**Title:** {item['complaint_title']}")
        details = [
            f"Severity: {item['severity']}" if item.get("severity") else None,
            f"Priority: {item['priority']}" if item.get("priority") else None,
            f"Location: {item['location']}" if item.get("location") else None,
            f"Submitted: {item['submitted_at']}" if item.get("submitted_at") else None,
        ]
        details = [value for value in details if value]
        if details:
            st.caption(" · ".join(details))
        st.write(item["message"])

        action_col, _ = st.columns([1, 3])
        with action_col:
            target, params = _target_params(actor, item.get("complaint_id"))
            navigate_button(
                "Open Complaint Details" if item.get("complaint_id") else "Open Dashboard",
                target,
                key=f"{scope}_notification_open_{item['notification_id']}",
                use_container_width=True,
                **params,
            )
            if not item["is_read"]:
                if st.button(
                    "Mark as Read",
                    key=f"{scope}_notification_read_{item['notification_id']}",
                    use_container_width=True,
                ):
                    mark_notification_read(
                        int(actor["id"]), int(item["notification_id"])
                    )
                    st.rerun()


def render_notification_center(actor: Mapping[str, Any]) -> None:
    is_admin = actor.get("role") == ROLE_ADMIN
    page_header(
        "Notification Center",
        "Persistent complaint notifications, refreshed on page load or when you request a refresh.",
        eyebrow="NOTIFICATIONS",
        icon="◤",
    )
    count = unread_count(int(actor["id"]))
    metric_card("Unread notifications", count, "Recipient-scoped", tone="cyan")

    refresh_col, mark_col = st.columns([1, 1])
    with refresh_col:
        if st.button("Refresh Notifications", use_container_width=True):
            st.rerun()
    with mark_col:
        if st.button("Mark All as Read", use_container_width=True, disabled=count == 0):
            changed = mark_all_read(int(actor["id"]))
            st.success(f"Marked {changed} notification(s) as read.")
            st.rerun()

    section_header("Notification list", "Unread counts and complaint links are shown below.")
    tabs = st.tabs(["All Notifications", "Unread Notifications", "Read Notifications"])
    scopes = ("all", "unread", "read")
    for tab, scope in zip(tabs, scopes):
        with tab:
            items = get_notifications(int(actor["id"]), scope=scope)
            if not items:
                st.info(f"No {scope} notifications.")
                continue
            for item in items:
                _render_card(actor, item, scope)
