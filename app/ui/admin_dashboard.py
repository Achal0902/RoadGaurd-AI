"""Admin dashboard presentation for complaint management and analytics."""

from __future__ import annotations

from typing import Any, Mapping

import streamlit as st

from app.auth import list_users
from app.ui.components import metric_card, navigate_button, page_header, section_header
from app.ui.complaint_timeline import render_complaint_timeline
from services.admin_complaint_service import (
    ACTION_TARGETS,
    STATUSES,
    AdminAuthorizationError,
    AdminComplaintError,
    create_admin_with_audit,
    get_admin_complaint_detail,
    get_admin_overview,
    get_admin_statistics,
    perform_admin_action,
    search_admin_complaints,
)
from services.complaint_evidence import resolve_evidence_path
from services.notification_service import (
    admin_new_complaint_feed,
    mark_notification_read,
    new_complaint_count,
)

_ACTION_LABELS = {
    "Review complaint": "review",
    "Verify complaint": "verify",
    "Mark as In Progress": "start_progress",
    "Mark as Resolved": "resolve",
    "Reject complaint": "reject",
    "Add public status update": "update",
}


def _selected_complaint_id() -> str | None:
    value = st.query_params.get("complaint_id")
    if isinstance(value, list):
        value = value[0] if value else None
    return value or None


def _render_overview() -> None:
    overview = get_admin_overview()
    cards = (
        ("Total Complaints", overview["total"], "All submitted complaints", "blue"),
        ("New Complaints", overview["new"], "Submitted in the last 24 hours", "cyan"),
        ("Pending Review", overview["pending_review"], "Awaiting first review", "amber"),
        ("Verified", overview["verified"], "Confirmed by an administrator", "green"),
        ("In Progress", overview["in_progress"], "Repair work underway", "blue"),
        ("Resolved", overview["resolved"], "Repair verified and closed", "green"),
        ("Rejected", overview["rejected"], "Not accepted for action", "red"),
    )
    columns = st.columns(7)
    for column, (label, value, detail, tone) in zip(columns, cards):
        with column:
            metric_card(label, value, detail, tone=tone)


def _render_new_complaint_notifications(actor: Mapping[str, Any]) -> None:
    count = new_complaint_count(actor)
    if count == 0:
        return
    section_header(
        "New complaint notifications",
        "Unread submissions are shown here and refreshed on dashboard load.",
        eyebrow="NOTIFICATIONS",
    )
    metric_card("Unread new complaints", count, "Awaiting admin review", tone="amber")
    for item in admin_new_complaint_feed(actor):
        with st.container(border=True):
            st.write(f"**{item['complaint_id']}** · {item.get('complaint_title') or item['title']}")
            st.caption(
                " · ".join(
                    value for value in (
                        f"Severity: {item['severity']}" if item.get("severity") else None,
                        f"Priority: {item['priority']}" if item.get("priority") else None,
                        f"Location: {item['location']}" if item.get("location") else None,
                        f"Submitted: {item['submitted_at']}" if item.get("submitted_at") else None,
                    ) if value
                )
            )
            link_col, read_col = st.columns([1, 1])
            with link_col:
                navigate_button(
                    "Open Complaint Details",
                    "admin_dashboard",
                    key=f"admin_new_complaint_open_{item['notification_id']}",
                    use_container_width=True,
                    complaint_id=item["complaint_id"],
                )
            with read_col:
                if st.button(
                    "Mark as Read",
                    key=f"admin_new_complaint_read_{item['notification_id']}",
                    use_container_width=True,
                ):
                    mark_notification_read(int(actor["id"]), int(item["notification_id"]))
                    st.rerun()


def _render_filters_and_table() -> None:
    section_header(
        "Complaint management",
        "Filter real submitted complaints and open a record to manage its workflow.",
        eyebrow="COMPLAINT QUEUE",
    )
    with st.container(border=True):
        filter_cols = st.columns(4)
        with filter_cols[0]:
            status = st.selectbox("Status", ("All", *STATUSES))
            severity = st.selectbox("Severity", ("All", "Minor", "Moderate", "Severe"))
        with filter_cols[1]:
            priority = st.selectbox("Priority", ("All", "Low", "Normal", "High"))
            city = st.text_input("City / area")
        with filter_cols[2]:
            submitted_from = st.date_input("Submitted from")
            submitted_to = st.date_input("Submitted to")
        with filter_cols[3]:
            complaint_id = st.text_input("Complaint ID")
            search = st.button("Apply Filters")

    if search:
        st.session_state["admin_complaint_filters"] = {
            "status": status,
            "severity": severity,
            "priority": priority,
            "city": city,
            "submitted_from": submitted_from,
            "submitted_to": submitted_to,
            "complaint_id": complaint_id,
        }
    filters = st.session_state.get("admin_complaint_filters", {})
    rows = search_admin_complaints(
        status=filters.get("status", "All"),
        severity=filters.get("severity", "All"),
        priority=filters.get("priority", "All"),
        city=filters.get("city", ""),
        submitted_from=filters.get("submitted_from"),
        submitted_to=filters.get("submitted_to"),
        complaint_id=filters.get("complaint_id", ""),
    )
    if not rows:
        st.info("No complaints match the current filters.")
        return

    table_rows = [
        {
            "Complaint ID": item["complaint_id"],
            "User": item.get("user_name") or "N/A",
            "Title": item["title"],
            "City / Area": " / ".join(
                value for value in (item.get("city"), item.get("road_name")) if value
            ) or "N/A",
            "Severity": item.get("severity") or "N/A",
            "Priority": item["priority"],
            "Submitted": item["created_at"],
            "Status": item["status"],
        }
        for item in rows
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    labels = {
        f"{item['complaint_id']} · {item['title']}": item["complaint_id"]
        for item in rows
    }
    selected_label = st.selectbox("Select complaint", list(labels))
    if st.button("Open Complaint Details"):
        st.query_params["complaint_id"] = labels[selected_label]
        st.rerun()


def _render_evidence(detail: Mapping[str, Any]) -> None:
    evidence_cols = st.columns(2)
    original = resolve_evidence_path(detail.get("original_evidence_path"))
    if original is None:
        original = resolve_evidence_path(detail.get("detection_original_reference"))
    annotated = resolve_evidence_path(detail.get("evidence_path"))
    if annotated is None:
        annotated = resolve_evidence_path(detail.get("detection_annotated_reference"))

    with evidence_cols[0]:
        if original and original.suffix.lower() == ".mp4":
            st.video(str(original))
        elif original:
            st.image(str(original), use_container_width=True)
        else:
            st.warning("Original uploaded evidence is not available.")
    with evidence_cols[1]:
        if annotated:
            st.image(str(annotated), use_container_width=True)
        else:
            st.warning("AI annotated image is not available.")

    repaired = resolve_evidence_path(detail.get("after_repair_image_path"))
    if repaired:
        st.caption("After-repair evidence")
        st.image(str(repaired), use_container_width=True)


def _render_repair_verification(detail: Mapping[str, Any]) -> None:
    section_header(
        "Repair verification",
        "Original detection evidence compared with admin-uploaded after-repair evidence.",
    )
    original = resolve_evidence_path(detail.get("original_evidence_path"))
    if original is None:
        original = resolve_evidence_path(detail.get("detection_original_reference"))
    after = resolve_evidence_path(detail.get("after_repair_image_path"))
    before_col, after_col = st.columns(2)
    with before_col:
        st.caption("Before / original evidence")
        if original:
            if original.suffix.lower() == ".mp4":
                st.video(str(original))
            else:
                st.image(str(original), use_container_width=True)
        else:
            st.warning("Original evidence is unavailable.")
    with after_col:
        st.caption("After repair evidence")
        if after:
            st.image(str(after), use_container_width=True)
        else:
            st.info("No after-repair evidence has been uploaded.")
    st.write(f"**Repair completion date:** {detail.get('repair_completed_at') or 'Not recorded'}")
    st.write(f"**Repair remarks:** {detail.get('repair_remarks') or 'No remarks supplied.'}")


def _render_detail(actor: Mapping[str, Any], complaint_id: str) -> None:
    detail = get_admin_complaint_detail(complaint_id)
    if detail is None:
        st.error("Complaint not found.")
        return

    page_header(
        f"Complaint {detail['complaint_id']}",
        detail["title"] or "Pothole complaint",
        eyebrow="COMPLAINT DETAILS",
        icon="▤",
    )
    navigate_button(
        "← Back to complaint list",
        "admin_dashboard",
        key="admin_complaint_back",
    )

    with st.container(border=True):
        section_header("Submitted by", "Complaint owner information.")
        st.write(f"**Name:** {detail.get('user_name') or 'N/A'}")
        st.write(f"**Email:** {detail.get('user_email') or 'N/A'}")
        st.write(f"**Mobile:** {detail.get('user_mobile') or 'N/A'}")
        st.write(f"**Address:** {detail.get('user_address') or 'N/A'}")
        st.write(
            f"**Status:** {detail.get('status')} · **Priority:** {detail.get('priority')}"
        )

    with st.container(border=True):
        section_header("Complaint description")
        st.write(detail.get("description") or "No description supplied.")

    with st.container(border=True):
        section_header("Evidence", "Original upload and AI annotated output.")
        _render_evidence(detail)

    with st.container(border=True):
        _render_repair_verification(detail)

    with st.container(border=True):
        render_complaint_timeline(complaint_id, admin_view=True)

    with st.container(border=True):
        section_header("AI detection facts")
        fact_cols = st.columns(3)
        facts = (
            ("YOLO confidence", detail.get("detection_confidence")),
            ("Severity classification", detail.get("detection_severity") or detail.get("severity")),
            ("Road condition", detail.get("detection_road_condition")),
            ("Risk level", detail.get("detection_risk_level")),
            (
                "GPS coordinates",
                (
                    f"{detail.get('detection_latitude')}, {detail.get('detection_longitude')}"
                    if detail.get("detection_latitude") is not None
                    and detail.get("detection_longitude") is not None
                    else "Unavailable"
                ),
            ),
            ("Location source", detail.get("detection_location_source")),
            ("Detection timestamp", detail.get("detection_timestamp")),
            ("Submission timestamp", detail.get("created_at")),
            ("Source type", detail.get("detection_source_type")),
            ("Detection ID", detail.get("detection_id")),
            ("Session ID", detail.get("detection_session_id")),
            ("Rule-based priority score", detail.get("priority_score")),
            ("Potholes in session", detail.get("reported_pothole_count")),
            ("Similar verified reports", detail.get("similar_verified_reports")),
        )
        for index, (label, value) in enumerate(facts):
            with fact_cols[index % 3]:
                st.write(f"**{label}:** {value if value is not None else 'N/A'}")

    with st.container(border=True):
        section_header("Admin actions", "Every action is role-checked and written to the audit log.")
        with st.form("admin_complaint_action_form"):
            action_label = st.selectbox("Action", list(_ACTION_LABELS))
            action = _ACTION_LABELS[action_label]
            reason = st.text_area("Rejection reason (required when rejecting)")
            remarks = st.text_area("Internal remarks")
            public_update = st.text_area("Public status update")
            repair_file = st.file_uploader(
                "Upload after-repair evidence",
                type=("png", "jpg", "jpeg"),
            )
            apply = st.form_submit_button("Apply Action")
            if apply:
                try:
                    updated = perform_admin_action(
                        actor=actor,
                        complaint_id=complaint_id,
                        action=action,
                        reason=reason,
                        internal_remarks=remarks,
                        public_status_update=public_update,
                        repair_image_bytes=repair_file.getvalue() if repair_file else None,
                    )
                except (AdminComplaintError, AdminAuthorizationError, ValueError, PermissionError) as exc:
                    st.error(str(exc))
                else:
                    st.success(
                        f"Action applied. Status is now {updated.get('status', detail.get('status'))}."
                    )


def _render_analytics() -> None:
    section_header(
        "Admin analytics",
        "Charts are calculated from actual complaint records.",
        eyebrow="ANALYTICS",
    )
    stats = get_admin_statistics()
    analytics = (
        ("Complaints by severity", "severity", "bar"),
        ("Complaints by status", "status", "bar"),
        ("Complaints by city / area", "city", "bar"),
        ("Monthly complaint trends", "monthly", "line"),
        ("Resolved vs pending", "resolved_vs_pending", "bar"),
    )
    for index, (title, key, chart_type) in enumerate(analytics):
        with st.container(border=True):
            st.subheader(title)
            values = stats.get(key, {})
            if not values:
                st.info("No complaint data available yet.")
            elif chart_type == "line":
                st.line_chart(values)
            else:
                st.bar_chart(values)
        if index % 2 == 1:
            st.write("")


def _render_admin_management(actor: Mapping[str, Any]) -> None:
    section_header(
        "Admin management",
        "Only authenticated administrators can create additional administrator accounts.",
        eyebrow="ADMINISTRATION",
    )
    section_header(
        "Create administrator",
        "Only an authenticated admin can create another admin.",
    )
    with st.container(border=True):
        with st.form("phase4_create_admin_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email Address")
            mobile = st.text_input("Mobile Number")
            password = st.text_input("Password", type="password")
            address = st.text_input("Address (optional)")
            submitted = st.form_submit_button("Create Admin")
            if submitted:
                try:
                    created = create_admin_with_audit(
                        actor,
                        full_name=name,
                        email=email,
                        mobile=mobile,
                        password=password,
                        address=address or None,
                    )
                except (AdminAuthorizationError, ValueError, PermissionError) as exc:
                    st.error(str(exc))
                else:
                    st.success(f"Admin account created for {created.full_name}.")

    section_header("Accounts", "Current users and roles.")
    for user in list_users():
        status = "Active" if user.is_active else "Disabled"
        st.write(f"**{user.full_name}** · {user.email} · {user.role} · {status}")


def render_admin_dashboard(actor: Mapping[str, Any]) -> None:
    page_header(
        "Admin Dashboard",
        "Manage submitted complaints, verify repairs, and review platform activity.",
        eyebrow="ADMIN CONTROL CENTER",
        icon="⚙",
    )
    _render_new_complaint_notifications(actor)
    _render_overview()

    complaint_id = _selected_complaint_id()
    if complaint_id:
        _render_detail(actor, complaint_id)
    else:
        _render_filters_and_table()
        _render_analytics()
        _render_admin_management(actor)
