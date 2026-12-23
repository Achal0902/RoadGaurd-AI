"""Small reusable, presentation-only Streamlit components."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from html import escape
from typing import Any, Iterator, Literal, Mapping

from PIL import Image, ImageDraw
import streamlit as st

NAV_PAGE_STATE_KEY = "_roadguard_nav_page"
NAV_PARAMS_STATE_KEY = "_roadguard_nav_params"
NAV_REQUESTED_STATE_KEY = "_roadguard_nav_requested"
NAV_ACTIVE_PAGE_KEY = "_roadguard_active_page"
NAV_NATIVE_PAGE_KEY = "_roadguard_native_page"

_MATERIAL_ICONS = (
    ("detection", ":material/videocam:"),
    ("studio", ":material/videocam:"),
    ("history", ":material/history:"),
    ("map", ":material/map:"),
    ("route", ":material/route:"),
    ("safe", ":material/route:"),
    ("report", ":material/flag:"),
    ("complaint", ":material/edit_note:"),
    ("contribution", ":material/volunteer_activism:"),
    ("dashboard", ":material/space_dashboard:"),
    ("admin", ":material/admin_panel_settings:"),
    ("notification", ":material/notifications:"),
    ("analytics", ":material/insights:"),
    ("about", ":material/info:"),
    ("home", ":material/home:"),
)


def navigate(to: str, **params: object) -> None:
    """Request a native navigation page through session state."""
    st.session_state[NAV_PAGE_STATE_KEY] = to
    st.session_state[NAV_ACTIVE_PAGE_KEY] = to
    st.session_state[NAV_REQUESTED_STATE_KEY] = True
    st.session_state[NAV_PARAMS_STATE_KEY] = {
        key: str(value) for key, value in params.items() if value is not None
    }
    for key in tuple(st.query_params.keys()):
        if key not in params:
            del st.query_params[key]
    for key, value in params.items():
        if value is not None:
            st.query_params[key] = str(value)


def redirect(to: str, **params: object) -> None:
    """Request a navigation page and immediately rerun to apply it."""
    navigate(to, **params)
    st.rerun()


def navigate_button(
    label: str,
    target: str,
    *,
    key: str | None = None,
    use_container_width: bool = False,
    button_type: Literal["secondary", "primary", "tertiary"] = "secondary",
    icon: str | None = None,
    **params: object,
) -> bool:
    return st.button(
        label,
        key=key,
        use_container_width=use_container_width,
        type=button_type,
        icon=icon,
        on_click=lambda: navigate(target, **params),
    )


def _initials(full_name: str) -> str:
    parts = [part for part in full_name.split() if part]
    if not parts:
        return "PP"
    return "".join(part[0] for part in parts[:2]).upper()


@lru_cache(maxsize=1)
def _brand_logo() -> Image.Image:
    logo = Image.new("RGBA", (96, 96), (8, 15, 28, 255))
    draw = ImageDraw.Draw(logo)
    draw.rounded_rectangle((8, 8, 88, 88), radius=22, outline=(45, 212, 191, 255), width=4)
    draw.line((26, 66, 43, 34, 57, 52, 72, 28), fill=(20, 184, 166, 255), width=7)
    draw.ellipse((22, 62, 30, 70), fill=(248, 250, 252, 255))
    draw.ellipse((68, 24, 76, 32), fill=(248, 250, 252, 255))
    return logo


def render_sidebar_header(
    *,
    detector_ready: bool,
    model_error: str | None = None,
) -> None:
    """Render the logo and product header above the native navigation."""
    with st.sidebar:
        st.logo(_brand_logo(), size="medium")
        st.markdown(
            '<div class="rg-sidebar-brand">'
            '<div class="rg-sidebar-name">ROADGUARD AI</div>'
            '<div class="rg-sidebar-tagline">Road intelligence for safer travel</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        status_text = "Model ready" if detector_ready else "Model unavailable"
        status_class = "rg-status-ready" if detector_ready else "rg-status-unavailable"
        detail = (
            f'<div class="rg-status-detail">{escape(model_error)}</div>'
            if model_error
            else ""
        )
        st.markdown(
            f'<div class="rg-sidebar-status {status_class}" role="status">'
            f'<span class="rg-status-dot" aria-hidden="true"></span>'
            f'<span>{status_text}</span>{detail}</div>',
            unsafe_allow_html=True,
        )


def render_sidebar_footer(
    *,
    current_user: Mapping[str, Any] | None = None,
    unread_count: int = 0,
) -> None:
    """Render the account panel below the native navigation."""
    with st.sidebar:
        st.markdown('<div class="rg-sidebar-footer">', unsafe_allow_html=True)
        if current_user:
            full_name = str(current_user.get("full_name", ""))
            role = str(current_user.get("role", "")).upper()
            st.markdown(
                '<div class="rg-account-card">'
                f'<span class="rg-avatar" aria-hidden="true">{escape(_initials(full_name))}</span>'
                '<div class="rg-account-copy">'
                f'<div class="rg-account-name">{escape(full_name)}</div>'
                f'<span class="rg-role-badge">{escape(role)}</span>'
                "</div></div>",
                unsafe_allow_html=True,
            )
            navigate_button(
                f"Notifications ({unread_count} unread)",
                "notifications",
                key="sidebar_notifications",
                use_container_width=True,
                icon=":material/notifications:",
            )
            if st.button(
                "Logout",
                key="sidebar_logout",
                use_container_width=True,
                icon=":material/logout:",
            ):
                from app.auth import logout_user

                logout_user()
                navigate("home")
                st.rerun()
        else:
            st.markdown(
                '<div class="rg-account-guest">Browsing as guest</div>',
                unsafe_allow_html=True,
            )
            navigate_button(
                "Sign in",
                "login",
                key="sidebar_login",
                use_container_width=True,
                icon=":material/login:",
            )
            navigate_button(
                "Create account",
                "register",
                key="sidebar_register",
                use_container_width=True,
                icon=":material/person_add:",
            )
            navigate_button(
                "Admin sign in",
                "admin_login",
                key="sidebar_admin_login",
                use_container_width=True,
                icon=":material/admin_panel_settings:",
            )
        st.markdown(
            '<div class="rg-sidebar-note">AI-assisted road safety · advisory only.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


def render_sidebar(
    current_page: str,
    *,
    detector_ready: bool,
    model_error: str | None = None,
    allowed_pages: set[str] | None = None,
    current_user: Mapping[str, Any] | None = None,
    unread_count: int = 0,
) -> None:
    """Compatibility wrapper around the redesigned sidebar helpers."""
    render_sidebar_header(detector_ready=detector_ready, model_error=model_error)
    render_sidebar_footer(current_user=current_user, unread_count=unread_count)


def _material_icon(title: str, icon: str) -> str:
    if icon.startswith(":material/"):
        return icon
    value = title.lower()
    for needle, material in _MATERIAL_ICONS:
        if needle in value:
            return material
    return ":material/chevron_right:"


def page_header(
    title: str,
    subtitle: str,
    *,
    eyebrow: str,
    icon: str,
    status: str | None = None,
    status_tone: Literal["ready", "warning", "muted"] = "ready",
) -> None:
    """Render a consistent, branded header for application pages."""
    if status is None:
        has_error = bool(st.session_state.get("model_error"))
        status = "Model unavailable" if has_error else "Model ready"
        status_tone = "warning" if has_error else "ready"
    material = _material_icon(title, icon)
    st.markdown(
        '<section class="rg-page-header">'
        '<div class="rg-page-header-copy">'
        f'<div class="rg-eyebrow">{escape(eyebrow)}</div>'
        f"<h1>{escape(title)}</h1>"
        f"<p>{escape(subtitle)}</p>"
        "</div>"
        '<div class="rg-page-header-meta">'
        f'<span class="rg-status-pill rg-tone-{status_tone}" role="status">'
        f'<span class="rg-status-dot" aria-hidden="true"></span>{escape(status)}</span>'
        f'<span class="rg-page-icon" aria-hidden="true" data-icon="{escape(material)}"></span>'
        "</div></section>",
        unsafe_allow_html=True,
    )


def section_header(
    title: str,
    subtitle: str | None = None,
    *,
    eyebrow: str | None = None,
) -> None:
    """Render a consistent section title and optional supporting text."""
    eyebrow_html = (
        f'<div class="pp-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    )
    subtitle_html = (
        f'<p class="pp-section-subtitle">{escape(subtitle)}</p>'
        if subtitle
        else ""
    )
    st.markdown(
        f'<div class="pp-section-heading">{eyebrow_html}'
        f"<h2>{escape(title)}</h2>{subtitle_html}</div>",
        unsafe_allow_html=True,
    )


def step_heading(step: str, title: str) -> None:
    """Render a small numbered heading used by guided workspace sections."""
    st.markdown(
        f'<div class="pp-mode-heading"><span class="pp-eyebrow">{escape(step)}</span>'
        f"<h3>{escape(title)}</h3></div>",
        unsafe_allow_html=True,
    )


def metric_card(
    label: str,
    value: str | int | float,
    detail: str | None = None,
    *,
    tone: Literal["blue", "cyan", "green", "amber", "red"] = "blue",
) -> None:
    """Render a compact, accessible metric card."""
    detail_html = (
        f'<div class="pp-metric-detail">{escape(detail)}</div>' if detail else ""
    )
    st.markdown(
        f'<div class="pp-metric-card pp-tone-{tone}">'
        f'<div class="pp-metric-label">{escape(label)}</div>'
        f'<div class="pp-metric-value">{escape(str(value))}</div>'
        f"{detail_html}</div>",
        unsafe_allow_html=True,
    )


def status_badge(
    label: str,
    *,
    tone: Literal["blue", "cyan", "green", "amber", "red"] = "blue",
) -> None:
    """Render a compact status pill."""
    st.markdown(
        f'<span class="pp-status-badge pp-tone-{tone}">{escape(label)}</span>',
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> None:
    """Render a titled information card with escaped text."""
    st.markdown(
        f'<div class="pp-info-card"><h3>{escape(title)}</h3>'
        f"<p>{escape(body)}</p></div>",
        unsafe_allow_html=True,
    )


def warning_message(message: str, *, title: str = "Attention") -> None:
    """Render an accessible warning callout."""
    st.markdown(
        f'<div class="pp-warning-card" role="alert">'
        f'<strong>{escape(title)}</strong><span>{escape(message)}</span></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, message: str) -> None:
    """Render a friendly empty-state panel."""
    st.markdown(
        f'<div class="pp-empty-state"><span class="pp-empty-mark" aria-hidden="true">⌕</span>'
        f"<strong>{escape(title)}</strong><p>{escape(message)}</p></div>",
        unsafe_allow_html=True,
    )


@contextmanager
def loading_indicator(message: str = "Loading…") -> Iterator[None]:
    """Show Streamlit's native loading indicator around an operation."""
    with st.spinner(message):
        yield


@contextmanager
def result_container(title: str | None = None) -> Iterator[None]:
    """Group related output inside a bordered native Streamlit container."""
    with st.container(border=True):
        if title:
            section_header(title)
        yield


def primary_button(label: str, **kwargs: Any) -> bool:
    """Render a native primary Streamlit button."""
    return st.button(label, type="primary", **kwargs)


def secondary_button(label: str, **kwargs: Any) -> bool:
    """Render a native secondary Streamlit button."""
    return st.button(label, type="secondary", **kwargs)
