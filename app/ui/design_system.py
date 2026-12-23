"""Shared visual theme injection for the Streamlit application."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_STYLESHEET = Path(__file__).with_name("styles") / "theme.css"
_STYLE_FLAG = "_roadguard_styles_injected"


def apply_global_styles() -> None:
    """Inject the shared stylesheet once per Streamlit script run."""
    if st.session_state.get(_STYLE_FLAG):
        return
    stylesheet = _STYLESHEET.read_text(encoding="utf-8")
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)
    st.session_state[_STYLE_FLAG] = True


__all__ = ["apply_global_styles"]
