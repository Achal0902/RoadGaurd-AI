from app import auth
from app.ui.components import (
    NAV_ACTIVE_PAGE_KEY,
    NAV_PAGE_STATE_KEY,
    NAV_REQUESTED_STATE_KEY,
)


def set_page(app, page: str) -> None:
    app.session_state[NAV_PAGE_STATE_KEY] = page
    app.session_state[NAV_ACTIVE_PAGE_KEY] = page
    app.session_state[NAV_REQUESTED_STATE_KEY] = True


def sign_in(
    app,
    email="phase1.user@example.com",
    full_name="Phase One User",
    password="Phase1Pass123",
    mobile="9876543210",
):
    try:
        user = auth.login_user(email, password)
    except ValueError:
        user = auth.register_user(full_name, email, mobile, password)
    app.session_state["user"] = {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
    }
    app.session_state["auth_token"] = auth.issue_session_token(user.id, user.role)
    return user
