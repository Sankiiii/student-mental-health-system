"""Role-based authentication and authorization helpers for Flask routes."""

from __future__ import annotations

from functools import wraps
from typing import Any, Callable

from flask import flash, redirect, session, url_for


def login_required(role: str | None = None) -> Callable[..., Any]:
    """Require an authenticated user session and optionally enforce a specific role."""

    def decorator(view_func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view_func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if "user_id" not in session:
                flash("Please sign in to access this page.", "warning")
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("You do not have permission to view that section.", "danger")
                if session.get("role") == "counselor":
                    return redirect(url_for("counselor_dashboard"))
                return redirect(url_for("student_history"))
            return view_func(*args, **kwargs)

        return wrapped

    return decorator
