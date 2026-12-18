"""
Shared styling and FastAPI client helpers for the Streamlit frontend.

Keeps theme colors, card styles, and API error handling consistent across all
pages without introducing complex frontend abstractions.
"""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

COLORS = {
    "bg_primary": "#0B1020",
    "bg_secondary": "#111827",
    "bg_card": "#172033",
    "accent_primary": "#8B5CF6",
    "accent_secondary": "#06B6D4",
    "success": "#10B981",
    "warning": "#F59E0B",
    "error": "#EF4444",
    "text_main": "#F8FAFC",
    "text_secondary": "#94A3B8",
}


def get_backend_url() -> str:
    """Resolve FastAPI backend URL from Streamlit secrets, env var, or default."""
    try:
        if "BACKEND_URL" in st.secrets:
            return str(st.secrets["BACKEND_URL"]).rstrip("/")
    except Exception:
        pass
    return os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


def apply_custom_theme() -> None:
    """Inject consistent dark SaaS styling across Streamlit pages."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {COLORS["bg_primary"]};
                color: {COLORS["text_main"]};
            }}
            [data-testid="stSidebar"] {{
                background-color: {COLORS["bg_secondary"]};
                border-right: 1px solid #1E293B;
            }}
            .saas-card {{
                background-color: {COLORS["bg_card"]};
                border: 1px solid #263248;
                border-radius: 12px;
                padding: 1.15rem 1.25rem;
                margin-bottom: 0.9rem;
            }}
            .kpi-label {{
                color: {COLORS["text_secondary"]};
                font-size: 0.82rem;
                font-weight: 500;
                letter-spacing: 0.02em;
                margin-bottom: 0.3rem;
            }}
            .kpi-value {{
                color: {COLORS["text_main"]};
                font-size: 1.85rem;
                font-weight: 700;
                line-height: 1.2;
            }}
            .kpi-sub {{
                color: {COLORS["text_secondary"]};
                font-size: 0.78rem;
                margin-top: 0.25rem;
            }}
            .badge {{
                display: inline-block;
                padding: 0.22rem 0.6rem;
                border-radius: 999px;
                font-size: 0.75rem;
                font-weight: 600;
                margin-right: 0.35rem;
            }}
            .badge-purple {{
                background: rgba(139, 92, 246, 0.18);
                color: #C4B5FD;
                border: 1px solid rgba(139, 92, 246, 0.45);
            }}
            .badge-cyan {{
                background: rgba(6, 182, 212, 0.16);
                color: #67E8F9;
                border: 1px solid rgba(6, 182, 212, 0.45);
            }}
            .badge-green {{
                background: rgba(16, 185, 129, 0.16);
                color: #6EE7B7;
                border: 1px solid rgba(16, 185, 129, 0.45);
            }}
            .badge-amber {{
                background: rgba(245, 158, 11, 0.16);
                color: #FCD34D;
                border: 1px solid rgba(245, 158, 11, 0.45);
            }}
            .badge-red {{
                background: rgba(239, 68, 68, 0.16);
                color: #FCA5A5;
                border: 1px solid rgba(239, 68, 68, 0.45);
            }}
            .hero-title {{
                background: linear-gradient(90deg, {COLORS["text_main"]}, #C4B5FD);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-weight: 800;
                font-size: 2.1rem;
                margin-bottom: 0.25rem;
            }}
            .muted {{
                color: {COLORS["text_secondary"]};
                font-size: 0.92rem;
            }}
            .response-box {{
                background-color: {COLORS["bg_card"]};
                border-left: 4px solid {COLORS["accent_primary"]};
                border-radius: 8px;
                padding: 1rem 1.15rem;
                margin: 0.6rem 0;
            }}
            .refusal-box {{
                background-color: rgba(245, 158, 11, 0.08);
                border-left: 4px solid {COLORS["warning"]};
                border-radius: 8px;
                padding: 1rem 1.15rem;
                margin: 0.6rem 0;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean KPI card matching the dark SaaS theme."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="saas-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 15) -> tuple[Any, str | None]:
    """Perform a GET request against FastAPI and return (json_data, error_message)."""
    url = f"{get_backend_url()}{path}"
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, (
            f"Cannot connect to the FastAPI backend at `{get_backend_url()}`. "
            "Start it with: `uvicorn app.main:app --reload --port 8000`"
        )
    except requests.exceptions.HTTPError as exc:
        return None, f"Backend returned an error ({resp.status_code}): {exc}"
    except Exception as exc:
        return None, f"Unexpected API error: {exc}"


def api_post(path: str, payload: dict[str, Any] | None = None, timeout: int = 60) -> tuple[Any, str | None]:
    """Perform a POST request against FastAPI and return (json_data, error_message)."""
    url = f"{get_backend_url()}{path}"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return None, f"Request failed ({resp.status_code}): {detail}"
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, (
            f"Cannot connect to the FastAPI backend at `{get_backend_url()}`. "
            "Start it with: `uvicorn app.main:app --reload --port 8000`"
        )
    except Exception as exc:
        return None, f"Unexpected API error: {exc}"
