"""Product-grade UI system and Overview dashboard for AITEL v2.1.0."""
from __future__ import annotations

import html
from typing import Any, Callable

import pandas as pd
import streamlit as st

from aitel import benchmarking


_DARK_TOKENS = {
    "mode": "dark",
    "bg": "#0B1120",
    "sidebar": "#0A1220",
    "surface": "#111B2D",
    "surface_alt": "#162238",
    "border": "#26354A",
    "text": "#F1F5F9",
    "text_muted": "#94A3B8",
    "text_subtle": "#64748B",
    "indigo": "#6366F1",
    "cyan": "#22D3EE",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "violet": "#8B5CF6",
    "info": "#38BDF8",
    "active_bg": "rgba(99, 102, 241, 0.14)",
    "hover_bg": "rgba(148, 163, 184, 0.08)",
    "track": "rgba(148, 163, 184, 0.09)",
    "grid_line": "rgba(148, 163, 184, 0.14)",
}

_LIGHT_TOKENS = {
    "mode": "light",
    "bg": "#F8FAFC",
    "sidebar": "#FFFFFF",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F5F9",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "text_muted": "#475569",
    "text_subtle": "#64748B",
    "indigo": "#4F46E5",
    "cyan": "#0891B2",
    "green": "#16A34A",
    "amber": "#D97706",
    "red": "#DC2626",
    "violet": "#7C3AED",
    "info": "#0284C7",
    "active_bg": "rgba(79, 70, 229, 0.10)",
    "hover_bg": "rgba(15, 23, 42, 0.05)",
    "track": "rgba(15, 23, 42, 0.06)",
    "grid_line": "rgba(15, 23, 42, 0.10)",
}

_STATUS_STYLES: dict[str, tuple[str, str]] = {
    "completed": ("green", ":material/check_circle:"),
    "complete": ("green", ":material/check_circle:"),
    "approved": ("green", ":material/verified:"),
    "approved_demo": ("blue", ":material/science:"),
    "compared": ("green", ":material/check_circle:"),
    "partial": ("blue", ":material/rule:"),
    "pass": ("green", ":material/check_circle:"),
    "resolved": ("green", ":material/task_alt:"),
    "configured": ("green", ":material/key:"),
    "pending": ("orange", ":material/schedule:"),
    "in_progress": ("orange", ":material/pending:"),
    "in review": ("orange", ":material/pending:"),
    "awaiting_review": ("orange", ":material/hourglass_top:"),
    "queued": ("orange", ":material/schedule:"),
    "running": ("blue", ":material/sync:"),
    "draft": ("orange", ":material/edit_note:"),
    "correction_requested": ("orange", ":material/edit:"),
    "needs correction": ("orange", ":material/edit:"),
    "partially_completed": ("orange", ":material/warning:"),
    "insufficient_evidence": ("orange", ":material/help:"),
    "inconclusive": ("orange", ":material/warning:"),
    "not configured": ("gray", ":material/key_off:"),
    "failed": ("red", ":material/error:"),
    "error": ("red", ":material/error:"),
    "rejected": ("red", ":material/cancel:"),
    "reject": ("red", ":material/cancel:"),
    "escalated": ("red", ":material/priority_high:"),
    "critical": ("red", ":material/error:"),
    "high": ("red", ":material/warning:"),
    "open": ("blue", ":material/info:"),
    "submitted": ("blue", ":material/outbox:"),
    "reviewed": ("green", ":material/fact_check:"),
    "archived": ("gray", ":material/archive:"),
}


def theme_tokens() -> dict[str, str]:
    """Return active dark or light palette tokens matched to Streamlit's runtime theme."""
    ctx_theme = getattr(getattr(st.context, "theme", None), "type", None)
    return _LIGHT_TOKENS if ctx_theme == "light" else _DARK_TOKENS


def inject_shell_chrome() -> None:
    """Apply restrained Linear/Langfuse layout precision and compact sidebar navigation styling."""
    t = theme_tokens()
    st.html(
        f"""
        <style>
        /* Compact desktop sidebar width & dense navigation list */
        @media (min-width: 769px) {{
            section[data-testid="stSidebar"] {{
                min-width: 238px !important;
                max-width: 244px !important;
            }}
        }}
        [data-testid="stSidebarHeader"] {{
            padding-bottom: 0.25rem;
            margin-bottom: 0.15rem;
        }}
        [data-testid="stSidebarNav"] {{
            padding-top: 0.2rem;
        }}
        [data-testid="stSidebarNav"] ul {{
            padding-top: 0.1rem;
            padding-bottom: 0.25rem;
        }}
        [data-testid="stSidebarNav"] li {{
            margin-bottom: 1px;
        }}
        [data-testid="stSidebarNav"] a,
        [data-testid="stSidebarNavLink"] {{
            min-height: 1.85rem !important;
            padding: 0.22rem 0.55rem !important;
            border-radius: 6px !important;
            font-size: 0.82rem !important;
            line-height: 1.3 !important;
            border-left: 2px solid transparent;
            transition: background-color 120ms ease, border-color 120ms ease;
        }}
        [data-testid="stSidebarNav"] a:hover,
        [data-testid="stSidebarNavLink"]:hover {{
            background-color: {t['hover_bg']} !important;
        }}
        [data-testid="stSidebarNav"] a[aria-current="page"],
        [data-testid="stSidebarNavLink"][aria-current="page"] {{
            background-color: {t['active_bg']} !important;
            border-left: 2px solid {t['indigo']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {{
            font-size: 0.68rem !important;
            font-weight: 650 !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            color: {t['text_subtle']} !important;
            padding-top: 0.55rem !important;
            padding-bottom: 0.15rem !important;
        }}
        /* Main canvas spacing and restrained surface polish */
        [data-testid="stMainBlockContainer"] {{
            max-width: 1480px;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
        }}
        @media (max-width: 640px) {{
            [data-testid="stMainBlockContainer"] {{
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }}
        }}
        /* Prevent KPI card horizontal clipping / overflow on narrow desktop, tablet, and mobile */
        [data-testid="stGrid"] {{
            max-width: 100%;
        }}
        [data-testid="stMetric"] {{
            min-width: 0 !important;
            padding: 0.7rem 0.85rem !important;
            border-radius: 8px !important;
            overflow-wrap: anywhere;
        }}
        [data-testid="stMetricLabel"] {{
            font-size: 0.78rem !important;
            color: {t['text_muted']} !important;
        }}
        [data-testid="stMetricLabel"] p {{
            white-space: normal !important;
            line-height: 1.25 !important;
        }}
        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.025em;
            font-size: 1.45rem !important;
            line-height: 1.2 !important;
        }}
        [data-testid="stColumn"] {{
            min-width: 0 !important;
        }}
        [data-testid="stDataFrame"] {{
            max-width: 100% !important;
        }}
        @media (max-width: 1024px) {{
            [data-testid="stHorizontalBlock"]:has([data-testid="stDataFrame"]) {{
                flex-wrap: wrap !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stDataFrame"]) > [data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 0 !important;
            }}
        }}
        @media (max-width: 768px) {{
            [data-testid="stGrid"] {{
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)) !important;
            }}
        }}
        @media (max-width: 640px) {{
            [data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]),
            [data-testid="stHorizontalBlock"]:has([data-testid="stButton"]) {{
                flex-wrap: wrap !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) > [data-testid="stColumn"],
            [data-testid="stHorizontalBlock"]:has([data-testid="stButton"]) > [data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                width: 100% !important;
                min-width: 0 !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stDownloadButton"]) button,
            [data-testid="stHorizontalBlock"]:has([data-testid="stButton"]) button {{
                width: 100% !important;
            }}
        }}
        @media (max-width: 480px) {{
            [data-testid="stGrid"] {{
                grid-template-columns: 1fr !important;
            }}
        }}
        [data-testid="stPageLink-NavLink"] {{
            border-radius: 6px !important;
            padding: 0.25rem 0.45rem !important;
            transition: background-color 120ms ease;
        }}
        [data-testid="stPageLink-NavLink"]:hover {{
            background-color: {t['hover_bg']} !important;
        }}
        [data-testid="stExpander"] details {{
            border-color: {t['border']} !important;
            border-radius: 6px !important;
        }}
        </style>
        """
    )


def render_top_bar(
    section_name: str,
    page_title: str,
    *,
    actor: str,
    db_name: str,
    schema_version: int,
    app_version: str,
    parallel_configured: bool,
    openai_configured: bool,
) -> None:
    """Render a compact product top header bar with breadcrumb and workspace telemetry."""
    t = theme_tokens()
    sec = html.escape(section_name)
    pg = html.escape(page_title)
    act = html.escape(actor or "demo-annotator")
    dbn = html.escape(db_name)
    ver = html.escape(app_version)

    p_dot = t["green"] if parallel_configured else t["text_subtle"]
    o_dot = t["green"] if openai_configured else t["text_subtle"]
    p_text = "Parallel: configured" if parallel_configured else "Parallel: unset"
    o_text = "OpenAI: configured" if openai_configured else "OpenAI: unset"

    st.html(
        f"""
        <div style="
            display:flex;
            flex-wrap:wrap;
            align-items:center;
            justify-content:space-between;
            gap:0.6rem 1rem;
            padding:0.45rem 0 0.7rem 0;
            margin-bottom:0.85rem;
            border-bottom:1px solid {t['border']};
        ">
            <div style="display:flex;align-items:center;gap:0.45rem;min-width:0;flex-wrap:wrap;">
                <span style="
                    font-size:0.72rem;font-weight:700;letter-spacing:0.06em;
                    padding:0.14rem 0.45rem;border-radius:4px;
                    background:{t['active_bg']};color:{t['indigo']};
                ">AITEL v{ver}</span>
                <span style="color:{t['text_subtle']};font-size:0.8rem;">/</span>
                <span style="color:{t['text_muted']};font-size:0.82rem;font-weight:500;">{sec}</span>
                <span style="color:{t['text_subtle']};font-size:0.8rem;">/</span>
                <span style="color:{t['text']};font-size:0.85rem;font-weight:650;">{pg}</span>
            </div>
            <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                <span style="
                    font-size:0.74rem;color:{t['text_muted']};
                    background:{t['surface']};border:1px solid {t['border']};
                    padding:0.16rem 0.5rem;border-radius:4px;
                ">@{act}</span>
                <span style="
                    font-size:0.74rem;color:{t['text_muted']};
                    background:{t['surface']};border:1px solid {t['border']};
                    padding:0.16rem 0.5rem;border-radius:4px;
                ">{dbn} · v{schema_version}</span>
                <span style="
                    display:inline-flex;align-items:center;gap:0.32rem;
                    font-size:0.74rem;color:{t['text_muted']};
                    background:{t['surface']};border:1px solid {t['border']};
                    padding:0.16rem 0.5rem;border-radius:4px;
                "><span style="width:6px;height:6px;border-radius:50%;background:{p_dot};"></span>{p_text}</span>
                <span style="
                    display:inline-flex;align-items:center;gap:0.32rem;
                    font-size:0.74rem;color:{t['text_muted']};
                    background:{t['surface']};border:1px solid {t['border']};
                    padding:0.16rem 0.5rem;border-radius:4px;
                "><span style="width:6px;height:6px;border-radius:50%;background:{o_dot};"></span>{o_text}</span>
            </div>
        </div>
        """
    )


def _friendly_label(field: str) -> str:
    return field.replace("_", " ").strip().capitalize()


def page_header(
    title: str,
    subtitle: str,
    *,
    icon: str | None = None,
    badges: list[tuple[str, str, str | None]] | None = None,
    use_title: bool = False,
) -> None:
    """Render a tight, scannable workspace heading with optional inline status badges."""
    with st.container(horizontal=True, vertical_alignment="center"):
        if use_title:
            st.subheader(title, icon=icon, anchor=False)
        else:
            st.subheader(title, icon=icon, anchor=False)
        if badges:
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                for label, color, badge_icon in badges:
                    st.badge(label, color=color, icon=badge_icon)
    if subtitle:
        st.caption(subtitle)


def section_header(title: str, subtitle: str | None = None, *, icon: str | None = None) -> None:
    """Render a clean section heading with optional concise description."""
    st.markdown(f"##### {icon + ' ' if icon else ''}{title}")
    if subtitle:
        st.caption(subtitle)


def empty_state(
    message: str,
    *,
    hint: str | None = None,
    icon: str = ":material/inbox:",
) -> None:
    """Render a restrained, informative empty state without misleading chart axes."""
    t = theme_tokens()
    msg_esc = html.escape(message)
    hint_esc = html.escape(hint) if hint else ""
    hint_html = f'<div style="margin-top:0.2rem;font-size:0.78rem;color:{t["text_subtle"]};">{hint_esc}</div>' if hint_esc else ""
    st.html(
        f"""
        <div style="
            padding:0.75rem 0.95rem;
            border-radius:6px;
            background:{t['surface_alt']};
            border:1px dashed {t['border']};
            color:{t['text_muted']};
            font-size:0.83rem;
        ">
            <div style="font-weight:600;color:{t['text']};">{msg_esc}</div>
            {hint_html}
        </div>
        """
    )


def status_badge(status: str, *, label: str | None = None) -> None:
    """Render a semantic Streamlit badge for workflow or evaluation status."""
    key = str(status or "").strip().lower()
    color, icon = _STATUS_STYLES.get(key, ("blue", ":material/info:"))
    st.badge(label or str(status), color=color, icon=icon)


def kpi_grid(
    items: list[dict[str, Any]],
    *,
    columns: int = 4,
    min_column_width: int = 190,
    row_height: int | str = "content",
) -> None:
    """Render a responsive grid of single-bordered, equal-height KPI cards without overflow."""
    if not items:
        return
    cols = max(1, min(int(columns), len(items)))
    with st.grid(cols, min_column_width=min_column_width, row_height=row_height, gap="small"):
        for item in items:
            kwargs: dict[str, Any] = {
                "border": True,
                "height": "stretch",
            }
            if item.get("delta") is not None:
                kwargs["delta"] = item["delta"]
            if item.get("delta_color") is not None:
                kwargs["delta_color"] = item["delta_color"]
            if item.get("delta_description"):
                kwargs["delta_description"] = item["delta_description"]
            if item.get("help"):
                kwargs["help"] = item["help"]
            if item.get("icon"):
                kwargs["icon"] = item["icon"]
            if item.get("format"):
                kwargs["format"] = item["format"]
            st.metric(item["label"], item["value"], **kwargs)


def data_table(
    records: list[dict[str, Any]] | pd.DataFrame,
    *,
    alt: str,
    column_config: dict[str, Any] | None = None,
    empty_message: str = "No saved records are available yet.",
    empty_hint: str | None = None,
    height: int | str | None = None,
) -> None:
    """Render a formatted dataframe or a consistent empty state when no records exist."""
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    if frame.empty:
        empty_state(empty_message, hint=empty_hint)
        return
    kwargs: dict[str, Any] = {
        "hide_index": True,
        "width": "stretch",
        "alt": alt,
    }
    if column_config:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = height
    st.dataframe(frame, **kwargs)


def build_bar_chart_option(
    frame: pd.DataFrame,
    category_field: str,
    value_field: str,
    *,
    horizontal: bool = False,
    integer_axis: bool = True,
    value_max: int | float | None = None,
    value_label: str | None = None,
    value_format: str | None = None,
) -> dict[str, Any]:
    """Build a compact, theme-aware ECharts bar specification backed by ``dataset.source``."""
    fmt = value_format if value_format is not None else ("%,d" if integer_axis else "%.2f")
    series_name = value_label or _friendly_label(value_field)

    value_axis: dict[str, Any] = {
        "type": "value",
        "min": 0,
        "axisLabel": {"formatter": fmt, "fontSize": 11},
        "splitLine": {"lineStyle": {"type": "dashed", "opacity": 0.35}},
    }
    if integer_axis:
        value_axis["minInterval"] = 1
    if value_max is not None:
        value_axis["max"] = value_max

    tooltip: dict[str, Any] = {
        "trigger": "axis",
        "axisPointer": {"type": "shadow"},
        "valueFormatter": fmt,
    }

    if horizontal:
        return {
            "dataset": {"source": frame},
            "tooltip": tooltip,
            "grid": {"left": 8, "right": 34, "top": 8, "bottom": 12, "containLabel": True},
            "xAxis": value_axis,
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisLabel": {"width": 165, "overflow": "truncate", "fontSize": 11},
            },
            "series": [
                {
                    "type": "bar",
                    "name": series_name,
                    "encode": {"x": value_field, "y": category_field},
                    "barWidth": 14,
                    "barMaxWidth": 18,
                    "showBackground": True,
                    "backgroundStyle": {"color": "rgba(148, 163, 184, 0.08)", "borderRadius": 3},
                    "label": {"show": True, "position": "right", "fontSize": 11},
                }
            ],
        }

    return {
        "dataset": {"source": frame},
        "tooltip": tooltip,
        "grid": {"left": 8, "right": 12, "top": 22, "bottom": 12, "containLabel": True},
        "xAxis": {
            "type": "category",
            "axisLabel": {"rotate": 16 if len(frame) > 4 else 0, "overflow": "truncate", "fontSize": 11},
        },
        "yAxis": value_axis,
        "series": [
            {
                "type": "bar",
                "name": series_name,
                "encode": {"x": category_field, "y": value_field},
                "barMaxWidth": 28,
                "showBackground": True,
                "backgroundStyle": {"color": "rgba(148, 163, 184, 0.08)", "borderRadius": 3},
                "label": {"show": True, "position": "top", "fontSize": 11},
            }
        ],
    }


def dashboard_bar_chart(
    records: list[dict[str, Any]],
    category_field: str,
    value_field: str,
    alt: str,
    *,
    horizontal: bool = False,
    height: int | None = None,
    integer_axis: bool = True,
    value_max: int | float | None = None,
    value_label: str | None = None,
    value_format: str | None = None,
    empty_message: str = "No saved records are available for this view yet.",
    empty_hint: str | None = None,
) -> None:
    """Render a consistent, theme-aware ECharts bar chart from saved dashboard records."""
    frame = pd.DataFrame(records)
    if frame.empty or category_field not in frame or value_field not in frame:
        empty_state(empty_message, hint=empty_hint, icon=":material/bar_chart:")
        return

    chart_height = height
    if chart_height is None:
        chart_height = min(460, max(125, 42 + 34 * len(frame))) if horizontal else 220

    option = build_bar_chart_option(
        frame,
        category_field,
        value_field,
        horizontal=horizontal,
        integer_axis=integer_axis,
        value_max=value_max,
        value_label=value_label,
        value_format=value_format,
    )
    st.echarts_chart(option, alt=alt, height=chart_height, theme="streamlit")


def build_grouped_bar_chart_option(
    wide_frame: pd.DataFrame,
    category_field: str,
    *,
    value_max: int | float | None = 5,
    value_format: str = "%.2f",
) -> dict[str, Any]:
    """Build a theme-aware grouped ECharts bar chart option for multi-run comparisons."""
    value_cols = [str(col) for col in wide_frame.columns if col != category_field]
    y_axis: dict[str, Any] = {
        "type": "value",
        "min": 0,
        "axisLabel": {"formatter": value_format, "fontSize": 11},
        "splitLine": {"lineStyle": {"type": "dashed", "opacity": 0.35}},
    }
    if value_max is not None:
        y_axis["max"] = value_max
    return {
        "legend": {"type": "scroll", "bottom": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": value_format},
        "grid": {"left": 10, "right": 14, "top": 18, "bottom": 42, "containLabel": True},
        "dataset": {"source": wide_frame},
        "xAxis": {
            "type": "category",
            "axisLabel": {"rotate": 16 if len(wide_frame) > 4 else 0, "overflow": "truncate", "fontSize": 11},
        },
        "yAxis": y_axis,
        "series": [
            {
                "type": "bar",
                "name": col,
                "encode": {"x": category_field, "y": col},
                "barMaxWidth": 22,
            }
            for col in value_cols
        ],
    }


def dashboard_grouped_bar_chart(
    wide_frame: pd.DataFrame,
    category_field: str,
    alt: str,
    *,
    height: int = 290,
    value_max: int | float | None = 5,
    value_format: str = "%.2f",
    empty_message: str = "No grouped comparison records are available yet.",
) -> None:
    """Render a theme-aware grouped ECharts bar chart from a wide DataFrame."""
    if wide_frame.empty or category_field not in wide_frame:
        empty_state(empty_message, icon=":material/bar_chart:")
        return
    option = build_grouped_bar_chart_option(
        wide_frame,
        category_field,
        value_max=value_max,
        value_format=value_format,
    )
    st.echarts_chart(option, alt=alt, height=height, theme="streamlit")


def build_trend_chart_option(
    trend: pd.DataFrame,
    *,
    x_field: str = "day",
    integer_axis: bool = True,
    value_max: int | float | None = None,
    value_format: str | None = None,
) -> dict[str, Any]:
    """Build a theme-aware ECharts multi-series area-line option for time series."""
    fmt = value_format if value_format is not None else ("%,d" if integer_axis else "%.2f")
    series = [
        {
            "type": "line",
            "name": str(column),
            "encode": {"x": x_field, "y": str(column)},
            "showSymbol": len(trend) <= 14,
            "symbolSize": 5,
            "lineStyle": {"width": 2},
            "areaStyle": {"opacity": 0.10},
            "smooth": False,
        }
        for column in trend.columns
        if column != x_field
    ]
    y_axis: dict[str, Any] = {
        "type": "value",
        "min": 0,
        "axisLabel": {"formatter": fmt, "fontSize": 11},
        "splitLine": {"lineStyle": {"type": "dashed", "opacity": 0.35}},
    }
    if integer_axis:
        y_axis["minInterval"] = 1
    if value_max is not None:
        y_axis["max"] = value_max

    option: dict[str, Any] = {
        "legend": {"type": "scroll", "bottom": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": fmt},
        "grid": {"left": 10, "right": 14, "top": 14, "bottom": 42, "containLabel": True},
        "dataset": {"source": trend},
        "xAxis": {"type": "category", "axisLabel": {"fontSize": 11}},
        "yAxis": y_axis,
        "series": series,
    }
    if len(trend) >= 14:
        option["dataZoom"] = [{"type": "inside"}]
    return option


def dashboard_trend_chart(
    daily: list[dict[str, Any]],
    alt: str,
    *,
    height: int = 245,
    x_field: str = "day",
    series_field: str = "module",
    value_field: str = "records",
    min_points: int = 2,
    empty_message: str = "Activity trends will appear after records exist on at least two dates.",
) -> None:
    """Render a time-series ECharts area-line chart or an explicit empty state."""
    if not daily or len({x[x_field] for x in daily}) < min_points:
        empty_state(empty_message, icon=":material/show_chart:")
        return

    trend = (
        pd.DataFrame(daily)
        .pivot_table(index=x_field, columns=series_field, values=value_field, aggfunc="sum", fill_value=0)
        .sort_index()
        .reset_index()
    )
    trend[x_field] = trend[x_field].astype(str)
    option = build_trend_chart_option(trend, x_field=x_field)
    st.echarts_chart(option, alt=alt, height=height, theme="streamlit")


def _render_overview_telemetry_hierarchy(dashboard: dict[str, Any]) -> None:
    """Render a two-tier Langfuse/Linear metric hierarchy covering all 8 workspace KPIs."""
    t = theme_tokens()
    counts = dashboard["top_metrics"]
    ev = dashboard["evaluations"]
    benchmark = dashboard["benchmarking"]
    training = dashboard["training"]

    auto_total = sum(x["records"] for x in ev["automated_completion"])
    auto_done = sum(x["records"] for x in ev["automated_completion"] if x["status"] == "completed")
    auto_pct = f"{auto_done / auto_total:.0%} complete" if auto_total else "no runs"
    open_flags = sum(x["records"] for x in training["qc_queue"])

    primary_cards = [
        {
            "accent": t["indigo"],
            "eyebrow": "ANNOTATION THROUGHPUT",
            "title": "Completed Annotations",
            "value": f"{counts['completed_annotations']:,}",
            "detail": f"{counts['completed_legacy_tasks']:,} legacy · {counts['completed_real_quality_annotations']:,} real quality",
        },
        {
            "accent": t["cyan"],
            "eyebrow": "HUMAN RUBRIC",
            "title": "Human Evaluations",
            "value": f"{counts['human_evaluations']:,}",
            "detail": f"{counts['automated_evaluations']:,} automated · {auto_pct}",
        },
        {
            "accent": t["green"],
            "eyebrow": "MODEL INTELLIGENCE",
            "title": "Benchmark Runs",
            "value": f"{counts['benchmark_runs']:,}",
            "detail": f"{counts['benchmark_datasets']:,} dataset(s) · {benchmark['prompt_versions']:,} prompt version(s)",
        },
        {
            "accent": t["violet"],
            "eyebrow": "QUALITY OPERATIONS",
            "title": "Calibration Attempts",
            "value": f"{counts['calibration_attempts']:,}",
            "detail": f"{counts['quality_control_actions']:,} QC actions · {open_flags:,} open flags",
        },
    ]

    secondary_items = [
        ("Annotation Tasks", f"{counts['annotation_tasks']:,}", "Legacy tasks"),
        ("Automated Evaluations", f"{counts['automated_evaluations']:,}", "Provider-assisted runs"),
        ("Benchmark Datasets", f"{counts['benchmark_datasets']:,}", "Profiled Golden Datasets"),
        ("Quality-Control Actions", f"{counts['quality_control_actions']:,}", "Audited QC events"),
    ]

    cards_html = "".join(
        f"""
        <div style="
            background:{t['surface']};
            border:1px solid {t['border']};
            border-top:2px solid {c['accent']};
            border-radius:6px;
            padding:0.85rem 1rem 0.8rem 1rem;
            display:flex;
            flex-direction:column;
            justify-content:space-between;
            min-width:0;
        ">
            <div style="font-size:0.66rem;font-weight:700;letter-spacing:0.07em;color:{t['text_subtle']};">
                {html.escape(c['eyebrow'])}
            </div>
            <div style="font-size:0.84rem;font-weight:600;color:{t['text_muted']};margin-top:0.2rem;">
                {html.escape(c['title'])}
            </div>
            <div style="
                font-size:1.85rem;font-weight:700;line-height:1.15;
                font-variant-numeric:tabular-nums;letter-spacing:-0.03em;
                color:{t['text']};margin:0.35rem 0 0.3rem 0;
            ">
                {html.escape(c['value'])}
            </div>
            <div style="font-size:0.75rem;color:{t['text_subtle']};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                {html.escape(c['detail'])}
            </div>
        </div>
        """
        for c in primary_cards
    )

    sec_html = "".join(
        f"""
        <div style="
            padding:0.55rem 0.85rem;
            display:flex;
            align-items:baseline;
            justify-content:space-between;
            gap:0.5rem;
            border-right:1px solid {t['border']};
            min-width:0;
        ">
            <div style="min-width:0;">
                <div style="font-size:0.76rem;font-weight:600;color:{t['text_muted']};">{html.escape(label)}</div>
                <div style="font-size:0.69rem;color:{t['text_subtle']};">{html.escape(hint)}</div>
            </div>
            <div style="font-size:1.15rem;font-weight:700;font-variant-numeric:tabular-nums;color:{t['text']};">
                {html.escape(val)}
            </div>
        </div>
        """
        for label, val, hint in secondary_items
    )

    st.html(
        f"""
        <style>
        .aitel-hero-grid {{
            display:grid;
            grid-template-columns:repeat(4, minmax(0, 1fr));
            gap:0.75rem;
            margin-bottom:0.65rem;
        }}
        .aitel-sec-strip {{
            display:grid;
            grid-template-columns:repeat(4, minmax(0, 1fr));
            background:{t['surface_alt']};
            border:1px solid {t['border']};
            border-radius:6px;
            overflow:hidden;
            margin-bottom:0.55rem;
        }}
        .aitel-sec-strip > div:last-child {{
            border-right:none !important;
        }}
        @media (max-width: 1024px) {{
            .aitel-hero-grid, .aitel-sec-strip {{
                grid-template-columns:repeat(2, minmax(0, 1fr));
            }}
            .aitel-sec-strip > div {{
                border-bottom:1px solid {t['border']};
            }}
        }}
        @media (max-width: 640px) {{
            .aitel-hero-grid, .aitel-sec-strip {{
                grid-template-columns:1fr;
            }}
            .aitel-sec-strip > div {{
                border-right:none !important;
            }}
        }}
        </style>
        <div class="aitel-hero-grid">{cards_html}</div>
        <div class="aitel-sec-strip">{sec_html}</div>
        """
    )


def _render_evaluation_and_benchmarking_tab(
    dashboard: dict[str, Any],
    regression_report_fn: Callable[[int, int, str], dict[str, Any]],
) -> None:
    """Render AI evaluation, model benchmarking, regression comparison, and RAG evaluation."""
    section_header(
        "AI Evaluation",
        "Human and provider-assisted evaluation counts remain strictly separate.",
        icon=":material/analytics:",
    )
    ev = dashboard["evaluations"]
    automated_total = sum(x["records"] for x in ev["automated_completion"])
    automated_completed = sum(
        x["records"] for x in ev["automated_completion"] if x["status"] == "completed"
    )
    kpi_grid(
        [
            {"label": "Human evaluations", "value": ev["human"], "format": "%,d", "icon": ":material/person:"},
            {"label": "Automated evaluations", "value": ev["automated"], "format": "%,d", "icon": ":material/smart_toy:"},
            {
                "label": "Automated completion",
                "value": f"{automated_completed / automated_total:.0%}" if automated_total else "—",
                "icon": ":material/check_circle:",
                "help": "Completed automated runs divided by all saved automated runs.",
            },
        ],
        columns=3,
        min_column_width=190,
    )

    ecol, eact = st.columns(2, gap="small")
    with ecol:
        with st.container(border=True, height="stretch"):
            st.markdown("**Evaluation activity by method**")
            if ev["human"] or ev["automated"]:
                dashboard_bar_chart(
                    [
                        {"method": "Human", "records": ev["human"]},
                        {"method": "Automated", "records": ev["automated"]},
                    ],
                    "method",
                    "records",
                    "Saved human and automated evaluation records",
                    horizontal=True,
                    value_label="Records",
                )
            else:
                empty_state(
                    "No evaluation records are available yet.",
                    hint="Save a human evaluation or run an automated evaluation to populate this view.",
                    icon=":material/analytics:",
                )
            if ev["automated_completion"]:
                data_table(
                    ev["automated_completion"],
                    alt="Automated evaluation records grouped by status",
                    column_config={
                        "status": st.column_config.TextColumn("Automated status"),
                        "records": st.column_config.NumberColumn("Runs", format="%,d"),
                    },
                )
    with eact:
        with st.container(border=True, height="stretch"):
            st.markdown("**Available benchmark categories**")
            dashboard_bar_chart(
                ev["categories"],
                "category",
                "profiles",
                "Available benchmark profiles grouped by evaluation category",
                horizontal=True,
                value_label="Profiles",
                empty_message="No benchmark categories are registered yet.",
                empty_hint="Create a benchmark dataset in Model Benchmarking → Benchmark Datasets.",
            )

    st.markdown("**Recent evaluation activity**")
    data_table(
        ev["recent"],
        alt="Recent human, automated and RAG evaluation records",
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
            "module": st.column_config.TextColumn("Module"),
            "status": st.column_config.TextColumn("Status"),
        },
        empty_message="No evaluation records are available yet.",
        empty_hint="Recent human, automated, benchmark and RAG evaluation records will appear here.",
    )

    section_header(
        "Model Benchmarking",
        "Version-pinned benchmark runs, prompt usage, and like-for-like paired regression comparisons.",
        icon=":material/model_training:",
    )
    benchmark = dashboard["benchmarking"]
    kpi_grid(
        [
            {"label": "Benchmark runs", "value": benchmark["runs"], "format": "%,d", "icon": ":material/play_circle:"},
            {"label": "Prompt versions", "value": benchmark["prompt_versions"], "format": "%,d", "icon": ":material/description:"},
            {"label": "Runs using a saved prompt", "value": benchmark["prompt_runs"], "format": "%,d", "icon": ":material/link:"},
        ],
        columns=3,
        min_column_width=190,
    )

    bm_left, bm_right = st.columns(2, gap="small")
    with bm_left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Runs by provider and model**")
            dashboard_bar_chart(
                [
                    {"model": f"{x['provider_id']} · {x['requested_model']}", "runs": x["run_count"]}
                    for x in benchmark["models"]
                ],
                "model",
                "runs",
                "Saved benchmark runs grouped by provider and model",
                horizontal=True,
                value_label="Runs",
                empty_message="No benchmark runs are available.",
                empty_hint="Create and run a benchmark in Model Benchmarking → Response Collection.",
            )
    with bm_right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Available benchmark profiles**")
            data_table(
                benchmark["categories"],
                alt="Benchmark profile categories and counts",
                column_config={
                    "category": st.column_config.TextColumn("Category"),
                    "profiles": st.column_config.NumberColumn("Profiles", format="%,d"),
                },
                empty_message="No benchmark profiles are available yet.",
            )

    with st.container(border=True):
        st.markdown("**Paired regression comparison**")
        if len(benchmark["available_runs"]) >= 2:
            run_options = benchmark["available_runs"]
            option_ids = [int(x["id"]) for x in run_options]
            option_label = lambda rid: next(
                f"Run #{x['id']} · {x['dataset_name']} v{x['version_number']} · {x['provider_id']} / {x['requested_model']}"
                for x in run_options
                if int(x["id"]) == rid
            )
            rc1, rc2, rc3 = st.columns([2, 2, 1], gap="small")
            baseline_id = rc1.selectbox(
                "Baseline run",
                option_ids,
                index=1,
                key="dashboard_regression_baseline",
                format_func=option_label,
            )
            new_id = rc2.selectbox(
                "New run",
                option_ids,
                index=0,
                key="dashboard_regression_new",
                format_func=option_label,
            )
            method = rc3.selectbox(
                "Score type",
                ["human", "automated", "rule_based"],
                format_func=lambda x: {"human": "Human", "automated": "Automated", "rule_based": "Rules"}[x],
                key="dashboard_regression_method",
            )
            if baseline_id != new_id:
                regression = regression_report_fn(baseline_id, new_id, method)
                status_badge(
                    regression["classification"],
                    label=f"Regression comparison: {regression['classification']}",
                )
                if regression["classification"] == "inconclusive":
                    st.warning(
                        "These selected runs cannot provide a like-for-like regression result. "
                        "AITEL does not combine incompatible datasets, prompts or scoring settings."
                    )
                for note in regression["warnings"]:
                    st.caption(note)
                if regression["items"]:
                    data_table(
                        regression["items"],
                        alt="Per-criterion paired benchmark regression results",
                        column_config={
                            "criterion": st.column_config.TextColumn("Criterion"),
                            "baseline": st.column_config.NumberColumn("Baseline", format="%.2f"),
                            "new": st.column_config.NumberColumn("New", format="%.2f"),
                            "delta": st.column_config.NumberColumn("Delta", format="%+.2f"),
                            "matched_n": st.column_config.NumberColumn("Matched", format="%,d"),
                            "classification": st.column_config.TextColumn("Outcome"),
                        },
                    )
                if regression["newly_failing_test_ids"]:
                    st.warning(
                        f"New review signals on {len(regression['newly_failing_test_ids'])} paired test case(s)."
                    )
                elif regression["classification"] in {"compared", "partial"}:
                    st.caption(
                        f"Matched test cases: {regression['matched_test_case_count']}; newly failing cases: 0."
                    )
            else:
                st.info("Choose two different runs to see a regression comparison.")
        elif benchmark["available_runs"]:
            empty_state(
                "Save at least two benchmark runs to inspect a paired regression comparison.",
                icon=":material/compare_arrows:",
            )
        else:
            empty_state(
                "No benchmark runs are available.",
                hint="Run comparisons remain separate from stored run history.",
                icon=":material/compare_arrows:",
            )

    section_header(
        "RAG Evaluation",
        "Retrieval quality and generated-answer quality are scored and reported separately.",
        icon=":material/troubleshoot:",
    )
    rag = dashboard["rag"]
    retrieval_scored = sum(1 for value in rag["retrieval"].values() if value["n"])
    generation_scored = sum(1 for value in rag["generation"].values() if value["n"])
    kpi_grid(
        [
            {"label": "Saved RAG reviews", "value": rag["review_count"], "format": "%,d", "icon": ":material/fact_check:"},
            {
                "label": "Retrieval criteria scored",
                "value": f"{retrieval_scored} / {len(rag['retrieval'])}",
                "icon": ":material/manage_search:",
                "help": "Retrieval dimensions with at least one saved human rating.",
            },
            {
                "label": "Answer criteria scored",
                "value": f"{generation_scored} / {len(rag['generation'])}",
                "icon": ":material/chat:",
                "help": "Generated-answer dimensions with at least one saved human rating.",
            },
        ],
        columns=3,
        min_column_width=190,
    )

    retrieval = [
        {"criterion": name.replace("_", " ").title(), "mean": round(value["mean"], 2), "records": value["n"]}
        for name, value in rag["retrieval"].items()
        if value["n"]
    ]
    generation = [
        {"criterion": name.replace("_", " ").title(), "mean": round(value["mean"], 2), "records": value["n"]}
        for name, value in rag["generation"].items()
        if value["n"]
    ]
    if not retrieval and not generation:
        empty_state(
            "No RAG evaluation reviews have been saved yet.",
            hint="Submit a review in Model Benchmarking → RAG Evaluation to see separate retrieval and answer scores.",
            icon=":material/troubleshoot:",
        )
    else:
        rag_left, rag_right = st.columns(2, gap="small")
        rag_columns = {
            "criterion": st.column_config.TextColumn("Criterion"),
            "mean": st.column_config.NumberColumn("Mean (1–5)", format="%.2f"),
            "records": st.column_config.NumberColumn("Reviews", format="%,d"),
        }
        with rag_left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Retrieval quality**")
                dashboard_bar_chart(
                    retrieval,
                    "criterion",
                    "mean",
                    "Mean human retrieval ratings by criterion",
                    horizontal=True,
                    integer_axis=False,
                    value_max=5,
                    value_label="Mean rating",
                    empty_message="No RAG retrieval ratings saved yet.",
                )
                if retrieval:
                    data_table(
                        retrieval,
                        alt="Retrieval relevance, precision and recall scores with sample counts",
                        column_config=rag_columns,
                    )
        with rag_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Generated-answer quality**")
                dashboard_bar_chart(
                    generation,
                    "criterion",
                    "mean",
                    "Mean human answer relevance, faithfulness, groundedness and unsupported-claim ratings",
                    horizontal=True,
                    integer_axis=False,
                    value_max=5,
                    value_label="Mean rating",
                    empty_message="No RAG answer-quality ratings saved yet.",
                )
                if generation:
                    data_table(
                        generation,
                        alt="Generated-answer relevance, faithfulness, groundedness and unsupported-claim scores with sample counts",
                        column_config=rag_columns,
                    )
    st.caption("Retrieval and generated-answer scores are kept separate. Ratings are human judgments and remain descriptive of the saved sample.")


def _render_data_and_language_tab(dashboard: dict[str, Any]) -> None:
    """Render annotation quality, agreement, and Hindi-English language quality."""
    section_header(
        "Annotation Quality",
        "Real reviewer quality metrics exclude synthetic demonstration examples and respect guideline versions.",
        icon=":material/rate_review:",
    )
    quality = dashboard["annotation_quality"]
    agreement = quality["agreement"]

    kpi_grid(
        [
            {"label": "Real examples", "value": quality["examples"], "format": "%,d", "icon": ":material/article:"},
            {"label": "Completed real reviews", "value": quality["completed_reviews"], "format": "%,d", "icon": ":material/check_circle:"},
            {
                "label": "Reviewer labels",
                "value": quality["reviewer_labels"],
                "format": "%,d",
                "icon": ":material/badge:",
                "help": "Distinct recorded reviewer labels, not authenticated accounts.",
            },
            {"label": "Adjudications", "value": quality["adjudications"], "format": "%,d", "icon": ":material/gavel:"},
        ],
        columns=4,
        min_column_width=175,
    )
    kpi_grid(
        [
            {"label": "Paired real examples", "value": agreement["paired_examples"], "format": "%,d", "icon": ":material/compare:"},
            {
                "label": "Exact agreement",
                "value": f"{agreement['exact_agreement']:.1%}" if agreement["exact_agreement"] is not None else "—",
                "icon": ":material/percent:",
                "help": agreement.get("kappa_unavailable_reason") or "Computed only over paired real reviews under the same guideline version.",
            },
            {"label": "Unresolved disagreements", "value": agreement["disagreement_count"], "format": "%,d", "icon": ":material/report_problem:"},
        ],
        columns=3,
        min_column_width=190,
    )
    for warning in agreement["warnings"]:
        st.caption(f"Quality note: {warning}")

    qleft, qright = st.columns(2, gap="small")
    with qleft:
        with st.container(border=True, height="stretch"):
            st.markdown("**Agreement by guideline version**")
            versions = list(agreement.get("by_guideline_version", {}).values())
            version_rows = [
                {key: item.get(key) for key in ("name", "version", "paired_examples", "exact_agreement", "cohen_kappa")}
                for item in versions
            ]
            data_table(
                version_rows,
                alt="Annotation agreement grouped by guideline version",
                column_config={
                    "name": st.column_config.TextColumn("Guideline"),
                    "version": st.column_config.NumberColumn("Version", format="v%d"),
                    "paired_examples": st.column_config.NumberColumn("Paired examples", format="%,d"),
                    "exact_agreement": st.column_config.NumberColumn("Exact agreement", format="percent"),
                    "cohen_kappa": st.column_config.NumberColumn("Cohen's kappa", format="%.3f"),
                },
                empty_message="No paired guideline-linked agreement data yet.",
                empty_hint="Agreement becomes available when two reviewers complete real examples under the same saved guideline version.",
            )
    with qright:
        with st.container(border=True, height="stretch"):
            st.markdown("**Saved annotation activity**")
            active_rows = [x for x in quality["review_activity"] if x.get("records")]
            dashboard_bar_chart(
                active_rows,
                "workflow",
                "records",
                "Saved legacy task and real quality-review activity",
                horizontal=True,
                value_label="Records",
                empty_message="No annotation activity has been saved.",
                empty_hint="Complete a legacy task or guideline-linked real review to see activity here.",
            )

    section_header(
        "Hindi-English Language Quality",
        "Persisted human evaluations across formal Hindi, conversational Hindi, and Hinglish.",
        icon=":material/translate:",
    )
    language = dashboard["language"]
    kpi_grid(
        [
            {"label": "Saved language reviews", "value": language["review_count"], "format": "%,d", "icon": ":material/translate:"},
            {"label": "Hinglish / mixed reviews", "value": language["hinglish_count"], "format": "%,d", "icon": ":material/forum:"},
            {"label": "Reviews with corrections", "value": language["correction_count"], "format": "%,d", "icon": ":material/edit_note:"},
        ],
        columns=3,
        min_column_width=190,
    )

    direction = [{"direction": name, "records": n} for name, n in language["by_direction"].items() if n]
    issues = [{"issue": name, "records": n} for name, n in language["issue_counts"].items() if n]
    if not direction and not issues:
        empty_state(
            "No Hindi-English language reviews have been saved yet.",
            hint="Submit a review in Language Quality → Hindi-English Quality Studio.",
            icon=":material/translate:",
        )
    else:
        lang_left, lang_right = st.columns(2, gap="small")
        with lang_left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Reviews by language direction**")
                dashboard_bar_chart(
                    direction,
                    "direction",
                    "records",
                    "Saved language reviews grouped by direction",
                    horizontal=True,
                    value_label="Reviews",
                    empty_message="No language direction data yet.",
                )
        with lang_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Recorded language issues**")
                dashboard_bar_chart(
                    issues,
                    "issue",
                    "records",
                    "Saved language reviews grouped by recorded issue",
                    horizontal=True,
                    value_label="Tagged reviews",
                    empty_message="No language issues have been tagged yet.",
                )


def _render_training_operations_tab(dashboard: dict[str, Any], counts: dict[str, Any]) -> None:
    """Render training operations, calibration, QC actions, and dataset version status."""
    section_header(
        "Training Operations",
        "Reviewer assignments, blinded calibration progress, quality-control actions, and dataset versions.",
        icon=":material/school:",
    )
    training = dashboard["training"]
    kpi_grid(
        [
            {
                "label": "Recorded Reviewer Labels",
                "value": training["reviewer_labels"],
                "format": "%,d",
                "icon": ":material/badge:",
                "help": "Self-reported labels; AITEL does not authenticate users.",
            },
            {
                "label": "Calibration Attempts",
                "value": counts["calibration_attempts"],
                "format": "%,d",
                "icon": ":material/tune:",
            },
            {
                "label": "Open Quality Flags",
                "value": sum(x["records"] for x in training["qc_queue"]),
                "format": "%,d",
                "icon": ":material/flag:",
            },
        ],
        columns=3,
        min_column_width=190,
    )

    train_left, train_right = st.columns(2, gap="small")
    with train_left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Assignments and calibration**")
            assignment_frame = [
                {"stage": f"Assignment · {x['status']}", "records": x["records"]}
                for x in training["assignments"]
            ]
            assignment_frame += [
                {"stage": f"{x['version_type']} · {x['status']}", "records": x["records"]}
                for x in training["calibration"]
            ]
            dashboard_bar_chart(
                assignment_frame,
                "stage",
                "records",
                "Assignments and calibration attempts by status",
                horizontal=True,
                value_label="Records",
                empty_message="No assignments or calibration attempts saved yet.",
            )
    with train_right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Quality-control actions**")
            dashboard_bar_chart(
                training["qc_actions"],
                "action",
                "records",
                "Saved correction, approval and other quality-control actions",
                horizontal=True,
                value_label="Actions",
                empty_message="No quality-control actions recorded yet.",
            )
            if training["qc_queue"]:
                data_table(
                    training["qc_queue"],
                    alt="Unresolved quality-control flags by status",
                    column_config={
                        "status": st.column_config.TextColumn("Open flag status"),
                        "records": st.column_config.NumberColumn("Flags", format="%,d"),
                    },
                )
            else:
                st.caption("The quality-control queue is clear.")

    with st.expander("Golden dataset versions"):
        data_table(
            training["dataset_versions"],
            alt="Golden dataset versions grouped by status",
            column_config={
                "status": st.column_config.TextColumn("Version status"),
                "records": st.column_config.NumberColumn("Versions", format="%,d"),
            },
            empty_message="No Golden Dataset versions have been saved yet.",
        )


def render_overview_dashboard(
    dashboard: dict[str, Any],
    *,
    parallel_configured: bool,
    openai_configured: bool,
    regression_report_fn: Callable[[int, int, str], dict[str, Any]] = benchmarking.regression_report,
) -> None:
    """Render the redesigned Langfuse/Linear-inspired AITEL Intelligence Dashboard."""
    counts = dashboard["top_metrics"]

    page_header(
        "AITEL Intelligence Dashboard",
        "A live overview of saved activity across the AI training, evaluation and intelligence laboratory.",
        icon=":material/dashboard:",
        use_title=True,
    )

    _render_overview_telemetry_hierarchy(dashboard)

    with st.expander("Metric definitions"):
        st.markdown(
            "- **Annotation Tasks:** Total rows saved in the legacy `tasks` table.\n"
            "- **Completed Annotations:** Legacy tasks marked `Complete` with a non-empty label, plus completed `quality_annotations` on real (`is_demo = 0`) examples.\n"
            "- **Human Evaluations:** Saved seven-criterion human rubric records in `evaluations`.\n"
            "- **Automated Evaluations:** Saved provider-assisted evaluation runs in `automated_evaluations` regardless of final status.\n"
            "- **Benchmark Runs:** Saved model benchmark executions in `benchmark_runs`.\n"
            "- **Benchmark Datasets:** Distinct Golden Datasets that have a `benchmark_profiles` entry.\n"
            "- **Calibration Attempts:** Saved evaluator attempts in `calibration_attempts`.\n"
            "- **Quality-Control Actions:** Saved QC workflow actions in `quality_control_actions`."
        )
        st.caption(
            "All counts come from current SQLite records. Synthetic demo examples never enter agreement statistics, "
            "and no records are seeded by this dashboard."
        )

    section_header(
        "Activity Overview",
        "90-day saved record volume alongside the latest audited actions.",
        icon=":material/monitoring:",
    )
    trend_col, audit_col = st.columns([3, 2], gap="small")
    with trend_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Activity trend · last 90 days**")
            dashboard_trend_chart(
                dashboard["daily_activity"],
                "Saved AITEL activity over time by module",
            )
    with audit_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Recent audit activity**")
            data_table(
                dashboard["recent_activity"],
                alt="Most recent saved AITEL audit events",
                height=245,
                column_config={
                    "action": st.column_config.TextColumn("Action", width="small"),
                    "module": st.column_config.TextColumn("Module"),
                    "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
                },
                empty_message="No audited activity has been saved yet.",
            )

    eval_tab, quality_tab, ops_tab = st.tabs(
        [
            ":material/analytics: Evaluation & Benchmarking",
            ":material/verified: Data & Language Quality",
            ":material/school: Training Operations",
        ]
    )
    with eval_tab:
        _render_evaluation_and_benchmarking_tab(dashboard, regression_report_fn)
    with quality_tab:
        _render_data_and_language_tab(dashboard)
    with ops_tab:
        _render_training_operations_tab(dashboard, counts)


def render_settings_page(
    *,
    parallel_configured: bool,
    openai_configured: bool,
    ollama_status: dict[str, Any] | None = None,
    db_name: str,
    schema_version: int,
    app_version: str,
) -> None:
    """Render Workspace Settings & Provider Configuration without exposing secrets."""
    page_header(
        "Settings & Providers",
        "Local workspace configuration, theme appearance, and optional API provider status. Secret values are never displayed.",
        icon=":material/settings:",
    )

    section_header(
        "Provider Integrations",
        "AITEL reports configuration/health per provider independently and never silently falls back between cloud and local runtimes.",
        icon=":material/hub:",
    )
    pcol, ocol, lcol = st.columns(3, gap="small")
    with pcol:
        with st.container(border=True, height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Parallel Responses API**")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    status_badge(
                        "configured" if parallel_configured else "not configured",
                        label="Configured" if parallel_configured else "Not configured",
                    )
            st.caption("Cloud provider used by Parallel AI Playground, Automated Evaluation, and optional `parallel` benchmark runs.")
            st.markdown("Env/secret key: `PARALLEL_API_KEY`")
            st.caption("To test a live connection manually (incurs usage), run `python scripts/test_parallel_connection.py`.")
    with ocol:
        with st.container(border=True, height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**OpenAI Responses API**")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    status_badge(
                        "configured" if openai_configured else "not configured",
                        label="Configured" if openai_configured else "Not configured",
                    )
            st.caption("Cloud provider used optionally in Model Benchmarking → Response Collection when an exact model ID is requested.")
            st.markdown("Env/secret key: `OPENAI_API_KEY`")
            st.caption("API calls only run when explicitly triggered by the user; no automatic retries or background polling occur.")
    with lcol:
        ol = ollama_status or {}
        ol_available = bool(ol.get("available"))
        ol_installed = bool(ol.get("model_installed"))
        ol_models = ol.get("models") or []
        with st.container(border=True, height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Ollama (Local Runtime)**")
                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    status_badge(
                        "configured" if (ol_available and ol_installed) else ("warning" if ol_available else "not configured"),
                        label="Available" if (ol_available and ol_installed) else ("Model Missing" if ol_available else "Unavailable"),
                    )
            st.caption(f"Local endpoint: `{ol.get('base_url', 'http://localhost:11434')}` · Selected model: `{ol.get('selected_model', 'llama3.2:3b')}`")
            if ol_available:
                if ol_models:
                    installed_desc = ", ".join(
                        f"{m['name']} ({m.get('parameter_size') or '?'} / {m.get('quantization') or '?'})"
                        for m in ol_models
                    )
                    st.markdown(f"Installed local models: `{installed_desc}`")
                else:
                    st.warning("Ollama is running, but no local models were discovered via `/api/tags`.")
            if ol.get("error_message"):
                st.error(str(ol["error_message"]))
            st.caption("Bounded for 8 GB RAM: single active request, 2048 default context (4096 max opt-in), 256 default / 384 max output tokens, no automatic pulls.")

    section_header(
        "Appearance & Workspace",
        "Light/dark theme switching and local SQLite workspace metadata.",
        icon=":material/palette:",
    )
    tcol, dcol = st.columns(2, gap="small")
    with tcol:
        with st.container(border=True, height="stretch"):
            st.markdown("**Theme & Appearance**")
            active_theme = getattr(getattr(st.context, "theme", None), "type", None) or "dark"
            st.write(f"Current active theme: **{active_theme.title()}**")
            st.caption(
                "AITEL defaults to dark mode (`#0B1120` canvas, `#6366F1` accent) and provides a full light mode "
                "(`#F8FAFC` canvas, `#4F46E5` accent). Switch via the top-right **⋮ → Settings → Choose app theme** menu."
            )
    with dcol:
        with st.container(border=True, height="stretch"):
            st.markdown("**Local SQLite Workspace**")
            st.write(f"Application version: **v{app_version}**")
            st.write(f"Database file: `{db_name}` · Schema version: **v{schema_version}**")
            st.caption(
                "Prototype notice: AITEL has no user authentication, per-user authorization, or durable cloud storage. "
                "Use non-sensitive demonstration data only."
            )
