"""AITEL v2.1.0 application shell using compact grouped navigation and top workspace header."""
from pathlib import Path
import streamlit as st

import aitel
from aitel import dashboard_ui, db as aitel_db, video_lab as vl, workspace_pages

st.set_page_config(
    page_title=f"AITEL {aitel.__version__} | AI Training & Evaluation Lab",
    page_icon=":material/science:",
    layout="wide",
)

aitel_db.init_db()
vl.init_video_db()

_LOGO_PATH = Path(__file__).resolve().parent / "aitel" / "assets" / "aitel_logo.svg"
if _LOGO_PATH.exists():
    st.logo(str(_LOGO_PATH), size="medium")

nav_sections: dict[str, list[st.Page]] = {}
page_section_lookup: dict[str, tuple[str, str]] = {}

for item in workspace_pages.NAV_ITEMS:
    page_path = f"app_pages/{item['slug']}.py"
    page_obj = st.Page(
        page_path,
        title=item["label"],
        icon=item["icon"],
        url_path=item["slug"] if item["route"] != "Overview" else "",
        default=(item["route"] == "Overview"),
    )
    nav_sections.setdefault(item["section"], []).append(page_obj)
    page_section_lookup[item["slug"]] = (item["section"], item["label"])
    page_section_lookup[item["label"]] = (item["section"], item["label"])

pg = st.navigation(nav_sections, position="sidebar", expanded=True)
dashboard_ui.inject_shell_chrome()

if "actor_label" not in st.session_state:
    st.session_state["actor_label"] = "demo-annotator"

with aitel_db.connection() as _conn:
    _schema_ver = int(_conn.execute("PRAGMA user_version").fetchone()[0])

with st.sidebar:
    st.divider()
    actor = st.text_input(
        "Reviewer label",
        key="actor_label",
        help="Attribution label stored with reviews and actions; not an authenticated account.",
    )
    st.caption(f"v{aitel.__version__} · `{aitel_db.DB_PATH.name}` · SQLite v{_schema_ver}")

active_section, active_title = page_section_lookup.get(
    getattr(pg, "url_path", "") or getattr(pg, "title", ""),
    ("Overview", getattr(pg, "title", "Overview")),
)

dashboard_ui.render_top_bar(
    active_section,
    active_title,
    actor=(actor or "demo-annotator").strip() or "demo-annotator",
    db_name=aitel_db.DB_PATH.name,
    schema_version=_schema_ver,
    app_version=aitel.__version__,
    parallel_configured=workspace_pages.parallel_key_is_configured(),
    openai_configured=workspace_pages.openai_key_is_configured(),
)

pg.run()
