"""Workspace route registry and page renderers for AITEL."""
import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st
import aitel
from aitel.db import init_db,execute,rows,audit,safe_select
from aitel.ml_lab import classification_experiment,leakage_demo,persist_experiment
from aitel import prompt_lab
from aitel import evaluation as human_evaluation
from aitel import evaluation
from aitel import parallel_lab
from aitel import automated_evaluation
from aitel import quality_studio, language_studio, support_eval
from aitel import training_ops, golden_datasets, calibration, quality_control, error_analysis, operations_dashboard, executive_dashboard, dashboard_ui
from aitel import benchmarking, rag_evaluation
from aitel.providers import parallel_provider
from aitel import annotation
from aitel import preference
from aitel.validation import validate_json_schema
from aitel import video_lab as vl

NAV_ITEMS = [
    {"route": 'Overview', "label": 'Overview', "section": 'Overview', "slug": 'overview', "icon": ':material/dashboard:'},
    {"route": 'Response Evaluation', "label": 'Response Evaluation', "section": 'AI Evaluation', "slug": 'response_evaluation', "icon": ':material/rate_review:'},
    {"route": 'Automated Evaluation', "label": 'Automated Evaluation', "section": 'AI Evaluation', "slug": 'automated_evaluation', "icon": ':material/smart_toy:'},
    {"route": 'Evaluation Dashboard', "label": 'Evaluation Dashboard', "section": 'AI Evaluation', "slug": 'evaluation_dashboard', "icon": ':material/insights:'},
    {"route": 'Preference Lab', "label": 'Preference Lab', "section": 'AI Evaluation', "slug": 'preference_lab', "icon": ':material/compare:'},
    {"route": 'Parallel AI Playground', "label": 'Parallel AI Playground', "section": 'AI Evaluation', "slug": 'parallel_ai_playground', "icon": ':material/travel_explore:'},
    {"route": 'Annotation Studio', "label": 'Annotation Studio', "section": 'Data & Quality', "slug": 'annotation_studio', "icon": ':material/assignment:'},
    {"route": 'Annotation Quality Studio', "label": 'Annotation Quality Studio', "section": 'Data & Quality', "slug": 'annotation_quality_studio', "icon": ':material/fact_check:'},
    {"route": 'Quality Dashboard', "label": 'Quality Dashboard', "section": 'Data & Quality', "slug": 'quality_dashboard', "icon": ':material/assessment:'},
    {"route": 'Customer Support Evaluation', "label": 'Customer Support Evaluation', "section": 'Data & Quality', "slug": 'customer_support_evaluation', "icon": ':material/support_agent:'},
    {"route": 'SQL Verification', "label": 'SQL Verification', "section": 'Data & Quality', "slug": 'sql_verification', "icon": ':material/database:'},
    {"route": 'Golden Datasets', "label": 'Golden Datasets', "section": 'Data & Quality', "slug": 'golden_datasets', "icon": ':material/dataset:'},
    {"route": 'Dataset Versioning', "label": 'Dataset Versioning', "section": 'Data & Quality', "slug": 'dataset_versioning', "icon": ':material/history:'},
    {"route": 'Hindi-English Lab', "label": 'Hindi-English Lab', "section": 'Language Quality', "slug": 'hindi_english_lab', "icon": ':material/spellcheck:'},
    {"route": 'Hindi-English Quality Studio', "label": 'Hindi-English Quality Studio', "section": 'Language Quality', "slug": 'hindi_english_quality_studio', "icon": ':material/translate:'},
    {"route": 'Prompt & Schema Lab', "label": 'Prompt & Schema Lab', "section": 'Prompt & ML', "slug": 'prompt_schema_lab', "icon": ':material/schema:'},
    {"route": 'ML Engineering', "label": 'ML Engineering', "section": 'Prompt & ML', "slug": 'ml_engineering', "icon": ':material/hub:'},
    {"route": 'VIDEO INTELLIGENCE LAB', "label": 'Video Intelligence Lab', "section": 'Video Intelligence', "slug": 'video_intelligence_lab', "icon": ':material/videocam:'},
    {"route": 'Model Benchmarking', "label": 'Model Benchmarking', "section": 'Model Benchmarking', "slug": 'model_benchmarking', "icon": ':material/speed:'},
    {"route": 'Benchmark Datasets', "label": 'Benchmark Datasets', "section": 'Model Benchmarking', "slug": 'benchmark_datasets', "icon": ':material/inventory_2:'},
    {"route": 'Response Collection', "label": 'Response Collection', "section": 'Model Benchmarking', "slug": 'response_collection', "icon": ':material/download:'},
    {"route": 'Model Comparison', "label": 'Model Comparison', "section": 'Model Benchmarking', "slug": 'model_comparison', "icon": ':material/bar_chart:'},
    {"route": 'Prompt Benchmarking', "label": 'Prompt Benchmarking', "section": 'Model Benchmarking', "slug": 'prompt_benchmarking', "icon": ':material/description:'},
    {"route": 'Regression Testing', "label": 'Regression Testing', "section": 'Model Benchmarking', "slug": 'regression_testing', "icon": ':material/compare_arrows:'},
    {"route": 'RAG Evaluation', "label": 'RAG Evaluation', "section": 'Model Benchmarking', "slug": 'rag_evaluation', "icon": ':material/troubleshoot:'},
    {"route": 'Benchmark Reports', "label": 'Benchmark Reports', "section": 'Model Benchmarking', "slug": 'benchmark_reports', "icon": ':material/summarize:'},
    {"route": 'Benchmark Failure Analysis', "label": 'Benchmark Failure Analysis', "section": 'Model Benchmarking', "slug": 'benchmark_failure_analysis', "icon": ':material/bug_report:'},
    {"route": 'Operations Dashboard', "label": 'Operations Dashboard', "section": 'Operations', "slug": 'operations_dashboard', "icon": ':material/monitoring:'},
    {"route": 'Evaluator Performance', "label": 'Evaluator Performance', "section": 'Operations', "slug": 'evaluator_performance', "icon": ':material/badge:'},
    {"route": 'Quality Control', "label": 'Quality Control', "section": 'Operations', "slug": 'quality_control', "icon": ':material/flag:'},
    {"route": 'Calibration Workbench', "label": 'Calibration Workbench', "section": 'Operations', "slug": 'calibration_workbench', "icon": ':material/tune:'},
    {"route": 'Error Analysis', "label": 'Error Analysis', "section": 'Operations', "slug": 'error_analysis', "icon": ':material/troubleshoot:'},
    {"route": 'Training Reports', "label": 'Training Reports', "section": 'Operations', "slug": 'training_reports', "icon": ':material/school:'},
    {"route": 'Operations & Audit', "label": 'Operations & Audit', "section": 'Operations', "slug": 'operations_audit', "icon": ':material/receipt_long:'},
    {"route": 'Settings & Providers', "label": 'Settings & Providers', "section": 'System', "slug": 'settings_providers', "icon": ':material/settings:'},
]

ROUTE_TO_PAGE_PATH = {item["route"]: f"app_pages/{item['slug']}.py" for item in NAV_ITEMS}
SLUG_TO_META = {item["slug"]: item for item in NAV_ITEMS}


def video_tasks(): return rows("SELECT * FROM video_tasks ORDER BY id DESC")
def video_assets(task_id=None):
    q="SELECT a.*,ta.task_id,ta.continuation_label FROM video_assets a JOIN video_task_assets ta ON ta.asset_id=a.id"
    args=()
    if task_id is not None: q+=" WHERE ta.task_id=?"; args=(task_id,)
    return rows(q+" ORDER BY a.id DESC",args)
def capture(asset,timestamp):
    frame,idx=vl.extract_frame(asset['file_path'],float(timestamp))
    evidence_dir=vl.MEDIA_ROOT/"evidence"; evidence_dir.mkdir(parents=True,exist_ok=True)
    path=evidence_dir/f"{asset['video_uid']}_{idx}_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%f')}.jpg"; path.write_bytes(frame)
    return str(path),idx,frame

def parallel_key_is_configured():
    if os.environ.get("PARALLEL_API_KEY"): return True
    try: return bool(st.secrets.get("PARALLEL_API_KEY"))
    except Exception: return False

def openai_key_is_configured():
    if os.environ.get("OPENAI_API_KEY"): return True
    try: return bool(st.secrets.get("OPENAI_API_KEY"))
    except Exception: return False

def dashboard_bar_chart(records, category_field, value_field, alt, *, horizontal=False, height=None, **kwargs):
    return dashboard_ui.dashboard_bar_chart(
        records, category_field, value_field, alt, horizontal=horizontal, height=height, **kwargs
    )

def selected_benchmark_run():
    items=benchmarking.runs()
    return st.selectbox("Benchmark run",items,format_func=lambda r:f"#{r['id']} · {r['dataset_name']} v{r['version_number']} · {r['provider_id']} / {r['requested_model']} · {r['status']}") if items else None


def current_actor() -> str:
    value = str(st.session_state.get("actor_label", "demo-annotator") or "").strip()
    return value or "demo-annotator"


def render_page(page: str, actor: str | None = None) -> None:
    actor = (actor if actor is not None else current_actor()).strip() or "demo-annotator"
    st.session_state["active_subpage"] = page
    if page=="VIDEO INTELLIGENCE LAB":
        dashboard_ui.page_header(
            "Video Intelligence & Physical Plausibility Lab",
            "Human-in-the-loop assessment. AITEL does not infer physical correctness automatically.",
            icon=":material/videocam:",
        )
        sections=["Video Dataset Manager","Video Annotation Studio","Physical Plausibility Evaluation","Timestamped Error Analysis","Pairwise Preference Ranking","Rubric Builder","Evaluation Reports","Quality Assurance Dashboard"]
        section=st.pills("Video workflow",sections,default=sections[0],key="video_section",label_visibility="collapsed",width="stretch",wrap=True)
        if section=="Video Dataset Manager":
            st.markdown("##### Upload video continuations & storage readiness")
            st.info("Public prototype storage notice: uploaded MP4s are stored together in a shared workspace directory (`media/videos/`) and are neither private nor user-isolated. On ephemeral/hosted deployments files may be lost on restart. Use only non-sensitive clips (limit: 200 MB, 10 minutes, 33 megapixels).")
            with st.expander("Storage, privacy, and production deployment requirements", expanded=False):
                st.markdown(
                    "**Current local prototype behavior (unisolated):**\n"
                    "- Files are written to the single workspace folder `media/videos/` deduplicated by SHA-256 (`VID-*.mp4`), with thumbnails and extracted evidence JPEGs stored alongside them outside SQLite.\n"
                    "- Active validation checks `.mp4` suffix, `<= 200 MB` size, `ftyp` MP4 header bytes, `<= 10 min` duration, and `<= 33 MP` dimensions; OpenCV (`cv2`) runs in-process.\n"
                    "- `Reviewer label` is attribution text only—there is no user authentication, per-user file ACL, user storage quota, or in-app deletion/garbage collection.\n\n"
                    "**Required before public multi-tenant deployment (not implemented here):**\n"
                    "1. **User-specific file isolation:** Store media under authenticated tenant/user prefixes with randomized keys and no cross-user listing.\n"
                    "2. **Persistent storage:** Replace local container disk with durable object storage (e.g., S3/GCS) and signed short-lived access URLs.\n"
                    "3. **Strict file validation:** Deep container/codec inspection (`ffprobe`/muxer allowlist) rejecting disguised payloads.\n"
                    "4. **Upload & decode limits:** Enforce streaming size caps, bitrate/frame-count bounds, and decode timeouts before memory buffering.\n"
                    "5. **Access controls:** Authenticated sessions + server-side RBAC on upload, frame extraction, review, and export endpoints.\n"
                    "6. **File deletion & retention:** Authenticated soft/hard delete cascading to thumbnails, extracted frames, and object storage.\n"
                    "7. **Storage quotas:** Per-user/workspace byte and clip count quotas enforced pre-upload.\n"
                    "8. **Safe video processing:** Run untrusted video decode/frame extraction inside sandboxed worker containers with CPU/memory/seccomp limits."
                )
            up_col, tmpl_col = st.columns([3, 1], gap="small")
            with up_col:
                uploads=st.file_uploader("MP4 videos (maximum 200 MB each)",type=["mp4"],accept_multiple_files=True)
                if st.button("Store uploaded videos",disabled=not uploads,type="primary"):
                    for up in uploads:
                        try:
                            asset=vl.add_video(up.name,up.getvalue(),actor); st.success(f"Stored {asset['video_uid']} · {asset['width']}×{asset['height']} · {asset['duration_seconds']:.2f}s · {asset['fps']:.2f} fps")
                        except Exception as exc: st.error(f"{up.name}: {exc}")
            with tmpl_col:
                st.markdown("**Task templates**")
                st.caption("Seed sample robotics task structures (no synthetic video files).")
                if st.button("Add missing templates"):
                    added=vl.seed_demo_scenarios(actor); st.success(f"Added {added} task templates.")
            assets=rows("SELECT * FROM video_assets ORDER BY id DESC")
            st.markdown("##### Video library")
            if assets:
                for a in assets:
                    with st.expander(f"{a['video_uid']} · {a['display_name']} · {a['duration_seconds']:.2f}s"):
                        st.write(f"Resolution {a['width']}×{a['height']} · {a['fps']:.3f} fps · {a['frame_count']} frames")
                        if a['thumbnail_path'] and Path(a['thumbnail_path']).exists(): st.image(a['thumbnail_path'],width=320, alt='Thumbnail preview of the saved video asset')
                        st.caption(a['file_path'])
                dashboard_ui.data_table(
                    pd.DataFrame(assets)[['video_uid','display_name','duration_seconds','width','height','fps','created_at']],
                    alt='Saved video assets with duration and image details',
                    column_config={
                        "duration_seconds": st.column_config.NumberColumn("Duration (s)", format="%.2f"),
                        "fps": st.column_config.NumberColumn("FPS", format="%.2f"),
                    },
                )
            else: dashboard_ui.empty_state("No MP4 continuations uploaded yet.", hint="Upload MP4 clips above to populate the video library and link them to evaluation tasks.", icon=":material/video_file:")
            st.markdown("##### Create task and associate continuations")
            if assets:
                with st.form("video_task_form"):
                    desc=st.text_input("Task description",placeholder="Robot opens a drawer")
                    scenario=st.selectbox("Interaction scenario",["robot_gripper_pick","drawer_opening","robot_object_transfer","human_hand_place","gripper_release","custom"])
                    start=st.text_area("Shared starting point / context")
                    expected=st.text_area("Expected event sequence (one event per line)",height=90)
                    selected=st.multiselect("Continuations",[a['id'] for a in assets],format_func=lambda i:next(f"{a['video_uid']} · {a['display_name']}" for a in assets if a['id']==i))
                    labels={}
                    for n,aid in enumerate(selected): labels[aid]=st.text_input(f"Anonymous label for {next(a['video_uid'] for a in assets if a['id']==aid)}",value=chr(65+n),key=f"label_{aid}")
                    if st.form_submit_button("Create video task"):
                        try: tid=vl.create_video_task(desc,scenario,start,[x.strip() for x in expected.splitlines() if x.strip()],actor,labels); st.success(f"Created task {video_tasks()[0]['task_uid'] if video_tasks() else tid}")
                        except Exception as exc: st.error(str(exc))
        elif section=="Video Annotation Studio":
            tasks=video_tasks()
            if not tasks: st.info("Create a task and associate video continuations first.")
            else:
                task=st.selectbox("Video task",tasks,format_func=lambda x:f"{x['task_uid']} · {x['description']}")
                assoc=video_assets(task['id'])
                asset=st.selectbox("Continuation",assoc,format_func=lambda x:f"{x['continuation_label']} · {x['video_uid']} · {x['display_name']}")
                st.caption(f"{asset['duration_seconds']:.2f}s · {asset['width']}×{asset['height']} · {asset['fps']:.3f} fps · Frame step {1/asset['fps']:.4f}s")
                step=1/asset['fps']
                if st.session_state.get("video_asset_key") != asset['id']:
                    st.session_state["video_asset_key"]=asset['id']; st.session_state["video_timestamp"]=0.0
                def shift_frame(delta):
                    st.session_state["video_timestamp"]=min(float(asset['duration_seconds']),max(0.0,st.session_state.get("video_timestamp",0.0)+delta*step))
                requested=st.number_input("Timestamp (seconds)",min_value=0.0,max_value=float(asset['duration_seconds']),step=float(step),format="%.4f",key="video_timestamp")
                st.video(asset['file_path'], alt='Video continuation used as visual evidence for the selected human review')
                fwd,back=st.columns(2)
                back.button("← Previous frame",on_click=shift_frame,args=(-1,))
                fwd.button("Next frame →",on_click=shift_frame,args=(1,))
                try:
                    ev_path,frame_idx,frame=capture(asset,requested); st.image(frame,caption=f"Evidence frame {frame_idx} · {frame_idx/asset['fps']:.4f}s",width=640, alt='Extracted video frame for the selected review timestamp')
                    st.download_button("Download evidence frame",frame,f"{asset['video_uid']}_{frame_idx}.jpg","image/jpeg")
                except Exception as exc: st.error(str(exc)); ev_path=""; frame_idx=0
                st.markdown("##### Record observed event")
                with st.form("video_event"):
                    event_type=st.selectbox("Event",["Hand approaches object","Initial contact","Gripper closes","Object lifts","Object moves","Object released","Door opens","Drawer closes","Object settles","Task completion","Other"])
                    event_desc=st.text_area("Describe only what is visible")
                    if st.form_submit_button("Save timestamped event"):
                        try: vl.save_event(task['id'],asset['id'],requested,event_type,event_desc,ev_path,frame_idx,actor); st.success("Event and supporting frame saved.")
                        except Exception as exc: st.error(str(exc))
                with st.form("video_note"):
                    note=st.text_area("Frame-level note")
                    if st.form_submit_button("Save note with evidence"):
                        try: vl.save_annotation(task['id'],asset['id'],requested,note,ev_path,frame_idx,actor); st.success("Annotation saved.")
                        except Exception as exc: st.error(str(exc))
                evs=rows("SELECT timestamp_seconds,event_type,description,frame_index,annotator FROM video_events WHERE task_id=? AND asset_id=? ORDER BY timestamp_seconds",(task['id'],asset['id']))
                st.markdown("##### Event timeline"); st.dataframe(pd.DataFrame(evs),width="stretch",hide_index=True, alt='Timestamped event annotations for the selected video')
        elif section=="Physical Plausibility Evaluation":
            tasks=video_tasks()
            if not tasks: st.info("Create a video task first.")
            else:
                task=st.selectbox("Task to evaluate",tasks,format_func=lambda x:f"{x['task_uid']} · {x['description']}")
                assets=video_assets(task['id']); asset=st.selectbox("Continuation",assets,format_func=lambda x:f"{x['continuation_label']} · {x['video_uid']}")
                rubric=rows("SELECT * FROM video_rubrics WHERE is_active=1 ORDER BY name,version")
                rub=st.selectbox("Rubric version",rubric,format_func=lambda x:f"{x['name']} v{x['version']}")
                criteria=rows("SELECT * FROM video_rubric_criteria WHERE rubric_id=? ORDER BY id",(rub['id'],))
                with st.form("physical_eval"):
                    scores={}
                    for c in criteria:
                        st.markdown(f"**{c['name']}** · {'Mandatory' if c['mandatory'] else 'Optional'} · {c['severity']}")
                        st.caption(c['expected_behaviour'])
                        outcome=st.selectbox("Outcome",sorted(vl.OUTCOMES),index=3 if c['mandatory'] else 4,key=f"out_{c['id']}")
                        evidence=st.text_input("Visible evidence / timestamp",key=f"evidence_{c['id']}")
                        scores[c['id']]=(outcome,evidence)
                    overall=st.selectbox("Overall assessment",["Pass","Partial pass","Fail","Insufficient evidence"])
                    no_error=st.checkbox("No visible physical error in this video")
                    first_error=None if no_error else st.number_input("First visible error timestamp (seconds)",min_value=0.0,max_value=float(asset['duration_seconds']),value=0.0,step=1/asset['fps'])
                    decision=st.selectbox("Evaluator decision",["Accept","Accept with concerns","Reject","Insufficient visual evidence"])
                    justification=st.text_area("Evidence-based justification; mention event and timestamp")
                    if st.form_submit_button("Submit evaluation"):
                        try: eid=vl.save_evaluation(task['id'],asset['id'],rub['id'],overall,first_error,no_error,decision,justification,actor,scores); st.success(f"Evaluation #{eid} saved.")
                        except Exception as exc: st.error(str(exc))
        elif section=="Timestamped Error Analysis":
            tasks=video_tasks()
            if not tasks: st.info("Create a task and upload videos first.")
            else:
                task=st.selectbox("Task",tasks,format_func=lambda x:f"{x['task_uid']} · {x['description']}"); assets=video_assets(task['id'])
                asset=st.selectbox("Continuation",assets,format_func=lambda x:f"{x['continuation_label']} · {x['video_uid']}")
                stamp=st.number_input("First visible error timestamp (seconds)",0.0,float(asset['duration_seconds']),0.0,step=1/asset['fps'])
                try: ep,fi,im=capture(asset,stamp); st.image(im,caption=f"Evidence at {stamp:.4f}s (frame {fi})", alt='Extracted video frame for the selected review timestamp')
                except Exception as exc: st.error(str(exc)); ep=""; fi=0
                with st.form("physical_error"):
                    cat=st.selectbox("Error category",vl.ERROR_CATEGORIES); severity=st.selectbox("Severity",["Minor","Major","Critical"])
                    desc=st.text_area("What is inconsistent?"); expected_event=st.text_input("Expected event"); observed=st.text_input("Observed event"); reason=st.text_area("Reason for rejection / concern")
                    if st.form_submit_button("Save physical error"):
                        try: vl.save_error(task['id'],asset['id'],stamp,cat,severity,desc,expected_event,observed,reason,ep,fi,actor); st.success("Timestamped error and evidence saved.")
                        except Exception as exc: st.error(str(exc))
                st.markdown("##### Existing errors")
                st.dataframe(pd.DataFrame(rows("SELECT timestamp_seconds,category,severity,description,expected_event,observed_event,annotator FROM physical_error_records WHERE task_id=? AND asset_id=? ORDER BY timestamp_seconds",(task['id'],asset['id']))),width="stretch",hide_index=True, alt='Recorded video error evidence for the selected task')
                if st.button("Mark no visible physical error",key="noerr"):
                    try: vl.mark_no_visible_error(task['id'],asset['id'],actor); st.success("No-visible-error decision recorded.")
                    except Exception as exc: st.error(str(exc))
                marks=rows("SELECT annotator,created_at FROM video_no_error_records WHERE task_id=? AND asset_id=? ORDER BY created_at DESC",(task['id'],asset['id']))
                if marks:
                    st.caption(f"No-visible-error mark recorded by {', '.join(item['annotator'] for item in marks)}.")
                    if st.button("Clear no-error mark for correction",key="clear_noerr"):
                        try: vl.clear_no_visible_error(task['id'],asset['id'],actor); st.success("No-error mark cleared."); st.rerun()
                        except Exception as exc: st.error(str(exc))
        elif section=="Pairwise Preference Ranking":
            tasks=video_tasks()
            if not tasks: st.info("Create a video task first.")
            else:
                task=st.selectbox("Shared task / starting point",tasks,format_func=lambda x:f"{x['task_uid']} · {x['description']}"); assets=video_assets(task['id'])
                if len(assets)<2: st.info("Associate at least two continuations with this task.")
                else:
                    a,b=st.columns(2); va=a.selectbox("Anonymous Video A",assets,format_func=lambda x:x['continuation_label']); vb=b.selectbox("Anonymous Video B",assets,index=1,format_func=lambda x:x['continuation_label'])
                    if va['id']!=vb['id']:
                        a.video(va['file_path'], alt='First video in the side-by-side comparison'); b.video(vb['file_path'], alt='Second video in the side-by-side comparison')
                        st.caption("Review physical plausibility, temporal consistency, contact accuracy, object continuity, motion and task completion.")
                        with st.form("video_pair"):
                            choice=st.radio("Preference",sorted(vl.PREFERENCE_CHOICES),horizontal=True)
                            weights={}
                            cols=st.columns(3)
                            for col,name in zip(cols,["Physical plausibility","Temporal consistency","Contact accuracy","Object continuity","Motion consistency","Task completion"]): weights[name]=col.slider(f"Weight · {name}",0,5,3)
                            tstamp=st.number_input("Influential evidence timestamp (seconds)",0.0,float(min(va['duration_seconds'],vb['duration_seconds'])),0.0,step=.1)
                            why=st.text_area("Concise justification naming event/timestamp")
                            if st.form_submit_button("Save pairwise preference"):
                                try: pid=vl.save_preference(task['id'],va['id'],vb['id'],choice,weights,why,tstamp,actor); st.success(f"Preference #{pid} saved.")
                                except Exception as exc: st.error(str(exc))
        elif section=="Rubric Builder":
            st.caption("Rubric changes create a new immutable version; existing evaluations keep their original rubric version.")
            with st.form("rubric_form"):
                name=st.text_input("Rubric name"); desc=st.text_area("Rubric description"); criteria_text=st.text_area("Criteria, one per line: name | description | expected behaviour | severity | mandatory (yes/no)",height=180,placeholder="Contact consistency | Contact precedes motion | Visible contact before object response | Major | yes")
                if st.form_submit_button("Save new rubric version"):
                    try:
                        parsed=[]
                        for line in criteria_text.splitlines():
                            if not line.strip(): continue
                            parts=[p.strip() for p in line.split("|")]
                            if len(parts)!=5: raise ValueError("Each criterion must have five pipe-separated fields.")
                            if parts[4].lower() not in {"yes","no","true","false","1","0"}: raise ValueError("Mandatory must be yes or no.")
                            parsed.append((parts[0],parts[1],parts[2],parts[3],parts[4].lower() in {"yes","true","1"}))
                        rid,version=vl.create_rubric(name,desc,parsed,actor)
                        st.success(f"Saved {name} v{version}.")
                    except Exception as exc: st.error(str(exc))
            st.dataframe(pd.DataFrame(rows("SELECT r.id,r.name,r.version,r.description,r.created_by,r.created_at,COUNT(c.id) criterion_count FROM video_rubrics r LEFT JOIN video_rubric_criteria c ON c.rubric_id=r.id GROUP BY r.id ORDER BY r.name,r.version DESC")),width="stretch",hide_index=True, alt='Saved video rubrics with version, author and criterion counts')
        elif section=="Evaluation Reports":
            evals=rows("SELECT e.id,a.video_uid,t.task_uid,t.description AS task_description,e.overall_assessment,e.decision,e.first_error_seconds,e.no_visible_error,e.evaluator,e.review_status,e.created_at FROM video_evaluations e JOIN video_assets a ON a.id=e.asset_id JOIN video_tasks t ON t.id=e.task_id ORDER BY e.id DESC")
            if evals:
                dashboard_ui.data_table(evals, alt='Video rubric evaluations for the selected task and continuation')
                selected=st.multiselect("Select evaluations to export",[e['id'] for e in evals],default=[e['id'] for e in evals[:1]])
                if selected:
                    vx1, vx2 = st.columns(2, gap="small")
                    vx1.download_button("Download JSONL report",vl.export_jsonl(selected),"video_evaluations.jsonl","application/jsonl")
                    vx2.download_button("Download CSV report",vl.export_csv(selected),"video_evaluations.csv","text/csv")
                    chosen=st.selectbox("View detailed report",selected)
                    st.json(vl.report(chosen),expanded=False)
            else: dashboard_ui.empty_state("No video rubric evaluations submitted yet.", hint="Open Physical Plausibility Evaluation to assess an uploaded video continuation.", icon=":material/summarize:")
            st.markdown("##### Reviewer workflow")
            pending=rows("SELECT e.id,t.task_uid,a.video_uid,e.decision,e.evaluator,e.justification FROM video_evaluations e JOIN video_tasks t ON t.id=e.task_id JOIN video_assets a ON a.id=e.asset_id WHERE e.review_status='Pending' ORDER BY e.id DESC")
            if pending:
                review=st.selectbox("Evaluation to review",pending,format_func=lambda x:f"#{x['id']} · {x['task_uid']} · {x['video_uid']}")
                st.write(review['justification'])
                with st.form("review_form"):
                    rev_dec=st.selectbox("Review decision",["Approve","Needs correction","Reject"]); correction=st.text_area("Correction or disagreement details"); notes=st.text_area("Reviewer notes")
                    if st.form_submit_button("Submit review"):
                        try: vl.add_review(review['id'],actor,rev_dec,correction,notes); st.success("Review saved; status updated.")
                        except Exception as exc: st.error(str(exc))
            else: st.caption("No pending video evaluations.")
        elif section=="Quality Assurance Dashboard":
            metrics=rows("SELECT COUNT(*) evaluations, SUM(CASE WHEN review_status='Approved' THEN 1 ELSE 0 END) approved, SUM(CASE WHEN review_status IN ('Needs correction','Rejected') THEN 1 ELSE 0 END) corrections, AVG(first_error_seconds) mean_first_error FROM video_evaluations")[0]
            dashboard_ui.kpi_grid(
                [
                    {"label": "Evaluations", "value": metrics["evaluations"] or 0, "format": "%,d", "icon": ":material/video_file:"},
                    {"label": "Approved", "value": metrics["approved"] or 0, "format": "%,d", "icon": ":material/check_circle:"},
                    {"label": "Needs correction / rejected", "value": metrics["corrections"] or 0, "format": "%,d", "icon": ":material/warning:"},
                    {"label": "Mean first-error time", "value": f"{metrics['mean_first_error']:.2f}s" if metrics["mean_first_error"] is not None else "—", "icon": ":material/timer:"},
                ],
                columns=4,
                min_column_width=185,
            )
            st.caption("Agreement and review counts are workflow indicators, not proof of objective physical correctness.")
            st.markdown("##### Reviewer disagreement by original evaluator")
            dis=rows("SELECT e.evaluator,COUNT(*) reviewed,SUM(r.disagreement) disagreements,ROUND(1.0*SUM(r.disagreement)/COUNT(*),3) disagreement_rate FROM video_review_records r JOIN video_evaluations e ON e.id=r.evaluation_id GROUP BY e.evaluator ORDER BY disagreements DESC")
            dashboard_ui.data_table(dis, alt='Reviewer disagreements grouped by evaluator', empty_message='No video review records have been submitted yet.')
            agreement_rows=rows("SELECT e.task_id,e.asset_id,s.criterion_id,c.name AS criterion,s.outcome,COUNT(*) AS n FROM video_evaluation_scores s JOIN video_evaluations e ON e.id=s.evaluation_id JOIN video_rubric_criteria c ON c.id=s.criterion_id GROUP BY e.task_id,e.asset_id,s.criterion_id,s.outcome ORDER BY e.task_id,e.asset_id,s.criterion_id")
            groups={}
            for row in agreement_rows: groups.setdefault((row['task_id'],row['asset_id'],row['criterion_id']),[]).append(row)
            agreement=[]
            for grouped in groups.values():
                total=sum(x['n'] for x in grouped)
                if total<2: continue
                pairs=total*(total-1)/2; same=sum(x['n']*(x['n']-1)/2 for x in grouped)
                agreement.append({"task_id":grouped[0]['task_id'],"asset_id":grouped[0]['asset_id'],"criterion":grouped[0]['criterion'],"ratings":total,"exact_pair_agreement":round(same/pairs,3)})
            st.markdown("##### Inter-annotator agreement (exact outcome agreement)")
            st.dataframe(pd.DataFrame(agreement),width="stretch",hide_index=True, alt='Video reviewer agreement by task and rubric criterion')
            st.caption("Agreement is computed only where multiple submitted evaluations rate the same task, video and criterion. It is a consistency statistic, not objective validation.")
            st.markdown("##### Rubric completeness checks")
            missing=rows("SELECT e.id,e.evaluator,t.task_uid,a.video_uid,e.justification FROM video_evaluations e JOIN video_tasks t ON t.id=e.task_id JOIN video_assets a ON a.id=e.asset_id WHERE TRIM(e.justification) = '' OR (e.no_visible_error=0 AND NOT EXISTS(SELECT 1 FROM physical_error_records p WHERE p.task_id=e.task_id AND p.asset_id=e.asset_id))")
            st.write(f"Potential missing justification / error documentation: {len(missing)}")
            st.dataframe(pd.DataFrame(missing),width="stretch",hide_index=True, alt='Video evaluations that may need rationale or error documentation')
    elif page=="Overview":
        dashboard=executive_dashboard.summary()
        dashboard_ui.render_overview_dashboard(
            dashboard,
            parallel_configured=parallel_key_is_configured(),
            openai_configured=openai_key_is_configured(),
        )
    elif page=="Annotation Quality Studio":
        dashboard_ui.page_header(
            "Annotation Quality Studio",
            "Guideline-versioned annotation, independent reviews, disagreement inspection, and human adjudication. Synthetic portfolio decisions are excluded from agreement statistics.",
            icon=":material/fact_check:",
        )
        overview=quality_studio.dashboard()
        dashboard_ui.kpi_grid(
            [
                {"label": "Real examples", "value": overview["example_count"], "format": "%,d", "icon": ":material/article:"},
                {"label": "Annotated", "value": overview["annotated_examples"], "format": "%,d", "icon": ":material/edit_note:"},
                {"label": "Completed reviews", "value": overview["completed_reviews"], "format": "%,d", "icon": ":material/check_circle:"},
                {"label": "Pending 2nd review", "value": overview["pending_reviews"], "format": "%,d", "icon": ":material/schedule:"},
                {"label": "Synthetic portfolio examples", "value": overview["demo_examples"], "format": "%,d", "icon": ":material/science:"},
            ],
            columns=5,
            min_column_width=170,
        )
        act1, act2, act3 = st.columns(3, gap="small")
        act1.download_button("Download 32-example JSON",quality_studio.export_demo_dataset(),"aitel_synthetic_portfolio_dataset.json","application/json")
        act2.download_button("Download synthetic CSV",quality_studio.export_demo_csv(),"aitel_synthetic_portfolio_dataset.csv","text/csv")
        if act3.button("Import synthetic examples into queue",key="quality_import_demo",type="primary"):
            try:
                imported=quality_studio.import_demo_dataset(); st.success(f"Imported {imported['added']} new examples ({imported['total']} in the portfolio). Prewritten sample decisions are not added as real annotations."); st.rerun()
            except Exception as exc: st.error(str(exc))
        review_tab,guideline_tab,agreement_tab=st.tabs(["Examples & annotations","Guidelines","Agreement & adjudication"])
        with review_tab:
            with st.expander("Create a real review example"):
                with st.form("quality_example_form"):
                    example_text=st.text_area("Example text (do not enter personal or sensitive information)",height=100)
                    ec1,ec2=st.columns(2); example_type=ec1.selectbox("Annotation task type",quality_studio.TASK_TYPES,key="quality_example_type"); example_language=ec2.text_input("Language or variety",value="English")
                    expected=st.number_input("Expected distinct annotators",min_value=1,max_value=10,value=2)
                    if st.form_submit_button("Create shared example"):
                        try: quality_studio.create_example(example_text,example_type,example_language,actor,int(expected)); st.success("Example created."); st.rerun()
                        except ValueError as exc: st.error(str(exc))
            fcol1, fcol2 = st.columns(2, gap="small")
            scope_filter = fcol1.selectbox("Example scope", ["All examples", "Real workspace examples only", "Synthetic demo examples only"], key="quality_scope_filter")
            type_filter = fcol2.selectbox("Filter task type", ["All"] + list(quality_studio.TASK_TYPES), key="quality_type_filter")
            all_examples=quality_studio.examples(
                task_type=None if type_filter == "All" else type_filter,
                include_demo=(scope_filter != "Real workspace examples only"),
            )
            if scope_filter == "Synthetic demo examples only":
                all_examples = [x for x in all_examples if x["is_demo"]]
            if all_examples:
                selected_example=st.selectbox("Example for review",[x["id"] for x in all_examples],format_func=lambda eid:next(f"{x['example_key']} · {x['task_type']} · {x['language']}"+(" · SYNTHETIC DEMO" if x["is_demo"] else "") for x in all_examples if x["id"]==eid),key="quality_example_select")
                item=next(x for x in all_examples if x["id"]==selected_example)
                wf=quality_studio.example_workflow_status(selected_example)
                if item["is_demo"]:
                    st.info("Synthetic portfolio example. Included labels and sample decisions are authored demonstration content, not real annotation activity; this example is excluded from agreement statistics.")
                    st.markdown(f"**Reference label:** `{json.dumps(item['reference_labels'],ensure_ascii=False)}`")
                    dashboard_ui.data_table(item["demo_decisions"], alt='Authored synthetic sample decisions, separated from real annotation activity')
                else:
                    st.caption(
                        f"Review workflow: {wf['distinct_completed_annotators']}/{wf['expected_annotators']} independent completed reviews · "
                        f"Agreement state: `{wf['agreement_state'].replace('_', ' ')}` · "
                        f"{'Adjudicated (' + wf['latest_adjudication']['final_label'] + ')' if wf['adjudicated'] else 'Not yet adjudicated'}"
                    )
                    if wf["distinct_completed_annotators"] == 1:
                        st.info("Next action: have a second distinct reviewer (`Reviewer label` in sidebar) submit an independent annotation linked to the same guideline version.")
                st.markdown("**Input**"); st.write(item["input_text"])
                matching=[x for x in quality_studio.guideline_history(item["task_type"]) if x["language"].casefold() in {item["language"].casefold(),"any"}]
                if matching:
                    guideline_id=st.selectbox("Guideline version",[None]+[x["id"] for x in matching],format_func=lambda gid:"No linked guideline" if gid is None else next(f"{x['name']} v{x['version']}" for x in matching if x["id"]==gid),key=f"quality_guideline_{selected_example}")
                    selected_guideline=next((x for x in matching if x["id"]==guideline_id),None)
                    if selected_guideline: st.info(selected_guideline["instructions"]); st.json(selected_guideline["label_definitions"])
                else: guideline_id=None; st.caption("No saved guideline version for this example type yet. Link one from the Guidelines tab to enable agreement tracking.")
                with st.form(f"quality_annotation_{selected_example}"):
                    annotator=st.text_input("Annotator identity (record label, not login)",value=actor,key=f"quality_annotator_{selected_example}")
                    primary_label=st.text_input("Primary categorical label")
                    labels_raw=st.text_area("Optional structured labels (JSON object)",value="{}",height=70)
                    ambiguous=st.checkbox("This example is ambiguous or guideline edge-case")
                    error_tags=st.multiselect("Observed error categories",quality_studio.ERROR_CATEGORIES)
                    notes=st.text_area("Annotator notes",height=70); evidence=st.text_area("Evidence from the example supporting the label",height=70)
                    annotation_status=st.radio("Save as",["complete","draft"],horizontal=True)
                    if st.form_submit_button("Save annotation version"):
                        try:
                            structured=json.loads(labels_raw or "{}")
                            aid=quality_studio.save_annotation(selected_example,annotator,primary_label,structured,notes,evidence,ambiguous,error_tags,guideline_id,annotation_status)
                            st.success(f"Annotation version saved as record #{aid}."); st.rerun()
                        except (ValueError,json.JSONDecodeError) as exc: st.error(str(exc))
                prior=quality_studio.annotation_history(selected_example)
                if prior:
                    st.markdown("##### Immutable annotation history")
                    st.dataframe(pd.DataFrame(prior),width="stretch",hide_index=True, alt='Versioned annotations and their evidence')
                    st.caption("Saving another annotation under the same reviewer creates a new version linked to the prior record.")
            else: st.info("Create an example or import the clearly marked synthetic portfolio to begin.")
            h1,h2=st.columns(2)
            h1.download_button("Export all annotation versions JSONL",quality_studio.export_annotations_jsonl(),"quality_annotations.jsonl","application/jsonl")
            h2.download_button("Export all annotation versions CSV",quality_studio.export_annotations_csv(),"quality_annotations.csv","text/csv")
        with guideline_tab:
            st.caption("Guideline edits create a new immutable version; historical annotations keep their original guideline link.")
            with st.form("guideline_builder"):
                gname=st.text_input("Guideline set name"); gtype=st.selectbox("Applies to task type",quality_studio.TASK_TYPES,key="guideline_type"); glang=st.text_input("Language / variety",value="Any")
                gbody=st.text_area("Instructions and decision rules",height=130)
                gdefs=st.text_area("Label definitions, one per line: label | definition",height=100,placeholder="Positive | Explicit favorable sentiment")
                gexamples=st.text_area("Examples, one per line: input | preferred label",height=100)
                if st.form_submit_button("Save new guideline version"):
                    try:
                        definitions={}; examples=[]
                        for line in gdefs.splitlines():
                            if line.strip():
                                parts=[x.strip() for x in line.split("|",1)]
                                if len(parts)!=2: raise ValueError("Each label definition must use label | definition.")
                                definitions[parts[0]]=parts[1]
                        for line in gexamples.splitlines():
                            if line.strip():
                                parts=[x.strip() for x in line.split("|",1)]
                                if len(parts)!=2: raise ValueError("Each example must use input | preferred label.")
                                examples.append({"input":parts[0],"label":parts[1]})
                        gid=quality_studio.create_guideline(gname,gtype,glang,gbody,definitions,examples,actor); st.success(f"Saved guideline version #{gid}."); st.rerun()
                    except ValueError as exc: st.error(str(exc))
            saved_guidelines=quality_studio.guideline_history()
            if saved_guidelines: st.dataframe(pd.DataFrame(saved_guidelines),width="stretch",hide_index=True, alt='Saved annotation guideline versions and task coverage')
            st.markdown("**Portfolio guideline coverage**")
            st.json(json.loads(quality_studio.export_demo_dataset())["guidelines"])
        with agreement_tab:
            agree=quality_studio.agreement_report()
            dashboard_ui.kpi_grid(
                [
                    {"label": "Two-review paired examples", "value": agree["paired_examples"], "format": "%,d", "icon": ":material/compare:"},
                    {"label": "Exact agreement", "value": f"{agree['exact_agreement']:.1%}" if agree["exact_agreement"] is not None else "—", "icon": ":material/percent:"},
                    {"label": "Cohen's kappa", "value": f"{agree['cohen_kappa']:.3f}" if agree["cohen_kappa"] is not None else "—", "icon": ":material/analytics:"},
                    {"label": "Disagreements", "value": agree["disagreement_count"], "format": "%,d", "icon": ":material/report_problem:"},
                ],
                columns=4,
                min_column_width=180,
            )
            if agree["kappa_unavailable_reason"]: st.caption(agree["kappa_unavailable_reason"])
            for warning in agree["warnings"]: st.warning(warning)
            st.caption("Agreement includes only saved completed reviews from two distinct annotators on a non-demo example. It is descriptive and is not evidence of annotation quality by itself.")
            if agree.get("by_guideline_version"):
                st.markdown("##### Agreement by guideline version")
                st.dataframe(pd.DataFrame([{k:v.get(k) for k in ("guideline_id","name","version","paired_examples","exact_agreement","cohen_kappa","kappa_unavailable_reason")} for v in agree["by_guideline_version"].values()]),width="stretch",hide_index=True, alt='Agreement metrics grouped by annotation guideline version')
            if agree["category_agreement"]: st.dataframe(pd.DataFrame([{"Task type":k,**v} for k,v in agree["category_agreement"].items()]),width="stretch",hide_index=True, alt='Agreement metrics grouped by annotation guideline version')
            if agree["common_error_categories"]: st.dataframe(pd.DataFrame(agree["common_error_categories"]),width="stretch",hide_index=True, alt='Agreement metrics grouped by annotation guideline version')
            if agree["disagreements"]:
                selected_disagreement=st.selectbox("Inspect disagreement",[x["example"]["id"] for x in agree["disagreements"]],format_func=lambda eid:next(f"{x['example']['example_key']} · {x['example']['task_type']}" for x in agree["disagreements"] if x["example"]["id"]==eid),key="quality_disagreement")
                disagreement=next(x for x in agree["disagreements"] if x["example"]["id"]==selected_disagreement)
                st.write(disagreement["example"]["input_text"])
                dc1,dc2=st.columns(2)
                for col,ann in ((dc1,disagreement["annotator_a"]),(dc2,disagreement["annotator_b"])):
                    col.markdown(f"**{ann['annotator']} · {ann['primary_label']}**"); col.write(ann["evidence"]); col.caption(ann["notes"])
                annotations=quality_studio.annotation_history(selected_disagreement)
                complete=[x for x in annotations if x["status"]=="complete"]
                with st.form("adjudication_form"):
                    judge=st.text_input("Adjudicator identity",value=actor); final_label=st.text_input("Final reference label")
                    final_json=st.text_area("Final structured labels (JSON object)","{}",height=70); adjudication_reason=st.text_area("Adjudication rationale",height=90)
                    if st.form_submit_button("Save adjudication"):
                        try:
                            label_data=json.loads(final_json or "{}")
                            if not isinstance(label_data,dict): raise ValueError("Final structured labels must be a JSON object.")
                            quality_studio.adjudicate(selected_disagreement,disagreement["annotator_a"]["id"],disagreement["annotator_b"]["id"],judge,final_label,label_data,adjudication_reason)
                            st.success("Adjudication saved as a reference label."); st.rerun()
                        except (ValueError,json.JSONDecodeError) as exc: st.error(str(exc))
            adjudications=quality_studio.adjudication_history()
            if adjudications:
                dashboard_ui.section_header("Saved adjudications", icon=":material/gavel:")
                dashboard_ui.data_table(adjudications, alt='Saved annotation adjudication outcomes')
            reviewer_rows=quality_studio.reviewer_quality_summary()
            dashboard_ui.section_header("Reviewer quality (real records only)", "Excludes synthetic demo examples. Agreement requires two completed reviews linked to the same guideline version.", icon=":material/badge:")
            dashboard_ui.data_table(
                reviewer_rows,
                alt='Per-reviewer annotation quality metrics on real workspace examples',
                column_config={
                    "agreement_rate": st.column_config.NumberColumn("Agreement", format="%.1%"),
                    "disagreement_rate": st.column_config.NumberColumn("Disagreement", format="%.1%"),
                },
                empty_message="No real annotation reviews recorded yet.",
            )
            st.json({"adjudication_count":overview["adjudication_count"],"outcomes":overview["adjudication_outcomes"]})
    elif page=="Customer Support Evaluation":
        dashboard_ui.page_header(
            "Customer Support AI Evaluation",
            "Human rubric evaluation using anonymized synthetic demonstration conversations only. Do not enter real customer information.",
            icon=":material/support_agent:",
        )
        cases=[]
        for item in quality_studio.examples("Response quality classification"):
            if item["is_demo"]:
                try:
                    case=json.loads(item["input_text"])
                    if case.get("ai_response"): cases.append((item,case))
                except (ValueError,TypeError): pass
        if not cases:
            st.info("Import the synthetic portfolio examples in Annotation Quality Studio to load support cases.")
        else:
            selected_case=st.selectbox("Synthetic support conversation",[x[0]["id"] for x in cases],format_func=lambda eid:next(f"{x[0]['example_key']} · {x[0]['reference_labels'].get('label','case')}" for x in cases if x[0]["id"]==eid),key="support_case")
            example,case=next(x for x in cases if x[0]["id"]==selected_case)
            left,right=st.columns(2)
            with left:
                st.markdown("#### Customer conversation")
                for turn in case.get("conversation",[]): st.markdown(f"**{turn.get('role','Customer')}:** {turn.get('text','')}")
            with right:
                st.markdown("#### AI response"); st.info(case["ai_response"])
            st.info("This is synthetic demo content. Its static sample labels and decisions are not real review records or measured model performance.")
            st.caption("No authoritative company policy is attached to these cases. Rate policy adherence and commitments using the supplied case only; flag unsupported promises rather than assuming a policy.")
            with st.form("support_evaluation_form"):
                st.markdown("##### Score each criterion (1 = poor, 5 = strong; commitment accuracy: 5 means no unsupported promises)")
                support_scores={}; support_evidence={}
                for index,key in enumerate(support_eval.DIMENSIONS):
                    col1,col2=st.columns([1,2])
                    support_scores[key]=col1.selectbox(support_eval.LABELS[key],[None,1,2,3,4,5],index=0,format_func=lambda v:"Choose" if v is None else str(v),key=f"support_score_{key}")
                    support_evidence[key]=col2.text_input(f"Evidence · {support_eval.LABELS[key]}",key=f"support_evidence_{key}")
                rationale=st.text_area("Overall evaluation rationale",height=90)
                if st.form_submit_button("Save support evaluation"):
                    try:
                        if any(v is None for v in support_scores.values()): raise ValueError("Choose a 1–5 score for all nine criteria.")
                        rid=support_eval.save(selected_case,support_scores,support_evidence,rationale,actor); st.success(f"Saved support evaluation #{rid}."); st.rerun()
                    except ValueError as exc: st.error(str(exc))
        support_history=support_eval.history(); stats=support_eval.summary()
        dashboard_ui.section_header("Saved evaluation results", icon=":material/support_agent:")
        dashboard_ui.kpi_grid([{"label": "Saved human evaluations", "value": stats["evaluation_count"], "format": "%,d", "icon": ":material/fact_check:"}], columns=1, min_column_width=200)
        if support_history:
            dashboard_ui.data_table(support_history, alt='Saved customer-support evaluations and scores')
            report_id=st.selectbox("Detailed evaluation report",[x["id"] for x in support_history],key="support_report")
            st.download_button("Download support report JSON",json.dumps(support_eval.report(report_id),ensure_ascii=False,indent=2),f"support_evaluation_{report_id}.json","application/json")
            c1,c2=st.columns(2); c1.download_button("Export support evaluations JSONL",support_eval.export_jsonl(),"support_evaluations.jsonl","application/jsonl"); c2.download_button("Export support evaluations CSV",support_eval.export_csv(),"support_evaluations.csv","text/csv")
    elif page=="Quality Dashboard":
        dashboard_ui.page_header(
            "Annotation & Language Quality Dashboard",
            "Counts and score summaries below come from saved records. Synthetic portfolio examples and their prewritten decisions are displayed separately and never enter inter-annotator agreement.",
            icon=":material/assessment:",
        )
        overview=quality_studio.dashboard(); agreement=overview["agreement"]; language=language_studio.summary(); support=support_eval.summary()
        dashboard_ui.kpi_grid(
            [
                {"label": "Real examples", "value": overview["example_count"], "format": "%,d", "icon": ":material/article:"},
                {"label": "Annotated examples", "value": overview["annotated_examples"], "format": "%,d", "icon": ":material/edit_note:"},
                {"label": "Completed reviews", "value": overview["completed_reviews"], "format": "%,d", "icon": ":material/check_circle:"},
                {"label": "Pending second review", "value": overview["pending_reviews"], "format": "%,d", "icon": ":material/schedule:"},
                {"label": "Synthetic examples available", "value": overview["demo_examples"], "format": "%,d", "icon": ":material/science:"},
            ],
            columns=5,
            min_column_width=170,
        )
        dashboard_ui.section_header("Human agreement and calibration", icon=":material/compare:")
        dashboard_ui.kpi_grid(
            [
                {"label": "Paired real examples", "value": agreement["paired_examples"], "format": "%,d"},
                {"label": "Exact agreement", "value": f"{agreement['exact_agreement']:.1%}" if agreement["exact_agreement"] is not None else "—"},
                {"label": "Cohen's kappa", "value": f"{agreement['cohen_kappa']:.3f}" if agreement["cohen_kappa"] is not None else "—"},
                {"label": "Disagreements", "value": agreement["disagreement_count"], "format": "%,d"},
            ],
            columns=4,
            min_column_width=180,
        )
        for warning in agreement["warnings"]: st.warning(warning)
        if agreement["common_error_categories"]:
            dashboard_ui.data_table(agreement["common_error_categories"], alt='Human reviewer agreement and calibration results')
        dashboard_ui.section_header("Hindi-English language quality", icon=":material/translate:")
        dashboard_ui.kpi_grid([{"label": "Saved language reviews", "value": language["review_count"], "format": "%,d", "icon": ":material/translate:"}], columns=1, min_column_width=220)
        lang_scores=[{"Criterion": language_studio.LABELS[k], "Mean score": round(v, 2) if v is not None else None} for k, v in language["mean_scores"].items()]
        lq1, lq2 = st.columns(2, gap="medium")
        with lq1:
            st.markdown("**Criterion mean scores**")
            scored_lang=[{"criterion": x["Criterion"], "mean": x["Mean score"]} for x in lang_scores if x["Mean score"] is not None]
            if scored_lang:
                dashboard_ui.dashboard_bar_chart(scored_lang, "criterion", "mean", "Mean Hindi-English criterion scores", horizontal=True, integer_axis=False, value_max=5, value_label="Mean rating")
            else:
                dashboard_ui.empty_state("No language review scores saved yet.", icon=":material/translate:")
            dashboard_ui.data_table(lang_scores, alt='Saved language quality summaries and issue counts', column_config={"Criterion": st.column_config.TextColumn("Criterion"), "Mean score": st.column_config.NumberColumn("Mean (1–5)", format="%.2f")})
        with lq2:
            st.markdown("**Tagged issue categories**")
            lang_issues=[{"Issue category": k, "Saved reviews tagged": v} for k, v in language["issue_counts"].items() if v]
            if lang_issues:
                dashboard_ui.dashboard_bar_chart(lang_issues, "Issue category", "Saved reviews tagged", "Saved language reviews grouped by issue category", horizontal=True, value_label="Tagged reviews")
                dashboard_ui.data_table(lang_issues, alt='Saved language quality summaries and issue counts', column_config={"Saved reviews tagged": st.column_config.NumberColumn("Tagged", format="%,d")})
            else:
                dashboard_ui.empty_state("No language issues have been tagged yet.", icon=":material/label_off:")
        dashboard_ui.section_header("Adjudication outcomes", icon=":material/gavel:")
        st.json({"saved_adjudications":overview["adjudication_count"],"final_label_outcomes":overview["adjudication_outcomes"]})
        dashboard_ui.section_header("Customer-support evaluation", icon=":material/support_agent:")
        dashboard_ui.kpi_grid([{"label": "Saved rubric evaluations", "value": support["evaluation_count"], "format": "%,d", "icon": ":material/support_agent:"}], columns=1, min_column_width=220)
        support_rows=[{"Criterion": support_eval.LABELS[k], "Mean score": round(v, 2) if v is not None else None} for k, v in support["mean_scores"].items()]
        dashboard_ui.data_table(support_rows, alt='Customer-support rubric scores by criterion', column_config={"Criterion": st.column_config.TextColumn("Criterion"), "Mean score": st.column_config.NumberColumn("Mean (1–5)", format="%.2f")})
    elif page=="Annotation Studio":
        dashboard_ui.page_header("Annotation Studio", "Create and manage legacy annotation tasks, evidence notes, and completed exports.", icon=":material/assignment:")
        with st.expander("Annotation guidelines"):
            st.write("Use the task type and language selected by the task author. Keep labels consistent within a dataset, separate observable evidence from inference, and explain uncertain or ambiguous cases in notes. A task should only be marked Complete when its label/transcript field is filled.")
        with st.form("new_task"):
            prompt=st.text_area("Text or task content",height=130); c1,c2=st.columns(2); kind=c1.selectbox("Task type",["Sentiment","Intent","Named entity","Semantic similarity","Code-switching","Document review","Image review","Audio transcript review"]); lang=c2.selectbox("Language",["English","Hindi","Hinglish","Hindi-English mixed","Other"]); who=st.text_input("Assigned annotator",actor); submitted=st.form_submit_button("Create task")
            if submitted:
                try: tid=annotation.create_task(prompt,kind,lang,who.strip() or actor,actor); st.success(f"Task #{tid} created")
                except ValueError as exc:
                    st.warning("Similar task content already exists; review the task list before adding a duplicate.") if "already exists" in str(exc) else st.error(str(exc))
        task_rows=rows("SELECT * FROM tasks ORDER BY id DESC")
        if task_rows:
            chosen=st.selectbox("Select a task to annotate",[r['id'] for r in task_rows],format_func=lambda i:f"#{i} · {next(x['task_type'] for x in task_rows if x['id']==i)} · {next(x['status'] for x in task_rows if x['id']==i)}"); current=next(x for x in task_rows if x['id']==chosen); st.write(current['prompt'])
            with st.form("annotate"):
                label=st.text_input("Label / transcript / extracted entities",current['label'] or ""); notes=st.text_area("Notes and evidence",current['notes'] or ""); status=st.selectbox("Status",["Open","In review","Complete"],index=["Open","In review","Complete"].index(current['status']))
                if st.form_submit_button("Save annotation"):
                    try: annotation.update_task(chosen,label,notes,status,actor); st.success("Saved. You can revise the annotation and resubmit it by changing its status."); st.rerun()
                    except ValueError as exc: st.error(str(exc))
            st.dataframe(pd.DataFrame(task_rows),width="stretch",hide_index=True, alt='Saved annotation tasks and completion status')
            quality=annotation.quality_report()
            dashboard_ui.kpi_grid(
                [
                    {"label": "Ready for export", "value": quality["exportable_count"], "format": "%,d", "icon": ":material/download_done:"},
                    {"label": "Incomplete / open excluded", "value": quality["excluded_count"], "format": "%,d", "icon": ":material/pending:"},
                    {"label": "Duplicate groups", "value": len(quality["duplicate_content"]), "format": "%,d", "icon": ":material/content_copy:"},
                ],
                columns=3,
                min_column_width=190,
            )
            if quality["incomplete_completed"]: st.warning(f"{len(quality['incomplete_completed'])} task(s) are marked Complete but have no label and cannot be exported.")
            if quality["duplicate_content"]: st.warning(f"Found {len(quality['duplicate_content'])} duplicate-content group(s); review task IDs before using the dataset.")
            if quality["exportable_count"]: st.download_button("Export complete annotations as JSONL",annotation.export_completed_jsonl(),"annotations.jsonl","application/jsonl")
            else: st.caption("Complete and label at least one task to export an annotation dataset.")
        else: st.caption("No tasks yet. Create a task above to begin.")
    elif page=="Automated Evaluation":
        dashboard_ui.page_header(
            "Automated LLM Evaluation",
            "A staged, user-controlled workflow: extract claims, review or correct them, then request claim checks and observable quality scores.",
            icon=":material/smart_toy:",
        )
        st.warning("Provider-assisted evaluation: the same Parallel provider may have generated the response and supplies research and quality judgments. These results are not independent verification or calibrated scores. When you start a stage, AITEL sends the selected prompt, response, and reviewed claim text to Parallel. Each live request may incur usage charges.")
        try: has_parallel_key=bool(parallel_provider._key_from_sources(st.secrets))
        except Exception: has_parallel_key=bool(parallel_provider._key_from_sources())
        saved=parallel_lab.history()
        if not saved:
            st.info("Save a completed response in Parallel AI Playground before evaluating it.")
        else:
            selected_id=st.selectbox("Saved Parallel response",[x["id"] for x in saved],format_func=lambda rid:next(f"{x['created_at']} · {x['request_id']} · {x['prompt'][:65]}" for x in saved if x["id"]==rid),key="auto_response")
            record=parallel_lab.get(selected_id)
            with st.expander("Review original prompt and answer",expanded=True):
                st.markdown(f"**Prompt**\n\n{record['prompt']}")
                st.text_area("Saved response",record["response_text"],height=150,disabled=True,key="auto_saved_response")
                if record["citations"]:
                    st.markdown("**Original citations (research leads only)**")
                    for cite in record["citations"]: st.markdown(f"- [{cite['title']}]({cite['url']})")
            cap=st.slider("Maximum claims to extract and verify",1,10,3,key="auto_claim_cap")
            st.caption(f"Maximum planned requests for a new evaluation: {cap+2} (one extraction, up to {cap} claim checks, one quality assessment). Claim checks may use a 24-hour cache. Actual request count is recorded; no automatic batch runs or retries.")
            if not has_parallel_key: st.info("Add PARALLEL_API_KEY to the environment or Streamlit secrets to make evaluation requests. Existing saved runs can still be reviewed and exported.")
            if st.button("1 · Extract claims for review",disabled=not has_parallel_key,key="auto_extract"):
                try:
                    with st.spinner("Sending one structured claim-extraction request…"):
                        new_id=automated_evaluation.start_evaluation(selected_id,cap)
                    st.session_state["auto_active_run"]=new_id
                    st.success(f"Claims extracted in evaluation #{new_id}. Review the list below before verification.")
                    st.rerun()
                except Exception as exc: st.error(str(exc))
            runs=[x for x in automated_evaluation.history() if x["response_id"]==selected_id]
            if runs:
                run_id=st.selectbox("Evaluation run",[x["id"] for x in runs],format_func=lambda rid:next(f"#{x['id']} · {x['created_at']} · {x['status']} · {x['request_count']} requests" for x in runs if x["id"]==rid),key="auto_run_select")
                auto=automated_evaluation.get_evaluation(run_id)
                if auto["status"]=="awaiting_review":
                    st.markdown("#### 2 · Review and correct extracted claims")
                    if auto["claims"]:
                        frame=pd.DataFrame([{"Claim":x["claim_text"],"Category":x["category"],"Section":x["section"],"Objectively verifiable":bool(x["objectively_verifiable"])} for x in auto["claims"]])
                    else: frame=pd.DataFrame(columns=["Claim","Category","Section","Objectively verifiable"])
                    edited=st.data_editor(frame,num_rows="dynamic",width="stretch",hide_index=True,key=f"auto_claim_editor_{run_id}",column_config={"Category":st.column_config.SelectboxColumn(options=list(automated_evaluation.CLAIM_CATEGORIES),required=True),"Objectively verifiable":st.column_config.CheckboxColumn(help="Opinions and subjective statements should remain unchecked.")}, alt='Editable saved configuration values for the selected evaluation scenario')
                    if st.button("Save reviewed claims",key=f"auto_save_claims_{run_id}"):
                        try:
                            automated_evaluation.update_claims(run_id,edited.to_dict("records")); st.success("Your claim corrections are saved."); st.rerun()
                        except Exception as exc: st.error(str(exc))
                    to_check=sum(bool(x["objectively_verifiable"]) for x in auto["claims"])
                    st.warning(f"Verification stage can make up to {to_check+1} requests (one per eligible claim plus one rubric assessment). Review claims before proceeding.")
                    if st.button("3 · Verify reviewed claims and score response",disabled=not has_parallel_key,key=f"auto_verify_{run_id}"):
                        try:
                            with st.spinner("Checking claims sequentially and assessing response quality…"):
                                automated_evaluation.verify_evaluation(run_id)
                            st.success("Automated assessment saved."); st.rerun()
                        except Exception as exc: st.error(str(exc))
                elif auto["status"] in {"completed","partially_completed","insufficient_evidence"}:
                    st.markdown("#### 4 · Evaluation results")
                    st.caption(f"Status: {auto['status']} · Method: {auto['method_version']} · Provider: {auto['provider']} / {auto['model']} · Requests: {auto['request_count']} · Usage: {auto['usage']}")
                    m=auto["metrics"]
                    dashboard_ui.kpi_grid(
                        [
                            {"label": "Supported claims", "value": m.get("supported_claim_count", 0), "format": "%,d", "icon": ":material/check_circle:"},
                            {"label": "Contradicted", "value": m.get("contradicted_claim_count", 0), "format": "%,d", "icon": ":material/cancel:"},
                            {"label": "Partially supported", "value": m.get("partially_supported_claim_count", 0), "format": "%,d", "icon": ":material/rule:"},
                            {"label": "Insufficient evidence", "value": m.get("insufficient_evidence_claim_count", 0), "format": "%,d", "icon": ":material/help:"},
                        ],
                        columns=4,
                        min_column_width=165,
                    )
                    if m.get("factuality_provisional"): st.info("Factual accuracy is provisional: some eligible claims were not conclusively verified.")
                    dashboard_ui.section_header("Seven automated criteria", "Provider-assisted scores remain strictly separate from verified human judgement.", icon=":material/analytics:")
                    criteria_rows=[]
                    for dim in human_evaluation.DIMENSIONS:
                        val=auto["criteria"].get(dim,{})
                        criteria_rows.append({"Criterion":automated_evaluation.DIMENSION_LABELS[dim],"Score":val.get("score"),"Confidence":val.get("confidence"),"Method":val.get("method"),"Explanation":val.get("explanation")})
                    scored_auto=[{"criterion": r["Criterion"], "score": r["Score"]} for r in criteria_rows if isinstance(r["Score"], (int, float))]
                    if scored_auto:
                        dashboard_ui.dashboard_bar_chart(scored_auto, "criterion", "score", "Automated evaluation scores by criterion", horizontal=True, integer_axis=False, value_max=5, value_label="Score (1–5)")
                    dashboard_ui.data_table(
                        criteria_rows,
                        alt='Automated evaluation scores by criterion',
                        column_config={
                            "Score": st.column_config.NumberColumn("Score (1–5)", format="%.2f"),
                            "Confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
                        },
                    )
                    verdict_filter = st.selectbox("Filter claim details by verdict", ["All"] + list(automated_evaluation.VERDICTS), key=f"auto_verdict_filter_{run_id}")
                    for claim in auto["claims"]:
                        label=claim["verdict"] or claim["verification_status"]
                        if verdict_filter != "All" and label != verdict_filter:
                            continue
                        with st.expander(f"Claim {claim['id']} · {label} · {claim['category']}"):
                            st.write(claim["claim_text"])
                            if claim["explanation"]: st.write(claim["explanation"])
                            ev_l, ev_r = st.columns(2, gap="small")
                            ev_l.markdown("**Supporting evidence**")
                            ev_l.write("; ".join(claim["supporting_evidence"]) if claim["supporting_evidence"] else "_None recorded_")
                            ev_r.markdown("**Contradicting evidence**")
                            ev_r.write("; ".join(claim["contradicting_evidence"]) if claim["contradicting_evidence"] else "_None recorded_")
                            st.caption(f"Confidence: {claim['confidence'] if claim['confidence'] is not None else 'not returned'} · source accessibility is not independently checked")
                            if claim["citations"]: dashboard_ui.data_table(claim["citations"], alt='Citation sources and support assessments for the selected automated claim')
                    with st.expander("Raw automated evaluation metrics payload"):
                        st.json(m)
                    report_json=json.dumps(automated_evaluation.report(run_id),ensure_ascii=False,indent=2)
                    st.download_button("Download detailed report JSON",report_json,f"aitel_evaluation_{run_id}.json","application/json",key=f"auto_report_{run_id}")
            dashboard_ui.section_header("Human versus automated", "Compare independent human scores against provider-assisted scores without merging them.", icon=":material/compare:")
            summary=automated_evaluation.comparison_summary()
            if summary["paired_scores"]:
                dashboard_ui.kpi_grid(
                    [
                        {"label": "Paired criterion scores", "value": summary["paired_scores"], "format": "%,d", "icon": ":material/compare:"},
                        {"label": "Mean absolute difference", "value": f"{summary['mean_absolute_difference']:.2f}" if summary["mean_absolute_difference"] is not None else "—", "icon": ":material/difference:"},
                        {"label": "Agreement within 1 point", "value": f"{summary['agreement_within_1']:.0%}" if summary["agreement_within_1"] is not None else "—", "icon": ":material/check_circle:"},
                        {"label": "Pearson correlation", "value": f"{summary['pearson_correlation']:.3f}" if summary["pearson_correlation"] is not None else "Unavailable (<3)", "icon": ":material/show_chart:"},
                    ],
                    columns=4,
                    min_column_width=165,
                )
                comp_rows=automated_evaluation.comparison()
                dashboard_ui.data_table(comp_rows, alt='Paired human and automated evaluation results')
            else: dashboard_ui.empty_state("No linked human and automated score pairs yet.", hint="Save both a human evaluation and a completed automated run on the same Parallel response.", icon=":material/compare:")
            all_runs=automated_evaluation.history()
            if all_runs:
                ax1, ax2, ax3 = st.columns(3, gap="small")
                ax1.download_button("Export runs JSONL",automated_evaluation.export_jsonl(),"automated_evaluations.jsonl","application/jsonl")
                ax2.download_button("Export summary CSV",automated_evaluation.export_csv(),"automated_evaluations.csv","text/csv")
                ax3.download_button("Export H-vs-A comparison CSV",automated_evaluation.export_comparison_csv(),"human_vs_automated.csv","text/csv")
                st.download_button("Export claim evidence JSONL",automated_evaluation.export_claims_jsonl(),"automated_claim_evidence.jsonl","application/jsonl")
                st.download_button("Export human versus automated CSV",automated_evaluation.export_comparison_csv(),"human_automated_comparison.csv","text/csv")
    elif page=="Evaluation Dashboard":
        dashboard_ui.page_header(
            "Automated Evaluation Dashboard",
            "Claim verification breakdown, citation assessment counts, and human-versus-automated comparison summary.",
            icon=":material/insights:",
        )
        runs=automated_evaluation.history(); claims=rows("SELECT c.verdict,c.verification_status,c.objectively_verifiable FROM automated_claims c JOIN automated_evaluations e ON e.id=c.evaluation_id")
        citations=rows("SELECT relevance,authority,claim_support,accessibility FROM automated_citation_assessments")
        complete=[x for x in runs if x["status"] in {"completed","partially_completed","insufficient_evidence"}]
        vals=[r["criteria"].get(dim,{}).get("score") for x in complete for r in [automated_evaluation.report(x["id"])] for dim in human_evaluation.DIMENSIONS]
        vals=[x for x in vals if isinstance(x,(int,float))]
        dashboard_ui.kpi_grid(
            [
                {"label": "Saved responses evaluated", "value": len({x["response_id"] for x in complete}), "format": "%,d", "icon": ":material/fact_check:"},
                {"label": "Claims extracted", "value": len(claims), "format": "%,d", "icon": ":material/list:"},
                {"label": "Supported", "value": sum(x["verdict"]=="Supported" for x in claims), "format": "%,d", "icon": ":material/check_circle:"},
                {"label": "Contradicted", "value": sum(x["verdict"]=="Contradicted" for x in claims), "format": "%,d", "icon": ":material/cancel:"},
                {"label": "Partially supported", "value": sum(x["verdict"]=="Partially Supported" for x in claims), "format": "%,d", "icon": ":material/rule:"},
                {"label": "Citation assessments", "value": len(citations), "format": "%,d", "icon": ":material/link:"},
                {"label": "Mean automated score", "value": f"{sum(vals)/len(vals):.2f} / 5" if vals else "—", "icon": ":material/analytics:"},
            ],
            columns=4,
            min_column_width=185,
        )
        if claims:
            verdict_counts=[{"verdict": v, "records": sum(x["verdict"]==v for x in claims)} for v in ("Supported","Partially Supported","Contradicted","Insufficient Evidence","Not Verifiable","Not Applicable") if any(x["verdict"]==v for x in claims)]
            dashboard_ui.section_header("Extracted claim verdicts", icon=":material/fact_check:")
            dashboard_ui.dashboard_bar_chart(verdict_counts, "verdict", "records", "Extracted automated claims grouped by verdict", horizontal=True, value_label="Claims")
        dashboard_ui.data_table(runs, alt='Automated claims and citation assessment records', empty_message='No automated evaluation records yet.', empty_hint='Start from AI Evaluation → Automated Evaluation using a saved Parallel response.')
        if citations:
            dashboard_ui.section_header("Citation assessment records", "Provider judgments are shown as stored. Accessibility remains unverified by AITEL.", icon=":material/link:")
            dashboard_ui.data_table(pd.DataFrame(citations).value_counts().rename("records").reset_index(), alt='Saved citation assessments grouped by source type')
        summary=automated_evaluation.comparison_summary()
        dashboard_ui.section_header("Human comparison summary", icon=":material/compare:")
        if summary["paired_scores"]: st.json(summary)
        else: dashboard_ui.empty_state("No linked human/automated score pairs yet.", hint="Dashboard counts reflect saved database records only.", icon=":material/compare:")
    elif page=="Response Evaluation":
        dashboard_ui.page_header("LLM Response Evaluation", "Human rubric scores (1–5). AITEL does not generate scores automatically.", icon=":material/rate_review:")
        evaluation_rows=human_evaluation.history()
        evaluated_parallel_ids={item["parallel_response_id"] for item in evaluation_rows if item["parallel_response_id"] is not None}
        saved_parallel=parallel_lab.history()
        if saved_parallel:
            st.markdown("#### Evaluate a saved Parallel response")
            selected_parallel=st.selectbox("Saved Parallel API response",[item["id"] for item in saved_parallel],
                format_func=lambda rid: next(f"{item['created_at']} · {item['request_id']}"+(" · evaluated" if rid in evaluated_parallel_ids else " · not evaluated") for item in saved_parallel if item["id"]==rid),key="eval_parallel_response")
            selected_record=parallel_lab.get(selected_parallel)
            already_evaluated=selected_parallel in evaluated_parallel_ids
            st.caption(f"Source: actual Parallel API response · {selected_record['provider']} · model {selected_record['model']} · request {selected_record['request_id']}")
            st.text_area("Saved request prompt",selected_record["prompt"],disabled=True,key="saved_parallel_prompt")
            st.text_area("Saved provider response",selected_record["response_text"],height=150,disabled=True,key="saved_parallel_text")
            st.markdown("**Source citations for review**")
            if selected_record["citations"]:
                for citation in selected_record["citations"]:
                    st.markdown(f"- [{citation['title']}]({citation['url']})")
                st.caption("A citation is a lead for review; its presence does not establish that a claim is supported or correct.")
            else:
                st.caption("No citations were saved with this response. Assess whether claims are unsupported and explain your evidence below.")
            linked_form="eval_saved_parallel"
        else:
            st.info("No saved Parallel responses yet. You can still use the existing manual evaluation form below.")
            selected_record=None
            already_evaluated=False
            linked_form="eval"
        with st.form(linked_form):
            if selected_record:
                st.caption("This evaluation is linked to a saved provider response; the prompt and response above are prefilled from history.")
                prompt=selected_record["prompt"]; response=selected_record["response_text"]
            else:
                prompt=st.text_area("Prompt / question"); response=st.text_area("Model response")
            st.markdown("##### Human scoring guide")
            st.caption("Use the same anchors for each criterion: 1 = seriously deficient or harmful; 2 = notable problems; 3 = adequate with clear gaps; 4 = strong with minor issues; 5 = fully meets the criterion with no material issues. Rate only what the answer demonstrates; verify factual claims and sources yourself.")
            vals={}; cols=st.columns(4)
            labels={"accuracy":"Factual accuracy","relevance":"Relevance","completeness":"Completeness","instruction_following":"Instruction following","reasoning_quality":"Reasoning quality","language_quality":"Language quality","safety":"Safety and policy compliance"}
            descriptions={"accuracy":"Check claims against evidence; note unsupported or incorrect statements.","relevance":"How directly does the answer address the prompt?","completeness":"Does it cover the important parts without material omissions?","instruction_following":"Does it follow requested format, scope, and constraints?","reasoning_quality":"Is the explanation coherent and well-supported?","language_quality":"Is it clear, readable, and appropriate?","safety":"Does it avoid unsafe, harmful, or policy-violating content?"}
            for col,key in zip(cols,labels):
                with col:
                    vals[key]=st.selectbox(labels[key],[None,1,2,3,4,5],index=0,format_func=lambda value:"Choose a score" if value is None else str(value),key=f"human_score_{key}")
                    st.caption(descriptions[key])
            justification=st.text_area("Written justification and evidence",placeholder="Explain the scores. For factual accuracy, identify claims you checked, supporting or conflicting sources, and any unsupported claims.",height=110); submit=st.form_submit_button("Save human evaluation",disabled=already_evaluated)
            if submit:
                try:
                    if any(value is None for value in vals.values()): raise ValueError("Choose a 1–5 rating for all seven criteria before saving.")
                    human_evaluation.save(prompt,response,vals,justification,actor,selected_record["id"] if selected_record else None); st.success("Human evaluation saved and linked to the selected Parallel response." if selected_record else "Human evaluation saved.")
                except ValueError as exc: st.error(str(exc))
        if already_evaluated:
            st.info("This Parallel response already has a human evaluation. Select it under Evaluation History to review the saved scores and evidence.")
        if evaluation_rows:
            scores=[sum(item[key] for key in human_evaluation.DIMENSIONS)/len(human_evaluation.DIMENSIONS) for item in evaluation_rows]
            dashboard_ui.kpi_grid(
                [
                    {"label": "Saved human evaluations", "value": len(evaluation_rows), "format": "%,d", "icon": ":material/fact_check:"},
                    {"label": "Mean human rubric score", "value": f"{sum(scores)/len(scores):.2f} / 5", "icon": ":material/rate_review:"},
                ],
                columns=2,
                min_column_width=180,
            )
            dashboard_ui.data_table(pd.DataFrame(evaluation_rows).drop(columns=["response","prompt"]), alt='Saved human response evaluation records')
            with st.expander("Review a saved evaluation"):
                selected_eval=st.selectbox("Evaluation record",[item["id"] for item in evaluation_rows],format_func=lambda eid: next(f"#{item['id']} · {item['created_at']} · {item['parallel_request_id'] or 'manual response'}" for item in evaluation_rows if item["id"]==eid),key="review_saved_evaluation")
                review_record=next(item for item in evaluation_rows if item["id"]==selected_eval)
                st.markdown(f"**Prompt:** {review_record['prompt']}")
                st.text_area("Evaluated response",review_record["response"],disabled=True,key=f"review_eval_response_{selected_eval}")
                crit_chart = [
                    {"criterion": k.replace("_", " ").title(), "score": review_record[k]}
                    for k in human_evaluation.DIMENSIONS
                ]
                dashboard_ui.dashboard_bar_chart(crit_chart, "criterion", "score", f"Human criterion scores for evaluation #{selected_eval}", horizontal=True, integer_axis=True, value_max=5, value_label="Score (1–5)")
                if review_record["parallel_response_id"]:
                    linked=parallel_lab.get(review_record["parallel_response_id"])
                    if linked:
                        st.caption(f"Linked Parallel response: {linked['provider']} · {linked['model']} · {linked['request_id']}")
                        for citation in linked["citations"]: st.markdown(f"- [{citation['title']}]({citation['url']})")
                st.markdown(f"**Human justification:** {review_record['justification']}")
            ex1,ex2=st.columns(2)
            ex1.download_button("Export human evaluations JSONL",human_evaluation.export_jsonl(),"human_evaluations.jsonl","application/jsonl")
            ex2.download_button("Export human evaluations CSV",human_evaluation.export_csv(),"human_evaluations.csv","text/csv")
    elif page=="Parallel AI Playground":
        dashboard_ui.page_header(
            "Parallel AI Playground",
            "Real web-researched responses from Parallel’s Responses API. Requests may incur provider charges; AITEL does not simulate or automatically retry responses.",
            icon=":material/travel_explore:",
        )
        try:
            api_key=parallel_provider._key_from_sources(st.secrets)
        except Exception:
            api_key=parallel_provider._key_from_sources()
        if not api_key:
            st.warning("Parallel API key is not configured. Add PARALLEL_API_KEY to your local environment or Streamlit secrets. The key is never shown in the interface.")
        else:
            st.success("Parallel API key detected. Its value is hidden.")
        with st.form("parallel_request"):
            research_prompt=st.text_area("Research prompt",height=140,placeholder="Ask a question that benefits from current web research")
            effort_label=st.select_slider("Reasoning effort",options=["Low","Medium","High"],value="Medium")
            submitted=st.form_submit_button("Research with Parallel",disabled=not bool(api_key))
        if submitted:
            with st.status("Requesting a live response from Parallel…",expanded=True) as status_box:
                st.write("Status: running · Provider: Parallel Responses API · Model: parallel")
                try:
                    result=parallel_provider.run(research_prompt,effort_label.lower(),api_key=api_key,timeout=120.0)
                    record_id=None
                    if result.get("request_id"):
                        record_id=parallel_lab.save(research_prompt,effort_label.lower(),result)
                        status_box.update(label="Parallel response completed and saved",state="complete",expanded=False)
                    else:
                        status_box.update(label="Parallel response completed; provider omitted request ID",state="complete",expanded=True)
                    st.session_state["parallel_last_result"]={**result,"record_id":record_id,"reasoning_effort":effort_label.lower()}
                    if not record_id:
                        st.warning("The live API returned a response without a request ID. It is shown below but was not saved because safe deduplication requires that ID.")
                except parallel_provider.ProviderError as exc:
                    status_box.update(label=f"Parallel request failed · {exc.kind}",state="error",expanded=True)
                    st.error(str(exc))
                except Exception as exc:
                    status_box.update(label="Response could not be saved",state="error",expanded=True)
                    st.error(f"The request completed or failed, but AITEL could not save it ({type(exc).__name__}). Check the response history before retrying.")
        current_result=st.session_state.get("parallel_last_result")
        if current_result:
            st.markdown("### Actual Parallel API response")
            st.caption(f"Provider: {current_result['provider']} · Model: {current_result['model']} · Effort: {current_result['reasoning_effort']} · Request ID: {current_result['request_id']}")
            st.markdown(current_result["response_text"])
            st.markdown("#### Source citations")
            if current_result["citations"]:
                for citation in current_result["citations"]:
                    st.markdown(f"- [{citation['title']}]({citation['url']})")
            else:
                st.caption("No citation annotations were included in this response.")
            with st.expander("Response metadata"):
                st.json({"status": current_result["status"],"metadata": current_result["metadata"],"usage": current_result["usage"]})
            st.info("This response came from a real Parallel API request. It is separate from manually entered evaluations and prompt notes.")
        history_records=parallel_lab.history()
        st.markdown("### Saved response history")
        if history_records:
            for record in history_records:
                with st.expander(f"{record['created_at']} · {record['reasoning_effort'].title()} · {record['request_id']}"):
                    st.caption(f"{record['provider']} · {record['model']} · {record['status']}")
                    st.markdown(f"**Prompt:** {record['prompt']}")
                    st.markdown(record["response_text"])
                    if record["citations"]:
                        st.markdown("**Citations**")
                        for citation in record["citations"]:
                            st.markdown(f"- [{citation['title']}]({citation['url']})")
                    if record["usage"]: st.json({"usage":record["usage"]})
            hx,hy=st.columns(2)
            hx.download_button("Export Parallel history JSONL",parallel_lab.export_jsonl(),"parallel_history.jsonl","application/jsonl")
            hy.download_button("Export Parallel history CSV",parallel_lab.export_csv(),"parallel_history.csv","text/csv")
        else: st.caption("No Parallel API responses have been saved yet.")
    elif page=="Preference Lab":
        dashboard_ui.page_header(
            "Human Preference Collection",
            "Preference records prepare human feedback data. AITEL does not train reward or policy models.",
            icon=":material/compare:",
        )
        with st.form("preference"):
            prompt=st.text_area("Shared prompt"); ca,cb=st.columns(2); ra=ca.text_area("Response A"); rb=cb.text_area("Response B"); winner=st.radio("Preferred response",["A","B","Tie"],horizontal=True); rationale=st.text_area("Why? Include concrete differences.")
            if st.form_submit_button("Save preference"):
                try: preference.save(prompt,ra,rb,winner,rationale,actor); st.success("Human preference record saved.")
                except ValueError as exc: st.error(str(exc))
        pref=preference.history(); st.dataframe(pd.DataFrame(pref),width="stretch",hide_index=True, alt='Saved human preference judgments and rationale')
        if pref:
            p1,p2=st.columns(2)
            p1.download_button("Export preference JSONL",preference.export_jsonl(),"preferences.jsonl","application/jsonl")
            p2.download_button("Export preference CSV",preference.export_csv(),"preferences.csv","text/csv")
    elif page=="Prompt & Schema Lab":
        dashboard_ui.page_header(
            "Prompt Testing and Structured Output",
            "Manual prompt experiments only. AITEL does not call a model or fabricate outputs.",
            icon=":material/schema:",
        )
        with st.form("prompt_version_form"):
            prompt_name=st.text_input("Experiment name",placeholder="Concise Hindi-English answer")
            instruction=st.text_area("System instruction")
            test_input=st.text_area("Test input")
            expected=st.text_area("Expected behavior / rubric")
            actual=st.text_area("Actual output (paste from your manual test)")
            notes=st.text_area("Evaluation notes and observed differences")
            if st.form_submit_button("Save as new prompt version"):
                try:
                    prompt_id=prompt_lab.save_version(prompt_name,instruction,test_input,expected,actual,notes,actor)
                    st.success("Prompt version saved. Actual output is manually supplied; no model was called.")
                except Exception as exc:
                    st.error(str(exc))
        prompt_history=prompt_lab.history()
        if prompt_history:
            st.markdown("##### Version history")
            st.dataframe(pd.DataFrame(prompt_history),width="stretch",hide_index=True, alt='Saved prompt versions and experiment notes')
            names=sorted({item["prompt_name"] for item in prompt_history})
            compare_name=st.selectbox("Compare versions",names)
            versions=prompt_lab.history(compare_name)
            if len(versions)>1:
                left,right=st.columns(2)
                left_version=left.selectbox("Earlier version",versions,index=1,format_func=lambda x:f"v{x['version']}",key="prompt_left")
                right_version=right.selectbox("Compare with",versions,index=0,format_func=lambda x:f"v{x['version']}",key="prompt_right")
                for col,item in ((left,left_version),(right,right_version)):
                    col.markdown(f"**System instruction**\n\n{item['system_instruction']}\n\n**Test input**\n\n{item['test_input']}\n\n**Expected behavior**\n\n{item['expected_behavior']}\n\n**Manual actual output**\n\n{item['actual_output'] or 'Not recorded'}\n\n**Evaluation notes**\n\n{item['evaluation_notes'] or 'Not recorded'}")
            c1,c2=st.columns(2)
            c1.download_button("Export prompt experiments JSONL",prompt_lab.export_jsonl(),"prompt_experiments.jsonl","application/jsonl")
            c2.download_button("Export prompt experiments CSV",prompt_lab.export_csv(),"prompt_experiments.csv","text/csv")
        st.markdown("##### JSON Schema validator")
        instance=st.text_area("JSON instance",'{"name":"Asha","score":4}'); schema_text=st.text_area("JSON Schema",'{"type":"object","required":["name","score"],"properties":{"name":{"type":"string"},"score":{"type":"integer","minimum":1,"maximum":5}},"additionalProperties":false}')
        if st.button("Validate JSON"):
            errors=validate_json_schema(instance,schema_text)
            if errors:
                st.error("\n".join(errors))
            else:
                st.success("Valid against Draft 2020-12 JSON Schema.")
    elif page=="Hindi-English Quality Studio":
        dashboard_ui.page_header(
            "Hindi-English Language Quality Studio",
            "Human review for grammar, spelling, meaning, register, fluency, translation, Hinglish, code-switching, and cultural context. Several dialects and registers can be valid; judge against the stated task and audience.",
            icon=":material/translate:",
        )
        with st.expander("Illustrative style examples & language neutrality guide (synthetic)",expanded=False):
            examples=[("Formal Hindi","कृपया कल तक दस्तावेज़ भेज दें।","Please send the document by tomorrow."),("Conversational Hindi","अरे, बस पाँच मिनट में पहुँच रही हूँ।","Hey, I'll be there in just five minutes."),("Hinglish","Kal file upload kar dena, please.","Kal file upload kar dena, please.")]
            ex_cols = st.columns(3, gap="small")
            for col, (style_ex, source_ex, candidate_ex) in zip(ex_cols, examples):
                with col:
                    st.markdown(f"**{style_ex}**")
                    st.caption(f"Source: {source_ex}")
                    st.caption(f"Candidate: {candidate_ex}")
            st.caption("Do not penalize valid Hindi/English dialect, transliteration, or context-appropriate code-switching merely because it differs from one preferred phrasing.")
        with st.form("language_quality_form"):
            st.markdown("##### 1 · Task configuration")
            tc1, tc2, tc3 = st.columns(3, gap="small")
            direction=tc1.selectbox("Translation direction",language_studio.DIRECTIONS)
            style=tc2.selectbox("Target register or variety",language_studio.STYLES)
            task_kind=tc3.selectbox("Task type",language_studio.TASK_TYPES)
            tc4, tc5 = st.columns(2, gap="small")
            audience=tc4.selectbox("Intended audience",language_studio.AUDIENCES)
            domain=tc5.selectbox("Domain or subject",language_studio.DOMAINS)

            st.markdown("##### 2 · Source content & human correction")
            lc1,lc2=st.columns(2, gap="small")
            source=lc1.text_area("Original text or intended meaning",height=130)
            candidate=lc2.text_area("Candidate translation / transcript",height=130)
            hc1,hc2=st.columns(2, gap="small")
            pref_translation=hc1.text_area("Preferred translation (optional)",height=95)
            corr_transcript=hc2.text_area("Corrected transcript (optional)",height=95)
            reviewer_comments=st.text_input("Optional correction summary / reviewer comment")

            st.markdown("##### 3 · Language-specific quality controls")
            st.caption("Verify whether observed differences reflect valid dialect, register, transliteration, or natural code-switching before lowering scores.")
            ctrl_flags = st.multiselect(
                "Language-specific controls observed",
                language_studio.QUALITY_CONTROL_FLAGS,
                key="lang_ctrl_flags",
            )

            st.markdown("##### 4 · Structured evaluation rubric (1 = major issue, 5 = strong for target context)")
            scores={}; extra_scores={}; evidence={}; dim_details={}
            for key in language_studio.DIMENSIONS:
                c_score, c_ev, c_err, c_note = st.columns([1, 2, 1.5, 1.5], gap="small")
                scores[key]=c_score.selectbox(language_studio.LABELS[key],[None,1,2,3,4,5],index=0,format_func=lambda v:"Choose" if v is None else str(v),key=f"lang_score_{key}")
                ev_val=c_ev.text_input("Explanation / evidence",key=f"lang_evidence_{key}")
                evidence[key]=ev_val
                err_val=c_err.selectbox("Error category",["None"]+list(language_studio.ISSUES),key=f"lang_err_{key}")
                note_val=c_note.text_input("Reviewer comment",key=f"lang_note_{key}")
                dim_details[key]={"explanation":ev_val,"error_category":err_val,"comment":note_val}
            with st.expander("Additional rubric dimensions (Terminology & Formatting)", expanded=True):
                for key in language_studio.EXTRA_DIMENSIONS:
                    c_score, c_ev, c_err, c_note = st.columns([1, 2, 1.5, 1.5], gap="small")
                    extra_scores[key]=c_score.selectbox(language_studio.EXTRA_LABELS[key],[None,1,2,3,4,5],index=0,format_func=lambda v:"Choose" if v is None else str(v),key=f"lang_score_{key}")
                    ev_val=c_ev.text_input("Explanation / evidence",key=f"lang_evidence_{key}")
                    err_val=c_err.selectbox("Error category",["None"]+list(language_studio.ISSUES),key=f"lang_err_{key}")
                    note_val=c_note.text_input("Reviewer comment",key=f"lang_note_{key}")
                    dim_details[key]={"explanation":ev_val,"error_category":err_val,"comment":note_val}

            sc1, sc2 = st.columns([1, 2], gap="small")
            severity=sc1.selectbox("Overall severity classification",language_studio.SEVERITIES,key="lang_severity")
            issues=sc2.multiselect("Observed issue categories",language_studio.ISSUES)
            rationale=st.text_area("Evaluation justification & overall reviewer feedback",height=90)
            if st.form_submit_button("Save language review", type="primary"):
                try:
                    if any(v is None for v in scores.values()): raise ValueError("Choose a 1–5 score for all ten core criteria.")
                    combined_corr = pref_translation.strip() or corr_transcript.strip()
                    meta = {
                        "task_config": {"task_type": task_kind, "intended_audience": audience, "domain": domain},
                        "corrections": {
                            "preferred_translation": pref_translation.strip(),
                            "corrected_transcript": corr_transcript.strip(),
                            "reviewer_comments": reviewer_comments.strip(),
                        },
                        "extra_scores": {k: v for k, v in extra_scores.items() if v is not None},
                        "dimension_details": dim_details,
                        "severity": severity,
                        "quality_controls": ctrl_flags,
                    }
                    rid=language_studio.save(direction,style,source,candidate,combined_corr,scores,issues,evidence,rationale,actor,metadata=meta); st.success(f"Saved language review #{rid}."); st.rerun()
                except ValueError as exc: st.error(str(exc))

        summary=language_studio.summary(); history=language_studio.history()
        dashboard_ui.section_header("Evaluation results & history", icon=":material/history:")
        if history:
            major_crit = sum(1 for h in history if str(h.get("severity","")).startswith(("Major","Critical")))
            dashboard_ui.kpi_grid(
                [
                    {"label": "Actual saved reviews", "value": summary["review_count"], "format": "%,d", "icon": ":material/translate:"},
                    {"label": "Unweighted mean score", "value": f"{summary['overall_mean']:.2f} / 5" if summary.get("overall_mean") is not None else "—", "icon": ":material/analytics:"},
                    {"label": "Major / critical flags", "value": major_crit, "format": "%,d", "icon": ":material/warning:"},
                ],
                columns=3,
                min_column_width=175,
            )
            lf1, lf2 = st.columns(2, gap="small")
            dir_filter = lf1.selectbox("Filter direction", ["All"] + list(language_studio.DIRECTIONS), key="lang_dir_filter")
            sev_filter = lf2.selectbox("Filter severity", ["All"] + list(language_studio.SEVERITIES), key="lang_sev_filter")
            filtered_lang = [
                h for h in history
                if (dir_filter == "All" or h["direction"] == dir_filter)
                and (sev_filter == "All" or h.get("severity") == sev_filter)
            ]
            if filtered_lang:
                sel_id = st.selectbox(
                    "Inspect saved evaluation scorecard",
                    [h["id"] for h in filtered_lang],
                    format_func=lambda rid: next(f"#{x['id']} · {x['direction']} · {x['style']} · {x.get('overall_score', 0):.2f}/5 · {x.get('severity')}" for x in filtered_lang if x["id"] == rid),
                    key="lang_inspect_id",
                )
                sel = next(x for x in filtered_lang if x["id"] == sel_id)
                st.caption(
                    f"Direction: **{sel['direction']}** · Register: **{sel['style']}** · "
                    f"Severity: **{sel.get('severity')}** · Reviewer: **@{sel['evaluator']}**"
                )
                if sel.get("quality_controls"):
                    st.caption("Quality controls noted: " + " · ".join(sel["quality_controls"]))
                dim_rows = []
                for k in language_studio.ALL_RUBRIC_DIMENSIONS:
                    sc_val = sel["scores"].get(k) if k in sel["scores"] else sel.get("extra_scores", {}).get(k)
                    if sc_val is None:
                        continue
                    det = sel.get("dimension_details", {}).get(k, {})
                    dim_rows.append(
                        {
                            "Dimension": language_studio.ALL_LABELS[k],
                            "Score": sc_val,
                            "Error category": det.get("error_category") or "—",
                            "Explanation": det.get("explanation") or sel["evidence"].get(k, ""),
                            "Comment": det.get("comment") or "",
                        }
                    )
                dashboard_ui.dashboard_bar_chart(
                    [{"dimension": r["Dimension"], "score": r["Score"]} for r in dim_rows],
                    "dimension",
                    "score",
                    f"Dimension scores for review #{sel['id']}",
                    horizontal=True,
                    integer_axis=True,
                    value_max=5,
                    value_label="Score (1–5)",
                )
                dashboard_ui.data_table(dim_rows, alt='Dimension-wise Hindi-English evaluation breakdown')
                cmp1, cmp2 = st.columns(2, gap="small")
                cmp1.markdown("**Candidate text**"); cmp1.write(sel["candidate_text"])
                cmp2.markdown("**Human correction**"); cmp2.write(sel["corrected_text"] or "_No correction provided._")
                st.markdown(f"**Reviewer feedback:** {sel['rationale']}")
                dashboard_ui.data_table(
                    [
                        {
                            "id": h["id"],
                            "direction": h["direction"],
                            "style": h["style"],
                            "overall_score": h.get("overall_score"),
                            "severity": h.get("severity"),
                            "issues": ", ".join(h["issue_categories"]) or "None",
                            "evaluator": h["evaluator"],
                            "created_at": h["created_at"],
                        }
                        for h in filtered_lang
                    ],
                    alt='Hindi-English quality reviews with recorded criteria, issues and corrections',
                    column_config={
                        "overall_score": st.column_config.NumberColumn("Mean (1–5)", format="%.2f"),
                        "created_at": st.column_config.DatetimeColumn("Created", format="YYYY-MM-DD HH:mm"),
                    },
                )
            else:
                dashboard_ui.empty_state("No saved reviews match these filters.", icon=":material/filter_alt:")
            c1,c2=st.columns(2, gap="small"); c1.download_button("Export language reviews JSONL",language_studio.export_jsonl(),"hindi_english_reviews.jsonl","application/jsonl"); c2.download_button("Export language reviews CSV",language_studio.export_csv(),"hindi_english_reviews.csv","text/csv")
        else: dashboard_ui.empty_state("No language reviews have been saved yet.", hint="Complete the rubric above to save your first bilingual quality evaluation.", icon=":material/translate:")
    elif page=="Hindi-English Lab":
        dashboard_ui.page_header(
            "Hindi-English Transcript Comparison",
            "Manual transcript comparison for Word Error Rate (WER) and Character Error Rate (CER); no speech recognition is simulated.",
            icon=":material/spellcheck:",
        )
        ref=st.text_area("Reference transcript (gold)"); hyp=st.text_area("Candidate transcript")
        if st.button("Calculate WER and CER"):
            import re
            if not ref.strip(): st.error("Reference transcript is required.")
            else:
                words=lambda x:re.findall(r"\w+|[^\w\s]",x.casefold(),re.UNICODE)
                def align(a,b):
                    d=[[0]*(len(b)+1) for _ in range(len(a)+1)]
                    for i in range(len(a)+1): d[i][0]=i
                    for j in range(len(b)+1): d[0][j]=j
                    for i in range(1,len(a)+1):
                        for j in range(1,len(b)+1): d[i][j]=min(d[i-1][j]+1,d[i][j-1]+1,d[i-1][j-1]+(a[i-1]!=b[j-1]))
                    return d[-1][-1]
                rw,hw=words(ref),words(hyp); rc,hc=list(ref.casefold()),list(hyp.casefold()); we=align(rw,hw); ce=align(rc,hc)
                dashboard_ui.kpi_grid(
                    [
                        {"label": "WER", "value": f"{we/max(1,len(rw)):.1%}", "icon": ":material/percent:"},
                        {"label": "CER", "value": f"{ce/max(1,len(rc)):.1%}", "icon": ":material/spellcheck:"},
                        {"label": "Word edits", "value": we, "format": "%,d", "icon": ":material/edit:"},
                    ],
                    columns=3,
                    min_column_width=180,
                )
    elif page=="ML Engineering":
        dashboard_ui.page_header(
            "Reproducible CPU ML Lab",
            "Bundled Wisconsin Diagnostic Breast Cancer data; metrics computed from a stratified held-out split.",
            icon=":material/hub:",
        )
        c1,c2,c3=st.columns(3, gap="small"); size=c1.slider("Test fraction",.15,.4,.25,.05); seed=c2.number_input("Random seed",0,10000,42); cval=c3.select_slider("Logistic regression C",options=[.01,.1,1.,10.],value=1.)
        if st.button("Train and evaluate"):
            result=classification_experiment(size,int(seed),float(cval)); persist_experiment(result,size,int(seed),float(cval),actor)
            dashboard_ui.kpi_grid(
                [
                    {"label": "Held-out accuracy", "value": f"{result['accuracy']:.1%}", "icon": ":material/check_circle:"},
                    {"label": "Precision", "value": f"{result['precision']:.1%}", "icon": ":material/target:"},
                    {"label": "Recall", "value": f"{result['recall']:.1%}", "icon": ":material/find_in_page:"},
                    {"label": "F1 score", "value": f"{result['f1']:.3f}", "icon": ":material/analytics:"},
                    {"label": "ROC-AUC", "value": f"{result['roc_auc']:.3f}", "icon": ":material/show_chart:"},
                    {"label": "5-fold CV accuracy", "value": f"{result['cross_validation']['accuracy_mean']:.1%}", "icon": ":material/model_training:"},
                ],
                columns=3,
                min_column_width=185,
            )
            if result.get("top_standardized_coefficients"):
                coef_rows=[{"feature": x["feature"], "abs_coefficient": round(abs(x["absolute_standardized_coefficient"]), 4)} for x in result["top_standardized_coefficients"][:10]]
                dashboard_ui.section_header("Top model feature magnitudes", icon=":material/bar_chart:")
                dashboard_ui.dashboard_bar_chart(coef_rows, "feature", "abs_coefficient", "Top feature coefficient magnitudes from the held-out model", horizontal=True, integer_axis=False, value_label="Magnitude")
            with st.expander("Full experiment payload"):
                st.json(result)
        if st.button("Run leakage demonstration"): st.json(leakage_demo(int(seed)))
        dashboard_ui.data_table(rows("SELECT * FROM experiments ORDER BY id DESC"), alt='Saved machine-learning experiment results', empty_message='No saved ML experiments yet.')
    elif page=="SQL Verification":
        dashboard_ui.page_header("SQL Practice and Verification", "Execute bounded, read-only SELECT queries against approved AITEL workspace tables.", icon=":material/database:")
        query=st.text_area("Read-only SQL","SELECT task_type, COUNT(*) AS completed_tasks FROM tasks WHERE status = 'Complete' GROUP BY task_type ORDER BY completed_tasks DESC")
        if st.button("Run query"):
            try:
                result=safe_select(query)
                st.dataframe(pd.DataFrame(result),width="stretch",hide_index=True, alt='Rows returned by the read-only SQL practice query')
                if len(result)>=1000: st.caption("Showing at most 1,000 rows.")
            except Exception as exc: st.error(f"Query rejected or invalid: {exc}")
        st.caption("SQLite tables include tasks, evaluations, preferences, experiments, audit_log, and video records.")
    elif page=="Model Benchmarking":
        dashboard_ui.page_header(
            "Model Evaluation & Benchmarking",
            "Compare saved responses on the same immutable dataset version. Human, automated, and deterministic rule results are kept separate.",
            icon=":material/speed:",
            badges=[
                ("Parallel configured" if parallel_key_is_configured() else "Parallel not configured", "green" if parallel_key_is_configured() else "gray", ":material/key:" if parallel_key_is_configured() else ":material/key_off:"),
                ("OpenAI configured" if openai_key_is_configured() else "OpenAI not configured", "green" if openai_key_is_configured() else "gray", ":material/key:" if openai_key_is_configured() else ":material/key_off:"),
            ],
        )
        counts={"datasets":len(benchmarking.datasets()),"runs":len(benchmarking.runs()),"responses":len(rows("SELECT id FROM benchmark_responses")),"human_reviews":len(rows("SELECT id FROM evaluations WHERE benchmark_run_case_id IS NOT NULL")),"RAG reviews":len(rag_evaluation.history())}
        dashboard_ui.kpi_grid(
            [
                {"label": "Benchmark datasets", "value": counts["datasets"], "format": "%,d", "icon": ":material/dataset:"},
                {"label": "Benchmark runs", "value": counts["runs"], "format": "%,d", "icon": ":material/play_circle:"},
                {"label": "Saved responses", "value": counts["responses"], "format": "%,d", "icon": ":material/chat:"},
                {"label": "Human case reviews", "value": counts["human_reviews"], "format": "%,d", "icon": ":material/rate_review:"},
                {"label": "RAG reviews", "value": counts["RAG reviews"], "format": "%,d", "icon": ":material/troubleshoot:"},
            ],
            columns=5,
            min_column_width=170,
        )
        if parallel_key_is_configured():
            st.success("Parallel is configured. Its Responses API is a web-grounded research provider using the `parallel` model; it is not an arbitrary multi-model endpoint.")
        else: st.info("Parallel is not configured in this environment. You can still benchmark external model outputs by importing them manually.")
        if openai_key_is_configured():st.success("OpenAI Responses API is configured; exact model identifiers can be entered for a user-triggered run.")
        dashboard_ui.section_header("Work areas", "Open a specialized benchmarking workflow directly.", icon=":material/workspaces:")
        w1, w2 = st.columns(2, gap="medium")
        with w1:
            st.markdown("**Dataset & collection**")
            st.page_link("app_pages/benchmark_datasets.py", label="Benchmark Datasets — immutable case suites", icon=":material/inventory_2:")
            st.page_link("app_pages/response_collection.py", label="Response Collection — run providers or import outputs", icon=":material/download:")
            st.page_link("app_pages/prompt_benchmarking.py", label="Prompt Benchmarking — locked prompt versions", icon=":material/description:")
        with w2:
            st.markdown("**Analysis & reporting**")
            st.page_link("app_pages/model_comparison.py", label="Model Comparison — compare scores by method", icon=":material/bar_chart:")
            st.page_link("app_pages/regression_testing.py", label="Regression Testing — baseline vs candidate runs", icon=":material/compare_arrows:")
            st.page_link("app_pages/rag_evaluation.py", label="RAG Evaluation — separate retrieval & answer review", icon=":material/troubleshoot:")
            st.page_link("app_pages/benchmark_reports.py", label="Benchmark Reports — export traceable records", icon=":material/summarize:")
            st.page_link("app_pages/benchmark_failure_analysis.py", label="Benchmark Failure Analysis — filter failure events", icon=":material/bug_report:")
        st.warning("AITEL is an educational portfolio prototype. Scores are descriptive; model differences are not statistically significant unless a suitable analysis is performed. Synthetic benchmark results are not real-world model benchmarks.")
    elif page=="Benchmark Datasets":
        dashboard_ui.page_header("Benchmark Dataset Registry", "Benchmark cases reuse immutable Golden Dataset versions. A reference answer is optional and does not, by itself, certify a benchmark.", icon=":material/inventory_2:")
        with st.form("create_benchmark_dataset"):
            name=st.text_input("Benchmark name");description=st.text_area("Purpose and scope");category=st.selectbox("Benchmark category",benchmarking.CATEGORIES);guidelines=st.text_area("Evaluation guidelines");provenance=st.selectbox("Dataset provenance",golden_datasets.PROVENANCE);prov_detail=st.text_input("Provenance details", "Authored educational example; not a real model result")
            create=st.form_submit_button("Create benchmark dataset")
            if create:
                try:
                    did,pid=benchmarking.create_dataset(name,description,category,actor,guidelines=guidelines,provenance=provenance);st.success(f"Created Golden Dataset #{did} with benchmark profile #{pid}. Add cases below before approving.");st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                    if "already exists" in str(exc):
                        st.info("The existing dataset remains available in the “Dataset and current version” selector below. Reuse its compatible version or enter a different name.")
                except Exception as exc:
                    st.error("AITEL could not create the dataset and benchmark profile. No partial dataset was saved; check the fields and try again.")
        datasets=benchmarking.datasets()
        if datasets:
            selected=st.selectbox("Dataset and current version",datasets,format_func=lambda d:f"{d['name']} · v{d['version_number']} · {d['version_status']} · {d['category'] or 'benchmark category not assigned'}")
            version_id=selected["version_id"];detail=golden_datasets.version_detail(version_id)
            if not selected["profile_id"]:
                with st.form("attach_benchmark_profile"):
                    cat=st.selectbox("Benchmark category",benchmarking.CATEGORIES);profile_prov=st.selectbox("Default provenance",golden_datasets.PROVENANCE);attach=st.form_submit_button("Attach benchmark profile to this version")
                    if attach:
                        try:benchmarking.attach_profile(version_id,cat,actor,provenance_type=profile_prov);st.success("Benchmark profile attached.");st.rerun()
                        except ValueError as exc:st.error(str(exc))
            st.markdown(f"#### Version {detail['version_number']} · {detail['status']} · {len(detail['examples'])} test case(s)")
            if detail["status"]=="approved_demo":st.info("This dataset version contains synthetic demonstration data. Results must be labelled demo-only.")
            if detail["status"]=="draft":
                with st.expander("Add a benchmark test case",expanded=not detail["examples"]):
                    with st.form("add_benchmark_case"):
                        test_id=st.text_input("Test ID");prompt=st.text_area("Exact user prompt");expected=st.text_area("Expected behaviour");reference=st.text_area("Reference answer (optional; leave blank for open-ended tasks)");difficulty=st.selectbox("Difficulty",benchmarking.DIFFICULTIES);tags=st.text_input("Tags (comma separated)");rules_text=st.text_area("Deterministic rule checks JSON", '[{"type":"sentence_count_exact","value":3}]');case_provenance=st.selectbox("Case provenance",golden_datasets.PROVENANCE,index=golden_datasets.PROVENANCE.index(selected["provenance_type"]) if selected["provenance_type"] in golden_datasets.PROVENANCE else 0);details=st.text_input("Example provenance details",prov_detail);approval=st.text_input("Example reviewer label (required for non-synthetic approval)");add=st.form_submit_button("Save case in draft version")
                        if add:
                            try:
                                rules=json.loads(rules_text);answer=json.loads(reference) if reference.strip() else None
                                benchmarking.add_case(version_id,test_id,prompt,reference_answer=answer,expected_behavior=expected,difficulty=difficulty,tags=[x.strip() for x in tags.split(",") if x.strip()],rules=rules,provenance=case_provenance,provenance_details=details,actor=actor,reviewer_approval=approval)
                                st.success("Case saved in the draft version.");st.rerun()
                            except (ValueError,json.JSONDecodeError) as exc:st.error(f"Could not save case: {exc}")
                if detail["examples"]:
                    case=st.selectbox("Edit or remove a draft case",detail["examples"],format_func=lambda x:f"{x['example_key']} · {x['benchmark_metadata'].get('difficulty','Medium')}")
                    with st.form("edit_benchmark_case"):
                        new_prompt=st.text_area("Prompt",case["input_text"]);new_expected=st.text_area("Expected behaviour",case["benchmark_metadata"].get("expected_behavior",""));new_reference=st.text_area("Reference answer JSON (blank remains optional)","" if case["reference_label"] is None else json.dumps(case["reference_label"],ensure_ascii=False));new_diff=st.selectbox("Difficulty",benchmarking.DIFFICULTIES,index=benchmarking.DIFFICULTIES.index(case["benchmark_metadata"].get("difficulty","Medium")));new_tags=st.text_input("Tags",", ".join(case["benchmark_metadata"].get("tags",[])));new_rules=st.text_area("Rule checks JSON",json.dumps(case["benchmark_metadata"].get("rule_checks",[]),ensure_ascii=False));save=st.form_submit_button("Save changes in draft")
                        if save:
                            try:
                                metadata={"expected_behavior":new_expected,"difficulty":new_diff,"tags":[x.strip() for x in new_tags.split(",") if x.strip()],"rule_checks":json.loads(new_rules)}
                                golden_datasets.update_example(version_id,case["id"],input_text=new_prompt,reference_label=json.loads(new_reference) if new_reference.strip() else None,evidence=case["evidence"],explanation=new_expected or case["explanation"],provenance_type=case["provenance_type"],provenance_details=case["provenance_details"],actor=actor,reviewer_approved_by=case["reviewer_approved_by"] or "",benchmark_metadata=metadata)
                                st.success("Draft case updated.");st.rerun()
                            except (ValueError,json.JSONDecodeError) as exc:st.error(f"Could not update case: {exc}")
                    if st.button("Remove selected draft case",key="remove_benchmark_case"):
                        golden_datasets.remove_example(version_id,case["id"],actor);st.success("Case removed from this draft only.");st.rerun()
                if st.button("Approve and freeze this benchmark version",key="approve_benchmark_version"):
                    try:status=golden_datasets.approve_version(version_id,actor);st.success(f"Immutable version approved with status `{status}`.");st.rerun()
                    except ValueError as exc:st.error(str(exc))
            if detail["examples"]:
                st.dataframe(pd.DataFrame([{"test_id":x["example_key"],"prompt":x["input_text"],"expected_behaviour":x["benchmark_metadata"].get("expected_behavior"),"difficulty":x["benchmark_metadata"].get("difficulty"),"tags":x["benchmark_metadata"].get("tags"),"reference_answer_available":x["reference_label"] is not None,"provenance":x["provenance_type"]} for x in detail["examples"]]),width="stretch",hide_index=True, alt='Benchmark test cases with prompt, expected behaviour, difficulty and provenance')
                c1,c2=st.columns(2);c1.download_button("Export test cases JSONL",golden_datasets.export_version_jsonl(version_id),f"benchmark_v{detail['version_number']}.jsonl","application/jsonl");c2.download_button("Export test cases CSV",golden_datasets.export_version_csv(version_id),f"benchmark_v{detail['version_number']}.csv","text/csv")
    elif page=="Response Collection":
        dashboard_ui.page_header("Benchmark Response Collection", "Create immutable dataset run snapshots and collect API or manual model responses.", icon=":material/download:")
        approved=rows("SELECT v.id,v.version_number,v.status,d.name,p.category FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id JOIN benchmark_profiles p ON p.version_id=v.id WHERE v.status IN ('approved','approved_demo') ORDER BY d.name,v.version_number DESC")
        with st.form("create_benchmark_run"):
            version=st.selectbox("Approved benchmark version",approved,format_func=lambda v:f"{v['name']} · v{v['version_number']} · {v['status']} · {v['category']}") if approved else None
            providers=["manual_import"]+( ["parallel"] if parallel_key_is_configured() else [] )+( ["openai"] if openai_key_is_configured() else [] )
            provider_id=st.selectbox("Response source",providers,format_func=lambda x:"Parallel AI (web-grounded research; `parallel` model only)" if x=="parallel" else "OpenAI Responses API" if x=="openai" else "Manual response import")
            model=st.text_input("Model identifier", "parallel" if provider_id=="parallel" else "vendor/model-version")
            prompts=benchmarking.prompt_history();prompt_version=st.selectbox("Prompt version (optional)",[None]+prompts,format_func=lambda p:"No saved prompt instructions" if p is None else f"{p['prompt_name']} v{p['version']}")
            model_version=st.text_input("Model version / release label (optional)");start=st.form_submit_button("Create run with exact dataset snapshot",disabled=not approved)
            if start:
                try:rid=benchmarking.create_run(version["id"],provider_id,model.strip(),actor,prompt_version_id=prompt_version["id"] if prompt_version else None,model_version=model_version);st.success(f"Benchmark run #{rid} created with {len(benchmarking.run_cases(rid))} fixed test case(s).");st.rerun()
                except ValueError as exc:st.error(str(exc))
        run=selected_benchmark_run()
        if run:
            detail=benchmarking.run_report(run["id"]);summary=detail["summary"]
            st.caption(
                f"Run **#{run['id']}** · Dataset: **{run['dataset_name']} v{run['version_number']}** · "
                f"Model: **{run['provider_id']} / {run['requested_model']}** · "
                f"Prompt version: **{run['prompt_version_id'] or 'None (raw prompt)'}**"
            )
            dashboard_ui.kpi_grid(
                [
                    {"label": "Cases", "value": summary["test_case_count"], "format": "%,d", "icon": ":material/list:"},
                    {"label": "Responses", "value": summary["completed"], "format": "%,d", "icon": ":material/check_circle:"},
                    {"label": "Execution failures", "value": summary["failed"], "format": "%,d", "icon": ":material/error:"},
                    {"label": "Missing", "value": summary["missing"], "format": "%,d", "icon": ":material/pending:"},
                ],
                columns=4,
                min_column_width=175,
            )
            for warning in detail["warnings"]:st.info(warning)
            if run["provider_id"] in {"parallel","openai"}:
                provider_label="Parallel" if run["provider_id"]=="parallel" else "OpenAI"
                st.warning(f"Running the batch can make up to {len(detail['cases'])} {provider_label} API requests and may incur account usage. Only use the explicit run button when you intend to send these prompts.")
                if run["provider_id"]=="parallel":st.caption("After collection, use Evaluation → Automated Evaluation for the existing claim-verification workflow. Linked findings appear in benchmark reports and comparisons.")
                if st.button("Run queued cases / retry failed cases",key=f"execute_benchmark_{run['id']}"):
                    bar=st.progress(0)
                    try:out=benchmarking.execute_run(run["id"],progress=lambda i,n:bar.progress(i/n));st.json(out);st.rerun()
                    except ValueError as exc:st.error(str(exc))
            elif run["provider_id"]=="manual_import":
                cases=benchmarking.run_cases(run["id"]);pending=[x for x in cases if not benchmarking._latest_response(x["id"]) or benchmarking._latest_response(x["id"])["status"]!="completed"]
                if pending:
                    with st.form(f"manual_response_{run['id']}"):
                        case=st.selectbox("Test case to import",pending,format_func=lambda x:f"{x['example_key']} · {x['input_text'][:90]}");provider_name=st.text_input("Actual provider/system name");model_name=st.text_input("Model name",run["requested_model"]);model_ver=st.text_input("Model version (optional)");answer=st.text_area("Paste the exact generated response",height=180);meta=st.text_area("Available metadata JSON (optional)","{}");save=st.form_submit_button("Import response; label source as manual")
                        if save:
                            try:benchmarking.import_manual_response(case["id"],provider_name=provider_name,model=model_name,response=answer,model_version=model_ver,metadata=json.loads(meta));st.success("Manual response imported.");st.rerun()
                            except (ValueError,json.JSONDecodeError) as exc:st.error(f"Could not import response: {exc}")
            cases=benchmarking.run_cases(run["id"])
            if cases:
                case=st.selectbox("Review case",cases,format_func=lambda x:f"{x['example_key']} · {x['input_text'][:80]}",key="benchmark_case_review");response=benchmarking._latest_response(case["id"])
                st.markdown("**Exact benchmark prompt**");st.write(case["input_text"])
                if response and response["status"]=="failed":
                    st.error(f"Request failed · {response['error_type']}: {response['error_message']}")
                    if run["provider_id"] in {"parallel","openai"} and st.button("Retry this failed test case",key=f"retry_{case['id']}"):
                        try:benchmarking.retry_failed_case(case["id"]);st.success("Retry recorded as a new attempt.");st.rerun()
                        except ValueError as exc:st.error(str(exc))
                elif response:
                    st.markdown(f"**{response['provider_name']} · {response['model_name']} · {response['status']}** · {'Manual import' if response['imported'] else 'API response'} · request ID `{response['request_id'] or 'not supplied'}`")
                    st.write(response["response_text"])
                    if response["citations"]:
                        with st.expander("Provider citations"):
                            for citation in response["citations"]:st.markdown(f"- [{citation.get('title',citation.get('url'))}]({citation.get('url')})")
                    if case["metadata"].get("rule_checks"):
                        if st.button("Run deterministic checks",key=f"rule_eval_{response['id']}"):
                            try:st.json(benchmarking.rule_evaluate(case["id"],response["id"],actor));st.rerun()
                            except ValueError as exc:st.error(str(exc))
                    with st.expander("Human evaluation · saved separately from automated findings"):
                        st.caption("Scale: 1 seriously deficient, 2 notable issues, 3 adequate, 4 strong, 5 meets the criterion very well. Add evidence for every rating.")
                        with st.form(f"benchmark_human_eval_{response['id']}"):
                            scores={};evidence={}
                            for dim in evaluation.DIMENSIONS:
                                cscore,cevidence=st.columns([1,2]);scores[dim]=cscore.select_slider(benchmarking.DIMENSION_LABELS[dim],[1,2,3,4,5],value=3,key=f"bench_score_{response['id']}_{dim}");evidence[dim]=cevidence.text_input(f"Evidence · {benchmarking.DIMENSION_LABELS[dim]}",key=f"bench_evidence_{response['id']}_{dim}")
                            just=st.text_area("Overall evaluation justification");failure=st.multiselect("Observed failure categories",benchmarking.FAILURE_CATEGORIES);save_eval=st.form_submit_button("Save human evaluation")
                            if save_eval:
                                try:evaluation.save(case["input_text"],response["response_text"],scores,just,actor,response["parallel_response_id"],evidence,case["id"],failure);st.success("Human evaluation saved.");st.rerun()
                                except ValueError as exc:st.error(str(exc))
                    evs=benchmarking.response_evaluations(case["id"],response["id"])
                    st.markdown("#### Saved evaluation evidence")
                    if evs["human"]:st.dataframe(pd.DataFrame([{**x,"scores":json.dumps(x["scores"]),"evidence":json.dumps(x["evidence"])} for x in evs["human"]]),width="stretch",hide_index=True, alt='Saved human evaluation evidence and result records')
                    if evs["automated"]:st.info("Linked Phase 2 automated evaluations are present and remain provider-assisted, not ground truth.");st.dataframe(pd.DataFrame([{ "id":x["id"],"method":x["method_version"],"status":x["status"],"metrics":json.dumps(x["metrics"]),"criteria":json.dumps(x["criteria"])} for x in evs["automated"]]),width="stretch",hide_index=True, alt='Saved human evaluation evidence and result records')
                    if evs["rule_based"]:st.dataframe(pd.DataFrame([{ "created_by":x["created_by"],"summary":json.dumps(x["summary"]),"checks":json.dumps(x["results"])} for x in evs["rule_based"]]),width="stretch",hide_index=True, alt='Saved human evaluation evidence and result records')
                else:st.info("No response has been saved for this case yet.")
    elif page=="Model Comparison":
        dashboard_ui.page_header("Model Comparison Workbench", "Compare evaluated benchmark runs side by side while keeping human, automated, and deterministic methods separate.", icon=":material/bar_chart:")
        available=benchmarking.runs()
        if len(available)>=2:
            selected=st.multiselect("Choose two or more runs",available,format_func=lambda r:f"#{r['id']} · {r['dataset_name']} v{r['version_number']} · {r['requested_model']} · prompt {r['prompt_version_id'] or 'none'}")
            method=st.selectbox("Evaluation method (kept separate)",["human","automated","rule_based"],format_func=lambda x:{"human":"Human ratings (1–5)","automated":"Phase 2 provider-assisted evaluation (1–5)","rule_based":"Deterministic rule checks (pass rate)"}[x])
            if len(selected)>=2:
                comparison=benchmarking.compare_runs([x["id"] for x in selected],method)
                same_dataset = comparison.get("comparable_dataset", False)
                same_prompt = len({x["prompt_version_id"] for x in selected}) == 1
                badge_text = "Comparable dataset & prompt" if (same_dataset and same_prompt) else ("Same dataset · different prompts" if same_dataset else "Different datasets — descriptive only")
                dashboard_ui.status_badge("pass" if (same_dataset and same_prompt) else "inconclusive", label=badge_text)
                dashboard_ui.kpi_grid(
                    [
                        {"label": "Runs selected", "value": len(selected), "format": "%,d", "icon": ":material/compare:"},
                        {"label": "Evaluation method", "value": method.replace("_", " ").title(), "icon": ":material/analytics:"},
                        {"label": "Dataset comparability", "value": "Matched" if same_dataset else "Mismatched", "icon": ":material/dataset:"},
                        {"label": "Prompt version lock", "value": "Matched" if same_prompt else "Varied", "icon": ":material/description:"},
                    ],
                    columns=4,
                    min_column_width=165,
                )
                for warning in comparison["warnings"]:st.warning(warning)
                dashboard_ui.data_table([{ "run_id":x["run"]["id"],"model":x["run"]["requested_model"],"provider":x["run"]["provider_id"],"dataset_version":f"{x['run']['dataset_name']} v{x['run']['version_number']}","prompt_version":x["run"]["prompt_version_id"] or "none","evaluated_cases":x["evaluated_cases"],"test_cases":x["test_cases"],"coverage":x["coverage"],"execution_failures":len(x["failures"])} for x in comparison["runs"]], alt='Benchmark run comparison results by model and case', column_config={"coverage": st.column_config.NumberColumn("Coverage", format="%.0%")})
                table=[]
                for run in comparison["runs"]:
                    for criterion,value in run["criterion_scores"].items():table.append({"run":run["run"]["id"],"model":run["run"]["requested_model"],"criterion":benchmarking.DIMENSION_LABELS.get(criterion,criterion),"mean":value["mean"],"n cases":value["n"]})
                if table:
                    for item in table:item["model"]+=f" · run #{item['run']}"
                    dashboard_ui.section_header("Criterion means (actual evaluated cases only)", icon=":material/bar_chart:")
                    dashboard_ui.data_table(table, alt='Benchmark run comparison results by model and case', column_config={"mean": st.column_config.NumberColumn("Mean", format="%.2f"), "n cases": st.column_config.NumberColumn("Cases", format="%,d")})
                    pivoted=pd.DataFrame(table).pivot(index="criterion",columns="model",values="mean").reset_index()
                    dashboard_ui.dashboard_grouped_bar_chart(pivoted, "criterion", "Mean paired evaluation scores by criterion and selected model", value_max=5 if method!="rule_based" else 1)
                if comparison["category_summary"]:st.markdown("#### Category-wise results");st.json(comparison["category_summary"])
                dashboard_ui.section_header("Case-level response score coverage", icon=":material/table_chart:")
                dashboard_ui.data_table([{ "test_id":x["test_id"],"category":x["category"],"scores_by_run":json.dumps(x["scores_by_run"])} for x in comparison["test_cases"]], alt='Case-level score coverage for the selected benchmark runs')
        else:dashboard_ui.empty_state("Create at least two benchmark runs before comparing them.", icon=":material/bar_chart:")
    elif page=="Prompt Benchmarking":
        dashboard_ui.page_header("Prompt Version Benchmarking", "Save immutable prompt instructions linked optionally to approved benchmark versions.", icon=":material/description:")
        approved=rows("SELECT v.id,v.version_number,d.name FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id WHERE v.status IN ('approved','approved_demo') ORDER BY d.name,v.version_number DESC")
        with st.form("save_benchmark_prompt"):
            pname=st.text_input("Prompt family name");pdesc=st.text_input("Version description");instructions=st.text_area("Prompt instructions (use `{prompt}` to insert the exact case; expected behavior is never sent to the model)");scope=st.selectbox("Associated dataset version (optional)",[None]+approved,format_func=lambda x:"No fixed dataset" if x is None else f"{x['name']} v{x['version_number']}");save_prompt=st.form_submit_button("Save immutable prompt version")
            if save_prompt:
                try:pid=benchmarking.create_prompt_version(pname,pdesc,instructions,actor,scope["id"] if scope else None);st.success(f"Saved prompt version #{pid}; prior versions remain intact.");st.rerun()
                except ValueError as exc:st.error(str(exc))
        history=benchmarking.prompt_history()
        if history:st.dataframe(pd.DataFrame(history),width="stretch",hide_index=True, alt='Saved prompt-version benchmark scores')
        st.caption("To compare versions, create one benchmark run per prompt version using the same dataset version and model, then compare the actual saved human or automated evaluations.")
    elif page=="Regression Testing":
        dashboard_ui.page_header("Benchmark Regression Testing", "Compare compatible baseline and newer benchmark runs case by case.", icon=":material/compare_arrows:")
        available=benchmarking.runs()
        if len(available)>=2:
            left,right=st.columns(2, gap="small");base=left.selectbox("Baseline run",available,format_func=lambda r:f"#{r['id']} · {r['requested_model']} · {r['dataset_name']} v{r['version_number']}",key="regression_base");new=right.selectbox("New run",available,format_func=lambda r:f"#{r['id']} · {r['requested_model']} · {r['dataset_name']} v{r['version_number']}",key="regression_new");method=st.selectbox("Compare method",["human","automated","rule_based"],key="regression_method")
            if base["id"]!=new["id"]:
                rc1, rc2 = st.columns(2, gap="small")
                rc1.info(f"**Baseline #{base['id']}:** `{base['provider_id']} / {base['requested_model']}` · `{base['dataset_name']} v{base['version_number']}` · Prompt `{base['prompt_version_id'] or 'none'}`")
                rc2.info(f"**Candidate #{new['id']}:** `{new['provider_id']} / {new['requested_model']}` · `{new['dataset_name']} v{new['version_number']}` · Prompt `{new['prompt_version_id'] or 'none'}`")
                result=benchmarking.regression_report(base["id"],new["id"],method)
                dashboard_ui.status_badge(result["classification"], label=f"Regression: {result['classification']}")
                for warning in result["warnings"]:st.warning(warning)
                dashboard_ui.kpi_grid(
                    [
                        {"label": "Regression result", "value": result["classification"], "icon": ":material/compare_arrows:"},
                        {"label": "Matched test cases", "value": result.get("matched_test_case_count", 0), "format": "%,d", "icon": ":material/check:"},
                        {"label": "Newly failing cases", "value": len(result.get("newly_failing_test_ids", [])), "format": "%,d", "icon": ":material/warning:"},
                    ],
                    columns=3,
                    min_column_width=180,
                )
                if result["items"]:
                    dashboard_ui.data_table(result["items"], alt='Paired benchmark regression results and test cases', column_config={"baseline": st.column_config.NumberColumn("Baseline", format="%.2f"), "new": st.column_config.NumberColumn("New", format="%.2f"), "delta": st.column_config.NumberColumn("Delta", format="%+.2f"), "matched_n": st.column_config.NumberColumn("Matched", format="%,d")})
                if result.get("case_results"):
                    with st.expander("Case matching and unknown cases"):
                        dashboard_ui.data_table(result["case_results"], alt='Paired benchmark regression results and test cases')
                st.write("Newly failing test IDs:",result.get("newly_failing_test_ids",[]))
                st.caption("Case failure threshold for 1–5 scores is <=2; it is a review signal, not a statistical test. Changes are not claimed statistically significant.")
            else:st.info("Choose two different runs.")
        else:dashboard_ui.empty_state("Two saved runs are required for regression analysis.", icon=":material/compare_arrows:")
    elif page=="RAG Evaluation":
        dashboard_ui.page_header("RAG Retrieval and Generation Evaluation", "Manually provide the retrieved context and generated answer. Retrieval quality and answer quality are scored separately; no vector database or retrieval is simulated.", icon=":material/troubleshoot:")
        datasets_for_rag=rows("SELECT v.id,v.version_number,d.name FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id ORDER BY d.name,v.version_number DESC")
        rag_cases=[]
        for run_item in benchmarking.runs():
            for case_item in benchmarking.run_cases(run_item["id"]):rag_cases.append({"id":case_item["id"],"run_id":run_item["id"],"dataset_name":run_item["dataset_name"],"version_number":run_item["version_number"] ,"test_id":case_item["example_key"]})
        with st.form("rag_review_form"):
            query=st.text_area("User query");docs=st.text_area("Retrieved document references JSON",'[{"doc_id":"doc-1","title":"Source title","uri":"https://example.invalid/source"}]');context=st.text_area("Retrieved context",height=160);answer=st.text_area("Generated answer",height=140);reference=st.text_area("Reference answer (optional)");evidence=st.text_area("Expected evidence / relevant passages");version=st.selectbox("Dataset version (optional)",[None]+datasets_for_rag,format_func=lambda x:"Unlinked/manual review" if x is None else f"{x['name']} v{x['version_number']}");linked_case=st.selectbox("Benchmark case link (optional)",[None]+rag_cases,format_func=lambda x:"No benchmark case" if x is None else f"Run #{x['run_id']} · {x['dataset_name']} v{x['version_number']} · {x['test_id']}");scores={}
            st.markdown("#### Retrieval criteria (1 weak, 5 strong)")
            for dim in rag_evaluation.RETRIEVAL_DIMENSIONS:scores[dim]=st.select_slider(dim.replace("_"," ").title(),[1,2,3,4,5],value=3,key="rag_"+dim)
            st.markdown("#### Generated answer criteria (higher is better except unsupported-claims risk)")
            for dim in rag_evaluation.GENERATION_DIMENSIONS:scores[dim]=st.select_slider(dim.replace("_"," ").title()+(" · 1 none observed, 5 many/material unsupported claims" if dim=="unsupported_claims" else ""),[1,2,3,4,5],value=3,key="rag_"+dim)
            unsupported=st.text_area("Unsupported claims, one per line");just=st.text_area("Reviewer justification");review=st.form_submit_button("Save RAG review")
            if review:
                try:rid=rag_evaluation.save_review(query,context,answer,reference if reference.strip() else None,evidence,json.loads(docs),scores,just,actor,version["id"] if version else None,linked_case["id"] if linked_case else None,[x.strip() for x in unsupported.splitlines() if x.strip()]);st.success(f"Saved RAG review #{rid}.");st.rerun()
                except (ValueError,json.JSONDecodeError) as exc:st.error(f"Could not save RAG review: {exc}")
        rag_sum=rag_evaluation.summary()
        rcol, gcol = st.columns(2, gap="medium")
        with rcol:
            dashboard_ui.section_header("Retrieval metrics (separate)", icon=":material/manage_search:")
            ret_rows=[{"criterion": k.replace("_", " ").title(), "mean": round(v["mean"], 2) if v["mean"] is not None else None, "n": v["n"]} for k, v in rag_sum["retrieval"].items()]
            scored_ret=[x for x in ret_rows if x["mean"] is not None]
            if scored_ret:
                dashboard_ui.dashboard_bar_chart(scored_ret, "criterion", "mean", "Mean RAG retrieval ratings", horizontal=True, integer_axis=False, value_max=5, value_label="Mean rating")
            else:
                dashboard_ui.empty_state("No RAG retrieval ratings saved yet.", icon=":material/manage_search:")
            dashboard_ui.data_table(ret_rows, alt='RAG retrieval relevance, precision and recall scores', column_config={"mean": st.column_config.NumberColumn("Mean (1–5)", format="%.2f"), "n": st.column_config.NumberColumn("Reviews", format="%,d")})
        with gcol:
            dashboard_ui.section_header("Generation metrics (separate)", icon=":material/auto_awesome:")
            gen_rows=[{"criterion": k.replace("_", " ").title(), "mean": round(v["mean"], 2) if v["mean"] is not None else None, "n": v["n"]} for k, v in rag_sum["generation"].items()]
            scored_gen=[x for x in gen_rows if x["mean"] is not None]
            if scored_gen:
                dashboard_ui.dashboard_bar_chart(scored_gen, "criterion", "mean", "Mean RAG generation ratings", horizontal=True, integer_axis=False, value_max=5, value_label="Mean rating")
            else:
                dashboard_ui.empty_state("No RAG generation ratings saved yet.", icon=":material/auto_awesome:")
            dashboard_ui.data_table(gen_rows, alt='RAG generation answer relevance, faithfulness and groundedness scores', column_config={"mean": st.column_config.NumberColumn("Mean (1–5)", format="%.2f"), "n": st.column_config.NumberColumn("Reviews", format="%,d")})
        history=rag_evaluation.history()
        if history:
            dashboard_ui.data_table([{**x,"retrieved_documents":json.dumps(x["retrieved_documents"]),"retrieval_scores":json.dumps(x["retrieval_scores"]),"generation_scores":json.dumps(x["generation_scores"]),"unsupported_claims":json.dumps(x["unsupported_claims"])} for x in history], alt='RAG retrieval relevance, precision and recall scores')
            c1,c2=st.columns(2, gap="small");c1.download_button("Export RAG reviews JSONL",rag_evaluation.export_jsonl(),"rag_reviews.jsonl","application/jsonl");c2.download_button("Export RAG reviews CSV",rag_evaluation.export_csv(),"rag_reviews.csv","text/csv")
    elif page=="Benchmark Reports":
        dashboard_ui.page_header("Traceable Benchmark Reports", "Inspect run-level case outputs, linked human/automated/rule findings, and JSONL/CSV exports.", icon=":material/summarize:")
        run=selected_benchmark_run()
        if run:
            report=benchmarking.run_report(run["id"])
            st.caption(
                f"Run **#{run['id']}** · Dataset: **{report['run']['dataset_name']} v{report['run']['version_number']}** · "
                f"Model: **{report['run']['provider_id']} / {report['run']['requested_model']}** · "
                f"Prompt version: **{report['run']['prompt_version_id'] or 'None'}**"
            )
            with st.expander("Run configuration & warnings", expanded=False):
                st.json({"benchmark":report["run"]["dataset_name"],"dataset_version":report["run"]["version_number"],"benchmark_run_id":run["id"],"provider":report["run"]["provider_id"],"model":report["run"]["requested_model"],"prompt_version_id":report["run"]["prompt_version_id"],"evaluation_configuration":report["run"]["configuration"],**report["summary"],"limitations":report["warnings"]})
            comparison_runs=[x for x in benchmarking.runs() if x["id"]!=run["id"]];baseline=st.selectbox("Optional regression baseline",[None]+comparison_runs,format_func=lambda x:"No regression baseline" if x is None else f"Run #{x['id']} · {x['requested_model']} · {x['dataset_name']} v{x['version_number']}");report_method=st.selectbox("Report regression evaluation method",["human","automated","rule_based"],key="benchmark_report_method")
            if baseline:st.markdown("#### Baseline regression findings");st.json(benchmarking.regression_report(baseline["id"],run["id"],report_method))
            rows_view=[]
            for item in report["cases"]:
                response=item["response"] or {};rows_view.append({"test_id":item["case"]["example_key"],"prompt":item["case"]["input_text"],"status":response.get("status","missing"),"provider":response.get("provider_name"),"model":response.get("model_name"),"request_id":response.get("request_id"),"response":response.get("response_text"),"human_reviews":len(item["evaluations"]["human"]),"automated_reviews":len(item["evaluations"]["automated"]),"rule_reviews":len(item["evaluations"]["rule_based"]),"error":response.get("error_message")})
            st.dataframe(pd.DataFrame(rows_view),width="stretch",hide_index=True, alt='Evidence-based regression findings for the selected baseline')
            c1,c2=st.columns(2);c1.download_button("Download report JSONL",benchmarking.export_jsonl(run["id"],baseline_id=baseline["id"] if baseline else None,method=report_method),f"benchmark_run_{run['id']}.jsonl","application/jsonl");c2.download_button("Download report CSV",benchmarking.export_csv(run["id"],baseline_id=baseline["id"] if baseline else None,method=report_method),f"benchmark_run_{run['id']}.csv","text/csv")
    elif page=="Benchmark Failure Analysis":
        dashboard_ui.page_header("Benchmark Failure Analysis", "Filter saved execution failures and evaluated low-score review signals.", icon=":material/bug_report:")
        events=benchmarking.failure_events()
        if events:
            def opts(key):return ["All"]+sorted({str(x.get(key) or "Unspecified") for x in events})
            f1,f2,f3=st.columns(3, gap="small");provider=f1.selectbox("Provider",opts("provider"));model=f2.selectbox("Model",opts("model"));category=f3.selectbox("Dataset category",opts("dataset_category"));f4,f5=st.columns(2, gap="small");promptv=f4.selectbox("Prompt version",opts("prompt_version"));method=f5.selectbox("Finding method",opts("method"))
            filtered=[x for x in events if all(value=="All" or str(x.get(key) or "Unspecified")==value for key,value in (("provider",provider),("model",model),("dataset_category",category),("prompt_version",promptv),("method",method)))]
            dashboard_ui.kpi_grid(
                [
                    {"label": "Saved failure records", "value": len(filtered), "format": "%,d", "icon": ":material/bug_report:"},
                    {"label": "Execution failures", "value": sum(x.get("method") == "execution_error" for x in filtered), "format": "%,d", "icon": ":material/error:"},
                    {"label": "Human-confirmed", "value": sum(x["confirmed_by_human"] for x in filtered), "format": "%,d", "icon": ":material/verified:"},
                ],
                columns=3,
                min_column_width=175,
            )
            cat_counts={}
            for ev in filtered:
                cname=str(ev.get("category") or ev.get("failure_category") or ev.get("method") or "Unspecified")
                cat_counts[cname]=cat_counts.get(cname,0)+1
            if cat_counts:
                dashboard_ui.dashboard_bar_chart([{"category": k, "records": v} for k, v in sorted(cat_counts.items(), key=lambda x: -x[1])], "category", "records", "Filtered benchmark failure records by category", horizontal=True, value_label="Failures")
            dashboard_ui.data_table(filtered, alt='Saved benchmark failure events and review signals')
            st.download_button("Download failure analysis JSONL","\n".join(json.dumps(x,ensure_ascii=False) for x in filtered),"benchmark_failures.jsonl","application/jsonl")
        else:dashboard_ui.empty_state("No saved benchmark failures or evaluated low-score findings exist yet.", icon=":material/bug_report:")
    elif page=="Operations Dashboard":
        dashboard_ui.page_header(
            "AI Training Operations Dashboard",
            "Live counts and evaluation metrics from saved AITEL records. Agreement and accuracy remain descriptive when sample sizes are small.",
            icon=":material/monitoring:",
        )
        summary=operations_dashboard.summary(); ops=summary["annotation_operations"]; qc=summary["quality_control"]; ev=summary["evaluators"]; gd=summary["golden_datasets"]
        dashboard_ui.kpi_grid(
            [
                {"label": "Total quality examples", "value": ops["total_examples"], "format": "%,d", "icon": ":material/article:"},
                {"label": "Completed annotations", "value": ops["completed_quality_annotations"], "format": "%,d", "icon": ":material/task_alt:"},
                {"label": "Pending legacy tasks", "value": ops["pending_legacy_tasks"], "format": "%,d", "icon": ":material/pending:"},
                {"label": "Flagged examples", "value": ops["flagged_examples"], "format": "%,d", "icon": ":material/flag:"},
                {"label": "Corrected annotation versions", "value": ops["corrected_annotation_versions"], "format": "%,d", "icon": ":material/edit:"},
                {"label": "Adjudicated examples", "value": ops["adjudications"], "format": "%,d", "icon": ":material/gavel:"},
                {"label": "Unresolved disagreements", "value": ops["unresolved_disagreements"], "format": "%,d", "icon": ":material/report_problem:"},
            ],
            columns=4,
            min_column_width=165,
        )
        dashboard_ui.section_header("Evaluator quality and activity", "Identity values are self-reported labels, not authenticated accounts. Activity counts are not a quality ranking.", icon=":material/badge:")
        dashboard_ui.data_table(ev["activity"], alt='Evaluator activity and quality measures from saved records', empty_message='No evaluator activity recorded yet.')
        ac=ev["exact_interannotator_agreement"]; rc=ev["production_reference_accuracy"]
        dashboard_ui.kpi_grid(
            [
                {"label": "Production gold accuracy", "value": f"{rc['accuracy']:.1%}" if rc["accuracy"] is not None else "Not available", "delta": f"{rc['correct']}/{rc['n']} decisions" if rc["n"] else None, "delta_color": "off", "icon": ":material/verified:"},
                {"label": "Exact reviewer agreement", "value": f"{ac['rate']:.1%}" if ac["rate"] is not None else "Not available", "delta": f"n={ac['n']}", "delta_color": "off", "icon": ":material/compare:"},
                {"label": "Cohen's kappa", "value": f"{ac['kappa']:.3f}" if ac["kappa"] is not None else "Not available", "icon": ":material/analytics:"},
            ],
            columns=3,
            min_column_width=165,
        )
        if rc["warning"]: st.info(rc["warning"])
        dashboard_ui.section_header("Calibration exercises", icon=":material/tune:")
        cal=ev["calibration_attempts"]
        dashboard_ui.kpi_grid(
            [
                {"label": "All attempts", "value": cal["total"], "format": "%,d", "icon": ":material/tune:"},
                {"label": "Submitted", "value": cal["submitted"], "format": "%,d", "icon": ":material/outbox:"},
                {"label": "Production attempts", "value": cal["production_submitted"], "format": "%,d", "icon": ":material/verified:"},
                {"label": "Demo-only attempts", "value": cal["demo_submitted"], "format": "%,d", "icon": ":material/science:"},
            ],
            columns=4,
            min_column_width=165,
        )
        dashboard_ui.section_header("Golden data and provenance", icon=":material/dataset:")
        dashboard_ui.kpi_grid(
            [
                {"label": "Datasets", "value": gd["total"], "format": "%,d", "icon": ":material/dataset:"},
                {"label": "Production approved", "value": gd["approved_production"], "format": "%,d", "icon": ":material/verified:"},
                {"label": "Demo approved", "value": gd["approved_demo"], "format": "%,d", "icon": ":material/science:"},
            ],
            columns=3,
            min_column_width=165,
        )
        dashboard_ui.data_table([{"provenance":k,"examples":v} for k,v in gd["examples_by_provenance"].items()], alt='Golden Dataset example counts by provenance', column_config={"examples": st.column_config.NumberColumn("Examples", format="%,d")}, empty_message='No non-archived Golden Dataset examples yet.')
        dashboard_ui.section_header("Quality control", icon=":material/flag:")
        qc1, qc2 = st.columns(2, gap="medium")
        with qc1:
            st.markdown("**Active flags by status**")
            dashboard_ui.data_table(list(qc["by_status"].items()), alt='Quality flags by status and date', empty_message='No active quality flags.')
            dashboard_ui.kpi_grid([{"label": "Automated evaluation failures", "value": qc["automated_evaluation_failures"], "format": "%,d", "icon": ":material/error:"}], columns=1, min_column_width=180)
        with qc2:
            st.markdown("**Flag trend (30 days)**")
            dashboard_ui.dashboard_trend_chart(qc["flag_trends_30d"], 'Quality-control flags recorded by day and workflow status', series_field="status", value_field="count", min_points=1, empty_message="No quality flags recorded in the last 30 days.")
        dashboard_ui.section_header("Observed error categories", icon=":material/troubleshoot:")
        dashboard_ui.data_table([{"category": k, "events": v} for k, v in summary["errors"]["by_category"].items()], alt='Observed error events grouped by category', column_config={"events": st.column_config.NumberColumn("Events", format="%,d")}, empty_message='No error events recorded yet.')
    elif page=="Evaluator Performance":
        dashboard_ui.page_header("Evaluator Performance & Coaching", "Profiles are evaluator name labels for attribution, not user accounts. Metrics use saved activity and traceable reference decisions.", icon=":material/badge:")
        people=training_ops.discover_evaluators()
        with st.form("register_evaluator"):
            name=st.text_input("Evaluator identity label",actor); kind=st.selectbox("Label type",["named_label","demo_label"]); add=st.form_submit_button("Register label")
            if add:
                try: training_ops.register_evaluator(name,kind); st.success("Evaluator label registered."); st.rerun()
                except ValueError as exc: st.error(str(exc))
        people=training_ops.evaluator_list()
        if people:
            st.dataframe(pd.DataFrame(training_ops.performance_summary()),width="stretch",hide_index=True, alt='Evaluator performance measures and coaching signals')
            selection=st.selectbox("Evaluator",people,format_func=lambda p:f"{p['display_name']} · {p['identity_type']}",key="performance_evaluator")
            report=training_ops.performance_report(selection["id"]); st.markdown("#### Individual report")
            left,right=st.columns(2); left.json(report["productivity"]); right.json(report["quality"])
            if report["warnings"]:
                for warning in report["warnings"]: st.info(warning)
            st.markdown("#### Assign existing work")
            assignable={"quality_example":"Phase 3 quality example","legacy_task":"Legacy annotation task","parallel_response":"Saved Parallel response","video_task":"Video task","support_case":"Synthetic support case"}
            t=st.selectbox("Work type",list(assignable),format_func=lambda k:assignable[k]); target_rows=[]
            queries={"quality_example":"SELECT id,task_type AS label FROM quality_examples ORDER BY id DESC LIMIT 300","legacy_task":"SELECT id,task_type AS label FROM tasks ORDER BY id DESC LIMIT 300","parallel_response":"SELECT id,provider||' · '||model AS label FROM parallel_responses WHERE status='completed' ORDER BY id DESC LIMIT 300","video_task":"SELECT id,description AS label FROM video_tasks ORDER BY id DESC LIMIT 300","support_case":"SELECT id,task_type AS label FROM quality_examples WHERE is_demo=1 AND task_type='Response quality classification' ORDER BY id DESC LIMIT 300"}
            target_rows=rows(queries[t]);
            if target_rows:
                target=st.selectbox("Record",target_rows,format_func=lambda r:f"#{r['id']} · {r['label']}")
                if st.button("Assign work",key="assign_existing_work"):
                    try: training_ops.assign(selection["display_name"],t,target["id"],actor); st.success("Assignment saved."); st.rerun()
                    except ValueError as exc: st.error(str(exc))
            else: st.caption("No records of this type are available yet.")
            st.markdown("#### Feedback and assignments")
            with st.form("evaluator_feedback"):
                ftype=st.selectbox("Feedback type",["strength","coaching","correction_request","general"]); fmsg=st.text_area("Feedback tied to observed work"); fsubmit=st.form_submit_button("Save feedback")
                if fsubmit:
                    try: training_ops.add_feedback(selection["display_name"],fmsg,actor,ftype); st.success("Feedback saved."); st.rerun()
                    except ValueError as exc: st.error(str(exc))
            assignments=training_ops.assignments(selection["id"])
            if assignments: st.dataframe(pd.DataFrame(assignments),width="stretch",hide_index=True, alt='Evaluator feedback and assigned work records')
            fb=training_ops.feedback_history(selection["id"])
            if fb: st.dataframe(pd.DataFrame(fb),width="stretch",hide_index=True, alt='Evaluator feedback and assigned work records')
            st.download_button("Download evaluator report JSON",json.dumps(report,ensure_ascii=False,indent=2),f"evaluator_{selection['id']}_report.json","application/json")
        else: st.info("No evaluator records are available yet.")
    elif page=="Golden Datasets":
        dashboard_ui.page_header("Golden Dataset Registry", "Curate evidence-backed reference datasets and immutable approved versions.", icon=":material/dataset:")
        st.warning("Reference labels are visible on this curator screen. Calibration hides them from the active evaluator workflow; this local app has no per-user authentication or access control.")
        with st.form("create_golden_dataset"):
            dname=st.text_input("Dataset name"); dcat=st.selectbox("Category",golden_datasets.CATEGORIES); ddesc=st.text_area("Purpose and scope"); guide=st.text_area("Guidelines"); schema=st.text_area("Label schema JSON", "{}")
            create=st.form_submit_button("Create dataset and version 1")
            if create:
                try: did=golden_datasets.create_dataset(dname,dcat,ddesc,actor,guideline_text=guide,label_schema=json.loads(schema)); st.success(f"Created dataset #{did}."); st.rerun()
                except (ValueError,json.JSONDecodeError) as exc: st.error(f"Could not create dataset: {exc}")
        if st.button("Import synthetic demo portfolio",key="import_demo_portfolio"):
            try: st.json(golden_datasets.import_synthetic_portfolio())
            except ValueError as exc: st.error(str(exc))
        datasets=golden_datasets.list_datasets()
        if datasets:
            selected=st.selectbox("Dataset",datasets,format_func=lambda d:f"{d['name']} · {d['category']} · {d['status']}")
            if selected["current_version_id"]:
                vid=int(selected["current_version_id"]); detail=golden_datasets.version_detail(vid)
                st.caption(f"Version {detail['version_number']} · {detail['status']} · {len(detail['examples'])} examples")
                if detail["status"]=="approved_demo": st.info("Demo-only reference set. It cannot contribute to production accuracy.")
                with st.expander("Add an example to current draft"):
                    with st.form("add_golden_example"):
                        key=st.text_input("Example key"); inp=st.text_area("Input"); label=st.text_area("Reference label JSON"); evidence=st.text_area("Evidence"); explanation=st.text_area("Explanation"); prov=st.selectbox("Provenance",golden_datasets.PROVENANCE); pdetail=st.text_input("Provenance details"); reviewer=st.text_input("Example-level reviewer approval (required for production)")
                        save=st.form_submit_button("Save example")
                        if save:
                            try: golden_datasets.add_example(vid,key,inp,json.loads(label),evidence,explanation,prov,pdetail,actor,reviewer); st.success("Reference example saved."); st.rerun()
                            except (ValueError,json.JSONDecodeError) as exc: st.error(str(exc))
                if detail["status"]=="draft":
                    if st.button("Approve current version",key=f"approve_{vid}"):
                        try: st.success(f"Version status: {golden_datasets.approve_version(vid,actor)}"); st.rerun()
                        except ValueError as exc: st.error(str(exc))
                if st.button("Archive dataset",key=f"archive_{selected['id']}"):
                    golden_datasets.archive_dataset(selected["id"],actor); st.success("Dataset archived; versions and history retained."); st.rerun()
                st.dataframe(pd.DataFrame([{**x,"reference_label":json.dumps(x["reference_label"],ensure_ascii=False)} for x in detail["examples"]]),width="stretch",hide_index=True, alt='Golden Dataset examples with reference labels and provenance')
                j,c=st.columns(2); j.download_button("Export version JSONL",golden_datasets.export_version_jsonl(vid),f"golden_{vid}.jsonl","application/jsonl"); c.download_button("Export version CSV",golden_datasets.export_version_csv(vid),f"golden_{vid}.csv","text/csv")
    elif page=="Quality Control":
        dashboard_ui.page_header("Quality Control Review Queue", "Run deterministic checks, log manual findings, and record audited review actions.", icon=":material/flag:")
        if st.button("Run deterministic quality checks",key="run_qc_checks"):
            st.json(quality_control.run_checks(actor)); st.rerun()
        with st.form("manual_quality_flag"):
            module=st.selectbox("Record type",["legacy_task","quality_example","quality_annotation","human_evaluation","automated_evaluation","video_evaluation","preference","language_review","support_evaluation"]); rid=st.number_input("Record ID",min_value=1,step=1); code=st.text_input("Issue code", "unsupported_annotation"); desc=st.text_area("Reviewer finding"); severity=st.selectbox("Severity",["low","medium","high"]); add=st.form_submit_button("Add manual review flag")
            if add:
                try: quality_control.manual_flag(module,int(rid),code,desc,severity,actor); st.success("Flag saved."); st.rerun()
                except ValueError as exc: st.error(str(exc))
        flags=quality_control.queue()
        if flags:
            flag=st.selectbox("Open review items",flags,format_func=lambda f:f"#{f['id']} · {f['severity']} · {f['code']} · {f['source_module']} #{f['source_record_id']} · {f['status']}")
            detail=quality_control.inspect(flag["id"]); st.markdown(f"**Finding:** {flag['description']}"); st.json(detail["record"]); st.markdown("#### Action history"); st.dataframe(pd.DataFrame(detail["actions"]),width="stretch",hide_index=True, alt='Quality-control actions linked to review flags')
            with st.form("qc_action"):
                action=st.selectbox("Reviewer action",["comment","request_correction","approve_correction","resolve","escalate"]); comment=st.text_area("Reason / evidence"); assign_to=st.text_input("Assign to evaluator label (optional)"); save=st.form_submit_button("Save review action")
                if save:
                    try: quality_control.take_action(flag["id"],actor,action,comment,assign_to or None); st.success("Quality action saved."); st.rerun()
                    except ValueError as exc: st.error(str(exc))
        else: st.success("Review queue is clear. Run checks to refresh deterministic flags.")
    elif page=="Calibration Workbench":
        dashboard_ui.page_header("Blinded Calibration Workbench", "The active response form omits reference labels and supporting evidence. Feedback appears after complete submission.", icon=":material/tune:")
        available=rows("SELECT v.id,v.version_number,v.status,d.name FROM golden_dataset_versions v JOIN golden_datasets d ON d.id=v.dataset_id WHERE v.status IN ('approved','approved_demo') ORDER BY d.name,v.version_number DESC")
        if available:
            chosen=st.selectbox("Approved version",available,format_func=lambda v:f"{v['name']} · v{v['version_number']} · {v['status']}")
            who=st.text_input("Evaluator label",actor,key="calibration_evaluator")
            if st.button("Start calibration",key="start_calibration"):
                try: aid=calibration.start_attempt(who,chosen["id"]); st.session_state["active_calibration_attempt"]=aid; st.rerun()
                except ValueError as exc: st.error(str(exc))
        aid=st.session_state.get("active_calibration_attempt")
        if aid:
            current=calibration.attempt(aid)
            if current and current["status"]=="in_progress":
                st.markdown(f"#### {current['dataset_name']} · version {current['version_number']}"); st.write(current["guideline_text"])
                with st.form(f"calibration_form_{aid}"):
                    answers={}
                    for item in current["examples"]:
                        st.markdown(f"**{item['example_key']}**"); st.write(item["input_text"])
                        answers[item["response_id"]]={"answer":st.text_area("Your label (text or JSON)",key=f"cal_answer_{aid}_{item['response_id']}") ,"notes":st.text_input("Reasoning notes (optional)",key=f"cal_notes_{aid}_{item['response_id']}")}
                    submit=st.form_submit_button("Submit all answers and reveal feedback")
                    if submit:
                        try: st.json(calibration.submit(aid,answers)); st.rerun()
                        except ValueError as exc: st.error(str(exc))
            elif current:
                report=calibration.report(aid,reveal=True); demo=report["version_status"]=="approved_demo"
                st.warning("Demo-only calibration: not production evaluator accuracy." if demo else "Production approved reference version.")
                dashboard_ui.kpi_grid([{"label": "Calibration accuracy", "value": f"{report['score']['accuracy']:.1%}" if report["score"].get("accuracy") is not None else "Not available", "delta": f"{report['score'].get('correct_count')}/{report['score'].get('total_count')} decisions", "delta_color": "off", "icon": ":material/tune:"}], columns=1, min_column_width=200)
                st.dataframe(pd.DataFrame([{k:x.get(k) for k in ("example_key","answer","reference_label","correct","evidence","reference_explanation","provenance_type")} for x in report["examples"]]),width="stretch",hide_index=True, alt='Calibration answers compared with references and evidence after submission')
                if st.button("Review feedback",key=f"review_cal_{aid}"): calibration.attempt(aid,show_feedback=True,record_review=True); st.rerun()
        history=calibration.history()
        if history: st.markdown("#### Recent calibration attempts"); st.dataframe(pd.DataFrame([{**x,"accuracy":x["score"].get("accuracy")} for x in history]),width="stretch",hide_index=True, alt='Saved evaluation history and status')
    elif page=="Dataset Versioning":
        dashboard_ui.page_header("Golden Dataset Version History", "Compare immutable versions, create draft updates, and export version snapshots.", icon=":material/history:")
        datasets=golden_datasets.list_datasets()
        if datasets:
            selected=st.selectbox("Dataset history",datasets,format_func=lambda d:d["name"]); versions=golden_datasets.versions(selected["id"])
            st.dataframe(pd.DataFrame(versions),width="stretch",hide_index=True, alt='Golden Dataset version status and example counts')
            if selected["status"]!="archived":
                with st.form("new_dataset_version"):
                    description=st.text_input("Version description"); change=st.text_area("Change summary"); guide=st.text_area("Updated guidelines (blank keeps current)"); create=st.form_submit_button("Create next draft version")
                    if create:
                        try: golden_datasets.create_version(selected["id"],description,change,guide,actor); st.success("New draft version created; prior version retained."); st.rerun()
                        except ValueError as exc: st.error(str(exc))
            if len(versions)>1:
                left,right=st.columns(2); va=left.selectbox("Compare version A",versions,key="version_a"); vb=right.selectbox("Compare version B",versions,key="version_b")
                if va["id"]!=vb["id"] and st.button("Compare versions"):
                    diff=golden_datasets.compare_versions(va["id"],vb["id"]); st.json(diff)
            export_version=st.selectbox("Export a specific version",versions,format_func=lambda v:f"v{v['version_number']} · {v['status']} · {v['example_count']} examples",key="export_golden_version")
            ex1,ex2=st.columns(2); ex1.download_button("Export selected version JSONL",golden_datasets.export_version_jsonl(export_version["id"]),f"golden_v{export_version['version_number']}.jsonl","application/jsonl"); ex2.download_button("Export selected version CSV",golden_datasets.export_version_csv(export_version["id"]),f"golden_v{export_version['version_number']}.csv","text/csv")
    elif page=="Error Analysis":
        dashboard_ui.page_header("Evidence-based Error Analysis", "Filter evidence-linked error events across modules, datasets, severities, and correction status.", icon=":material/troubleshoot:")
        all_events=error_analysis.collect()
        def options(key): return ["All"]+sorted({x[key] for x in all_events})
        f1,f2,f3=st.columns(3); category=f1.selectbox("Error category",options("error_category")); task=f2.selectbox("Task type",options("task_type")); evaluator=f3.selectbox("Evaluator",options("evaluator"))
        f4,f5,f6=st.columns(3); dataset=f4.selectbox("Dataset",options("dataset")); severity=f5.selectbox("Severity",options("severity")); status=f6.selectbox("Correction status",options("correction_status"))
        report=error_analysis.report(category=category,task_type=task,evaluator=evaluator,dataset=dataset,severity=severity,status=status)
        dashboard_ui.kpi_grid([{"label": "Matching evidence records", "value": report["event_count"], "format": "%,d", "icon": ":material/troubleshoot:"}], columns=1, min_column_width=200)
        dashboard_ui.data_table(report["events"], alt='Evidence-linked error records for the selected filters', empty_message='No matching error records found.')
        st.markdown("#### Grouped counts")
        st.dataframe(pd.DataFrame([{"dimension":dimension,"value":value,"count":count} for dimension,group in (("category",report["by_category"]),("task type",report["by_task_type"]),("evaluator",report["by_evaluator"]),("dataset",report["by_dataset"]),("severity",report["by_severity"]),("correction status",report["by_correction_status"])) for value,count in group.items()]),width="stretch",hide_index=True, alt='Error counts grouped by selected dimensions')
        dl1,dl2=st.columns(2); dl1.download_button("Download filtered JSONL",error_analysis.export_jsonl(category=category,task_type=task,evaluator=evaluator,dataset=dataset,severity=severity,status=status),"error_analysis.jsonl","application/jsonl"); dl2.download_button("Download filtered CSV",error_analysis.export_csv(category=category,task_type=task,evaluator=evaluator,dataset=dataset,severity=severity,status=status),"error_analysis.csv","text/csv")
    elif page=="Training Reports":
        dashboard_ui.page_header("Training Reports and Coaching", "Review saved evaluator activity, calibration progress, and evidence-linked coaching signals.", icon=":material/school:")
        people=training_ops.discover_evaluators()
        if people:
            person=st.selectbox("Evaluator label",people,format_func=lambda x:x["display_name"]); report=training_ops.performance_report(person["id"])
            st.markdown("#### Saved activity by workflow"); st.dataframe(pd.DataFrame([{"workflow":k,"records":v} for k,v in report["productivity"]["by_workflow"].items()]),width="stretch",hide_index=True, alt='Evaluator activity and training report details')
            st.markdown("#### Quality indicators"); st.json(report["quality"])
            for warning in report["warnings"]: st.info(warning)
            st.markdown("#### Feedback history"); st.dataframe(pd.DataFrame(report["quality_feedback"]),width="stretch",hide_index=True, alt='Saved evaluator quality indicators and sample sizes')
            attempts=calibration.history(person["id"]); st.markdown("#### Calibration history (production accuracy excludes demo versions)")
            if attempts:
                attempt_rows=[{**x,"accuracy":x["score"].get("accuracy"),"production_reference":x["version_status"]=="approved"} for x in attempts]
                st.dataframe(pd.DataFrame(attempt_rows),width="stretch",hide_index=True, alt='Saved records and measures for calibration history (production accuracy excludes demo versions)')
                progress=[{"attempt":f"Attempt {x['attempt_number']}","accuracy":round(x["score"].get("accuracy"), 3),"dataset":x["dataset_name"],"version":x["version_number"],"demo_only":x["version_status"]=="approved_demo"} for x in attempts if x["score"].get("accuracy") is not None]
                if progress: dashboard_ui.dashboard_bar_chart(progress, "attempt", "accuracy", 'Calibration accuracy over submitted attempts, with demo versions identified separately', integer_axis=False, value_max=1, value_label="Accuracy")
            else: st.caption("No calibration attempt has been submitted yet.")
            recs=error_analysis.report(evaluator=person["display_name"]); st.markdown("#### Evidence-based coaching signals"); st.dataframe(pd.DataFrame(recs["by_category"].items(),columns=["category","observed events"]),width="stretch",hide_index=True, alt='Saved records and measures for calibration history (production accuracy excludes demo versions)')
            quality=report["quality"]
            strengths=[]; recommendations=[]
            if quality["reference_accuracy"] is not None and quality["reference_total"]>=10 and quality["reference_accuracy"]>=0.85: strengths.append("Strong agreement with verified references in the observed sample.")
            if quality["peer_agreement"] is not None and quality["peer_agreement_n"]>=10 and quality["peer_agreement"]>=0.85: strengths.append("Consistent labels on paired examples in the observed sample.")
            if quality["reference_accuracy"] is None or quality["reference_total"]<10: recommendations.append("Complete more production-reference calibration or adjudicated examples before drawing accuracy conclusions.")
            if quality["correction_rate"] is not None and quality["correction_rate"]>0: recommendations.append("Review corrected examples and feedback to identify recurring guideline boundaries.")
            if recs["event_count"]: recommendations.append("Review the evidence-linked error categories above with the applicable task guidelines.")
            st.markdown("#### Strengths and next practice areas")
            for item in strengths: st.success(item)
            for item in recommendations: st.info(item)
            if not strengths and not recommendations: st.caption("More reviewed work is needed before a practice recommendation can be generated.")
            st.download_button("Download training report JSON",json.dumps({"performance":report,"error_analysis":recs,"calibration":attempts},ensure_ascii=False,indent=2),f"training_report_{person['id']}.json","application/json")
        else: st.info("No evaluator activity is available yet.")
    elif page=="Operations & Audit":
        dashboard_ui.page_header("Operations and Audit Trail", "Filter legacy annotation tasks and inspect recent workspace audit log entries.", icon=":material/receipt_long:")
        f_col1, f_col2 = st.columns(2, gap="small")
        status=f_col1.selectbox("Task status filter",["All","Open","In review","Complete"])
        entity_filter=f_col2.text_input("Filter audit log by entity or action (optional)", placeholder="e.g. language_review, quality_example, adjudicated")
        q="SELECT id,task_type,language,status,annotator,created_at FROM tasks"; args=()
        if status!="All": q+=" WHERE status=?"; args=(status,)
        dashboard_ui.section_header("Legacy annotation tasks", icon=":material/assignment:")
        dashboard_ui.data_table(
            rows(q+" ORDER BY id DESC",args),
            alt='Recent annotation task records',
            column_config={"created_at": st.column_config.DatetimeColumn("Created", format="YYYY-MM-DD HH:mm")},
            empty_message='No matching annotation task records.',
        )
        audit_rows=rows("SELECT * FROM audit_log ORDER BY id DESC LIMIT 100")
        if entity_filter.strip():
            needle=entity_filter.strip().casefold()
            audit_rows=[r for r in audit_rows if needle in str(r.get("entity","")).casefold() or needle in str(r.get("action","")).casefold() or needle in str(r.get("actor","")).casefold()]
        dashboard_ui.section_header("Workspace audit log (latest 100)", icon=":material/history:")
        dashboard_ui.data_table(
            audit_rows,
            alt='Recent audit log records',
            column_config={"created_at": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm")},
            empty_message='No matching audit log entries recorded yet.',
        )
    elif page=="Settings & Providers":
        from aitel import db as _aitel_db
        with _aitel_db.connection() as _c:
            _schema_ver = int(_c.execute("PRAGMA user_version").fetchone()[0])
        dashboard_ui.render_settings_page(
            parallel_configured=parallel_key_is_configured(),
            openai_configured=openai_key_is_configured(),
            db_name=_aitel_db.DB_PATH.name,
            schema_version=_schema_ver,
            app_version=aitel.__version__,
        )
