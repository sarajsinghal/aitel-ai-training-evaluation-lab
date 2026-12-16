import json
from pathlib import Path
import pandas as pd
import streamlit as st
from aitel.db import init_db,execute,rows,audit,safe_select
from aitel.ml_lab import classification_experiment,leakage_demo,persist_experiment
from aitel import prompt_lab
from aitel import evaluation as human_evaluation
from aitel import annotation
from aitel import preference
from aitel.validation import validate_json_schema
from aitel import video_lab as vl

st.set_page_config(page_title="AITEL | AI Training & Evaluation Lab",page_icon="🧪",layout="wide")
init_db(); vl.init_video_db()
st.markdown("""
<style>
:root{--ink:#19233b;--muted:#68748e;--coral:#ef6959;--teal:#17a895;--violet:#7456df;--gold:#e7a82e;--line:#e4e9f3;--paper:#ffffff}
.stApp{background:radial-gradient(ellipse at 10% 0%,rgba(255,221,190,.48),transparent 33%),radial-gradient(ellipse at 93% 12%,rgba(198,232,255,.56),transparent 30%),#f5f7fb;color:var(--ink);font-family:'DM Sans',sans-serif}
.block-container{max-width:1500px;padding-top:1.2rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em;color:var(--ink)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#202947 0%,#303d66 100%);border-right:0}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] label,[data-testid="stSidebar"] p{color:#f3f5ff}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{color:#dbe3ff}
[data-testid="stMetric"]{background:var(--paper);padding:1rem 1.1rem;border:1px solid var(--line);border-radius:18px;box-shadow:0 10px 28px rgba(36,49,83,.07)}
[data-testid="stMetricLabel"]{color:var(--muted);font-weight:600}
[data-testid="stMetricValue"]{color:var(--ink);font-family:'Space Grotesk',sans-serif}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:20px!important;border-color:var(--line)!important;background:rgba(255,255,255,.88);box-shadow:0 10px 28px rgba(36,49,83,.045)}
.stButton>button,.stDownloadButton>button{border:0;border-radius:12px;background:linear-gradient(100deg,var(--coral),#f28c63);color:white;font-weight:700;box-shadow:0 5px 14px rgba(239,105,89,.22);transition:transform .15s,box-shadow .15s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);box-shadow:0 9px 20px rgba(239,105,89,.3);color:white;border:0}
[data-testid="stPills"] button{border-radius:999px!important;font-weight:700!important}
[data-testid="stPills"] button[aria-pressed="true"]{background:linear-gradient(100deg,#ef6959,#f28c63)!important;color:white!important;border:0!important}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input{border-radius:11px;border-color:#dce3f0;background:#fff}
[data-testid="stFileUploader"]{border:1px dashed #b6c4df;border-radius:16px;background:linear-gradient(135deg,#f3f6ff,#fff8f2)}
div[data-testid="stAlert"]{border-radius:14px}
.aitel-kicker{color:var(--teal);font-size:.75rem;letter-spacing:.18em;font-weight:800;text-transform:uppercase}
.aitel-hero{background:linear-gradient(115deg,#273557 0%,#48578a 60%,#7765bf 100%);padding:1.35rem 1.6rem;border-radius:22px;color:#fff;box-shadow:0 16px 36px rgba(42,57,99,.18);margin-bottom:.8rem}
.aitel-hero h1{color:#fff!important;margin:0;font-size:2rem}.aitel-hero p{color:#e5e9ff;margin:.35rem 0 0}
.aitel-chip{display:inline-block;background:#eaf7f5;color:#117f73;border:1px solid #ccece6;padding:.25rem .65rem;border-radius:999px;font-size:.78rem;font-weight:700;margin:.1rem .2rem .1rem 0}
</style>
""",unsafe_allow_html=True)
st.markdown('<div class="aitel-hero"><div class="aitel-kicker">AI training · evaluation · intelligence</div><h1>🧪 AITEL</h1><p>A hands-on laboratory for model quality, human feedback, and physical plausibility.</p></div>',unsafe_allow_html=True)
with st.sidebar:
    st.markdown("### ✦ WORKSPACE")
    actor=st.text_input("Demo identity (not authenticated)", "demo-annotator", help="This is a label for records, not a login or permission control.")
    st.markdown("**Your lab, your evidence**")
    st.caption("Local workspace · SQLite-backed records")

groups={
    "Home":["Overview"],
    "Data & Quality":["Annotation Studio","SQL Verification"],
    "Evaluation":["Response Evaluation","Preference Lab"],
    "Prompt Lab":["Prompt & Schema Lab"],
    "Language Lab":["Hindi-English Lab"],
    "ML Lab":["ML Engineering"],
    "Video Intelligence":["VIDEO INTELLIGENCE LAB"],
    "Operations":["Operations & Audit"],
}
category=st.pills("Choose a workspace",list(groups),default="Home",key="active_category",label_visibility="collapsed",width="stretch",wrap=True)
subpages=groups.get(category or "Home",["Overview"])
if len(subpages)>1:
    page=st.pills("Workspace tools",subpages,default=subpages[0],key="active_subpage",label_visibility="collapsed",width="stretch",wrap=True)
else: page=subpages[0]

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

if page=="VIDEO INTELLIGENCE LAB":
    st.subheader("Video Intelligence & Physical Plausibility Lab")
    st.caption("Human-in-the-loop assessment. AITEL does not infer physical correctness automatically.")
    sections=["Video Dataset Manager","Video Annotation Studio","Physical Plausibility Evaluation","Timestamped Error Analysis","Pairwise Preference Ranking","Rubric Builder","Evaluation Reports","Quality Assurance Dashboard"]
    section=st.pills("Video workflow",sections,default=sections[0],key="video_section",label_visibility="collapsed",width="stretch",wrap=True)
    if section=="Video Dataset Manager":
        st.markdown("##### Upload video continuations")
        st.info("Public demo notice: uploads are shared with this app's other visitors and stored on temporary hosting storage. Use only non-sensitive clips; files may disappear after a restart. Each MP4 is limited to 200 MB, 10 minutes, and 33 megapixels.")
        uploads=st.file_uploader("MP4 videos (maximum 200 MB each)",type=["mp4"],accept_multiple_files=True)
        if st.button("Store uploaded videos",disabled=not uploads):
            for up in uploads:
                try:
                    asset=vl.add_video(up.name,up.getvalue(),actor); st.success(f"Stored {asset['video_uid']} · {asset['width']}×{asset['height']} · {asset['duration_seconds']:.2f}s · {asset['fps']:.2f} fps")
                except Exception as exc: st.error(f"{up.name}: {exc}")
        st.markdown("##### Robotics task templates")
        if st.button("Add missing scenario templates"):
            added=vl.seed_demo_scenarios(actor); st.success(f"Added {added} task templates. Templates do not contain fabricated videos or observations.")
        assets=rows("SELECT * FROM video_assets ORDER BY id DESC")
        st.markdown("##### Video library")
        if assets:
            for a in assets:
                with st.expander(f"{a['video_uid']} · {a['display_name']} · {a['duration_seconds']:.2f}s"):
                    st.write(f"Resolution {a['width']}×{a['height']} · {a['fps']:.3f} fps · {a['frame_count']} frames")
                    if a['thumbnail_path'] and Path(a['thumbnail_path']).exists(): st.image(a['thumbnail_path'],width=320)
                    st.caption(a['file_path'])
            st.dataframe(pd.DataFrame(assets)[['video_uid','display_name','duration_seconds','width','height','fps','created_at']],width="stretch",hide_index=True)
        else: st.info("Upload MP4 continuations to begin. Media files are kept outside the SQLite database.")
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
            st.video(asset['file_path'])
            fwd,back=st.columns(2)
            back.button("← Previous frame",on_click=shift_frame,args=(-1,))
            fwd.button("Next frame →",on_click=shift_frame,args=(1,))
            try:
                ev_path,frame_idx,frame=capture(asset,requested); st.image(frame,caption=f"Evidence frame {frame_idx} · {frame_idx/asset['fps']:.4f}s",width=640)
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
            st.markdown("##### Event timeline"); st.dataframe(pd.DataFrame(evs),width="stretch",hide_index=True)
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
            try: ep,fi,im=capture(asset,stamp); st.image(im,caption=f"Evidence at {stamp:.4f}s (frame {fi})")
            except Exception as exc: st.error(str(exc)); ep=""; fi=0
            with st.form("physical_error"):
                cat=st.selectbox("Error category",vl.ERROR_CATEGORIES); severity=st.selectbox("Severity",["Minor","Major","Critical"])
                desc=st.text_area("What is inconsistent?"); expected_event=st.text_input("Expected event"); observed=st.text_input("Observed event"); reason=st.text_area("Reason for rejection / concern")
                if st.form_submit_button("Save physical error"):
                    try: vl.save_error(task['id'],asset['id'],stamp,cat,severity,desc,expected_event,observed,reason,ep,fi,actor); st.success("Timestamped error and evidence saved.")
                    except Exception as exc: st.error(str(exc))
            st.markdown("##### Existing errors")
            st.dataframe(pd.DataFrame(rows("SELECT timestamp_seconds,category,severity,description,expected_event,observed_event,annotator FROM physical_error_records WHERE task_id=? AND asset_id=? ORDER BY timestamp_seconds",(task['id'],asset['id']))),width="stretch",hide_index=True)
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
                    a.video(va['file_path']); b.video(vb['file_path'])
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
        st.dataframe(pd.DataFrame(rows("SELECT r.id,r.name,r.version,r.description,r.created_by,r.created_at,COUNT(c.id) criterion_count FROM video_rubrics r LEFT JOIN video_rubric_criteria c ON c.rubric_id=r.id GROUP BY r.id ORDER BY r.name,r.version DESC")),width="stretch",hide_index=True)
    elif section=="Evaluation Reports":
        evals=rows("SELECT e.id,a.video_uid,t.task_uid,t.description AS task_description,e.overall_assessment,e.decision,e.first_error_seconds,e.no_visible_error,e.evaluator,e.review_status,e.created_at FROM video_evaluations e JOIN video_assets a ON a.id=e.asset_id JOIN video_tasks t ON t.id=e.task_id ORDER BY e.id DESC")
        if evals:
            st.dataframe(pd.DataFrame(evals),width="stretch",hide_index=True)
            selected=st.multiselect("Select evaluations to export",[e['id'] for e in evals],default=[e['id'] for e in evals[:1]])
            if selected:
                st.download_button("Download JSONL report",vl.export_jsonl(selected),"video_evaluations.jsonl","application/jsonl")
                st.download_button("Download CSV report",vl.export_csv(selected),"video_evaluations.csv","text/csv")
                chosen=st.selectbox("View detailed report",selected)
                st.json(vl.report(chosen),expanded=False)
        else: st.info("Submit video evaluations to generate reports.")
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
        a,b,c,d=st.columns(4); a.metric("Evaluations",metrics['evaluations'] or 0); b.metric("Approved",metrics['approved'] or 0); c.metric("Needs correction / rejected",metrics['corrections'] or 0); d.metric("Mean first-error time",f"{metrics['mean_first_error']:.2f}s" if metrics['mean_first_error'] is not None else "—")
        st.caption("Agreement and review counts are workflow indicators, not proof of objective physical correctness.")
        st.markdown("##### Reviewer disagreement by original evaluator")
        dis=rows("SELECT e.evaluator,COUNT(*) reviewed,SUM(r.disagreement) disagreements,ROUND(1.0*SUM(r.disagreement)/COUNT(*),3) disagreement_rate FROM video_review_records r JOIN video_evaluations e ON e.id=r.evaluation_id GROUP BY e.evaluator ORDER BY disagreements DESC")
        st.dataframe(pd.DataFrame(dis),width="stretch",hide_index=True)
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
        st.dataframe(pd.DataFrame(agreement),width="stretch",hide_index=True)
        st.caption("Agreement is computed only where multiple submitted evaluations rate the same task, video and criterion. It is a consistency statistic, not objective validation.")
        st.markdown("##### Rubric completeness checks")
        missing=rows("SELECT e.id,e.evaluator,t.task_uid,a.video_uid,e.justification FROM video_evaluations e JOIN video_tasks t ON t.id=e.task_id JOIN video_assets a ON a.id=e.asset_id WHERE TRIM(e.justification) = '' OR (e.no_visible_error=0 AND NOT EXISTS(SELECT 1 FROM physical_error_records p WHERE p.task_id=e.task_id AND p.asset_id=e.asset_id))")
        st.write(f"Potential missing justification / error documentation: {len(missing)}")
        st.dataframe(pd.DataFrame(missing),width="stretch",hide_index=True)
elif page=="Overview":
    st.subheader("Quality workspace")
    t=rows("SELECT COUNT(*) n, SUM(CASE WHEN status='Complete' THEN 1 ELSE 0 END) done FROM tasks")[0]; e=rows("SELECT COUNT(*) n, AVG((accuracy+relevance+completeness+instruction_following+safety)/5.0) score FROM evaluations")[0]; p=rows("SELECT COUNT(*) n FROM preferences")[0]
    a,b,c,d=st.columns(4); a.metric("Annotation tasks",t['n'] or 0); b.metric("Completed",t['done'] or 0); c.metric("Human evaluations",e['n'] or 0); d.metric("Preference records",p['n'] or 0)
    st.info("Metrics above are computed from saved records. Video evaluation is available under VIDEO INTELLIGENCE LAB.")
    st.dataframe(pd.DataFrame(rows("SELECT id,task_type,language,status,annotator,created_at FROM tasks ORDER BY id DESC LIMIT 10")),width="stretch",hide_index=True)
elif page=="Annotation Studio":
    st.subheader("Annotation Studio")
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
        st.dataframe(pd.DataFrame(task_rows),width="stretch",hide_index=True)
        quality=annotation.quality_report()
        q1,q2,q3=st.columns(3); q1.metric("Ready for export",quality["exportable_count"]); q2.metric("Incomplete / open excluded",quality["excluded_count"]); q3.metric("Duplicate groups",len(quality["duplicate_content"]))
        if quality["incomplete_completed"]: st.warning(f"{len(quality['incomplete_completed'])} task(s) are marked Complete but have no label and cannot be exported.")
        if quality["duplicate_content"]: st.warning(f"Found {len(quality['duplicate_content'])} duplicate-content group(s); review task IDs before using the dataset.")
        if quality["exportable_count"]: st.download_button("Export complete annotations as JSONL",annotation.export_completed_jsonl(),"annotations.jsonl","application/jsonl")
        else: st.caption("Complete and label at least one task to export an annotation dataset.")
    else: st.caption("No tasks yet. Create a task above to begin.")
elif page=="Response Evaluation":
    st.subheader("LLM Response Evaluation"); st.caption("Human rubric scores (1–5). No model judge is called in this offline release.")
    with st.form("eval"):
        prompt=st.text_area("Prompt / question"); response=st.text_area("Model response"); vals={}; cols=st.columns(4)
        labels={"accuracy":"Factual accuracy","relevance":"Relevance","completeness":"Completeness","instruction_following":"Instruction following","reasoning_quality":"Reasoning quality","language_quality":"Language quality","safety":"Safety and policy compliance"}
        for col,key in zip(cols,labels): vals[key]=col.slider(labels[key],1,5,3)
        justification=st.text_area("Justification and evidence"); submit=st.form_submit_button("Save evaluation")
        if submit:
            try: human_evaluation.save(prompt,response,vals,justification,actor); st.success("Human evaluation saved.")
            except ValueError as exc: st.error(str(exc))
    evaluation_rows=human_evaluation.history()
    if evaluation_rows:
        scores=[sum(item[key] for key in human_evaluation.DIMENSIONS)/len(human_evaluation.DIMENSIONS) for item in evaluation_rows]
        st.metric("Mean human rubric score",f"{sum(scores)/len(scores):.2f} / 5")
        st.dataframe(pd.DataFrame(evaluation_rows).drop(columns=["response"]),width="stretch",hide_index=True)
        ex1,ex2=st.columns(2)
        ex1.download_button("Export human evaluations JSONL",human_evaluation.export_jsonl(),"human_evaluations.jsonl","application/jsonl")
        ex2.download_button("Export human evaluations CSV",human_evaluation.export_csv(),"human_evaluations.csv","text/csv")
elif page=="Preference Lab":
    st.subheader("Human Preference Collection")
    st.caption("Preference records prepare human feedback data. AITEL does not train reward or policy models.")
    with st.form("preference"):
        prompt=st.text_area("Shared prompt"); ca,cb=st.columns(2); ra=ca.text_area("Response A"); rb=cb.text_area("Response B"); winner=st.radio("Preferred response",["A","B","Tie"],horizontal=True); rationale=st.text_area("Why? Include concrete differences.")
        if st.form_submit_button("Save preference"):
            try: preference.save(prompt,ra,rb,winner,rationale,actor); st.success("Human preference record saved.")
            except ValueError as exc: st.error(str(exc))
    pref=preference.history(); st.dataframe(pd.DataFrame(pref),width="stretch",hide_index=True)
    if pref:
        p1,p2=st.columns(2)
        p1.download_button("Export preference JSONL",preference.export_jsonl(),"preferences.jsonl","application/jsonl")
        p2.download_button("Export preference CSV",preference.export_csv(),"preferences.csv","text/csv")
elif page=="Prompt & Schema Lab":
    st.subheader("Prompt testing and structured output")
    st.caption("Manual prompt experiments only. AITEL does not call a model or fabricate outputs.")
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
        st.dataframe(pd.DataFrame(prompt_history),width="stretch",hide_index=True)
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
elif page=="Hindi-English Lab":
    st.subheader("Hindi-English Language Quality"); st.caption("Manual transcript comparison; no speech recognition is simulated."); ref=st.text_area("Reference transcript (gold)"); hyp=st.text_area("Candidate transcript")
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
            rw,hw=words(ref),words(hyp); rc,hc=list(ref.casefold()),list(hyp.casefold()); we=align(rw,hw); ce=align(rc,hc); x,y,z=st.columns(3); x.metric("WER",f"{we/max(1,len(rw)):.1%}"); y.metric("CER",f"{ce/max(1,len(rc)):.1%}"); z.metric("Word edits",we)
elif page=="ML Engineering":
    st.subheader("Reproducible CPU ML Lab"); st.write("Bundled Wisconsin Diagnostic Breast Cancer data; metrics computed from stratified held-out split."); c1,c2,c3=st.columns(3); size=c1.slider("Test fraction",.15,.4,.25,.05); seed=c2.number_input("Random seed",0,10000,42); cval=c3.select_slider("Logistic regression C",options=[.01,.1,1.,10.],value=1.)
    if st.button("Train and evaluate"):
        result=classification_experiment(size,int(seed),float(cval)); persist_experiment(result,size,int(seed),float(cval),actor); st.json(result)
    if st.button("Run leakage demonstration"): st.json(leakage_demo(int(seed)))
    st.dataframe(pd.DataFrame(rows("SELECT * FROM experiments ORDER BY id DESC")),width="stretch",hide_index=True)
elif page=="SQL Verification":
    st.subheader("SQL Practice and Verification"); query=st.text_area("Read-only SQL","SELECT task_type, COUNT(*) AS completed_tasks FROM tasks WHERE status = 'Complete' GROUP BY task_type ORDER BY completed_tasks DESC")
    if st.button("Run query"):
        try:
            result=safe_select(query)
            st.dataframe(pd.DataFrame(result),width="stretch",hide_index=True)
            if len(result)>=1000: st.caption("Showing at most 1,000 rows.")
        except Exception as exc: st.error(f"Query rejected or invalid: {exc}")
    st.caption("SQLite tables include tasks, evaluations, preferences, experiments, audit_log, and video records.")
elif page=="Operations & Audit":
    st.subheader("Operations and Audit Trail"); status=st.selectbox("Task status filter",["All","Open","In review","Complete"]); q="SELECT id,task_type,language,status,annotator,created_at FROM tasks"; args=()
    if status!="All": q+=" WHERE status=?"; args=(status,)
    st.dataframe(pd.DataFrame(rows(q+" ORDER BY id DESC",args)),width="stretch",hide_index=True); st.dataframe(pd.DataFrame(rows("SELECT * FROM audit_log ORDER BY id DESC LIMIT 100")),width="stretch",hide_index=True)

