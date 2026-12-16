from __future__ import annotations
import csv
import io
import json
import math
import uuid
from pathlib import Path
from typing import Any

from aitel.db import connection, execute, rows, audit, audit_in
from aitel.csv_safety import safe_csv_row
from aitel.training_ops import complete_assignment_in

MEDIA_ROOT = Path(__file__).resolve().parent.parent / "media" / "videos"
MAX_VIDEO_BYTES = 200 * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 10 * 60
MAX_VIDEO_PIXELS = 33_177_600
ALLOWED_SUFFIXES = {".mp4"}
DEFAULT_CRITERIA = [
    ("Contact consistency","Contact precedes forceful movement.","Visible contact occurs before the object responds.",True),
    ("Temporal ordering","Events occur in a coherent order.","Approach → contact → manipulation → completion.",True),
    ("Object continuity","Objects retain identity and appearance.","No unexplained disappearance, duplication, or teleportation.",True),
    ("Motion plausibility","Motion has a plausible path and timing.","Movement is continuous and compatible with observed interaction.",True),
    ("Gravity consistency","Unsupported objects behave consistently with gravity.","No unexplained floating or upward drift.",False),
    ("Collision consistency","Objects respect visible obstacles and surfaces.","No unexplained penetration through other objects.",False),
    ("Hand / gripper interaction","Visible contact matches object motion.","Hand or gripper maintains plausible interaction during manipulation.",True),
    ("State transition","The object or mechanism changes state coherently.","Door/drawer/object state follows the interaction.",True),
    ("Task completion","The requested interaction reaches its goal.","Task goal is visibly completed.",True),
    ("Final scene stability","The final frame settles into a coherent state.","Objects stop or settle without unexplained motion.",False),
]
OUTCOMES = {"Pass","Partial pass","Fail","Not observable","Not applicable"}
ERROR_CATEGORIES = ["Premature object movement","Contact inconsistency","Object teleportation","Object disappearance","Object duplication","Impossible object deformation","Incorrect hand-object interaction","Incorrect gripper interaction","Temporal inconsistency","Collision inconsistency","Unexplained state change","Incomplete task execution"]
PREFERENCE_CHOICES = {"A preferred","B preferred","Tie","Both unacceptable","Insufficient visual evidence"}

class VideoValidationError(ValueError): pass

def validate_upload(name: str, size: int, data: bytes | None = None) -> None:
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        raise VideoValidationError("Only MP4 video uploads are accepted.")
    if not isinstance(size,int) or size <= 0: raise VideoValidationError("The video file is empty or invalid.")
    if size > MAX_VIDEO_BYTES: raise VideoValidationError("Video exceeds the 200 MB upload limit.")
    if data is not None:
        if not isinstance(data,bytes) or len(data)!=size:
            raise VideoValidationError("Upload contents do not match the declared file size.")
        if len(data)<12 or data[4:8]!=b"ftyp":
            raise VideoValidationError("The file does not have an MP4 container signature.")

def _video_backend():
    try:
        import cv2
        return cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for video metadata and frame extraction. Install opencv-python-headless.") from exc

def inspect_video(path: str | Path) -> dict[str, Any]:
    cv2=_video_backend(); cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise VideoValidationError("Could not open video. Confirm it is a valid MP4 file.")
    try:
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=float(cap.get(cv2.CAP_PROP_FPS)); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frames <= 0 or not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise VideoValidationError("Video metadata is missing or invalid.")
        duration=frames/fps
        if not math.isfinite(duration) or duration>MAX_VIDEO_DURATION_SECONDS:
            raise VideoValidationError("Video duration exceeds the 10-minute limit.")
        if width*height>MAX_VIDEO_PIXELS:
            raise VideoValidationError("Video dimensions exceed the 33-megapixel limit.")
        return {"duration_seconds":duration,"frame_count":frames,"fps":fps,"width":width,"height":height}
    finally: cap.release()

def extract_frame(path: str | Path, timestamp: float) -> tuple[bytes, int]:
    cv2=_video_backend(); meta=inspect_video(path)
    if not math.isfinite(timestamp) or timestamp < 0 or timestamp > meta["duration_seconds"]:
        raise VideoValidationError("Frame timestamp is outside the video duration.")
    cap=cv2.VideoCapture(str(path))
    try:
        frame_index=min(meta["frame_count"]-1,round(timestamp*meta["fps"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index); ok,frame=cap.read()
        if not ok: raise VideoValidationError("Unable to extract the requested frame.")
        success,encoded=cv2.imencode(".jpg",frame)
        if not success: raise VideoValidationError("Unable to encode the evidence frame.")
        return encoded.tobytes(), frame_index
    finally: cap.release()

def init_video_db() -> None:
    with connection() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS video_assets(id INTEGER PRIMARY KEY,video_uid TEXT NOT NULL UNIQUE,display_name TEXT NOT NULL,file_path TEXT NOT NULL UNIQUE,sha256 TEXT NOT NULL UNIQUE,mime_type TEXT NOT NULL,duration_seconds REAL NOT NULL,frame_count INTEGER NOT NULL,fps REAL NOT NULL,width INTEGER NOT NULL,height INTEGER NOT NULL,thumbnail_path TEXT,created_by TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS video_tasks(id INTEGER PRIMARY KEY,task_uid TEXT NOT NULL UNIQUE,description TEXT NOT NULL,scenario TEXT NOT NULL,start_point TEXT NOT NULL DEFAULT '',expected_sequence TEXT NOT NULL DEFAULT '[]',created_by TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS video_task_assets(task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_id INTEGER NOT NULL REFERENCES video_assets(id),continuation_label TEXT NOT NULL,PRIMARY KEY(task_id,asset_id),UNIQUE(task_id,continuation_label));
        CREATE TABLE IF NOT EXISTS video_events(id INTEGER PRIMARY KEY,task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_id INTEGER NOT NULL REFERENCES video_assets(id),timestamp_seconds REAL NOT NULL,event_type TEXT NOT NULL,description TEXT NOT NULL,evidence_path TEXT,frame_index INTEGER NOT NULL,annotator TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS video_annotations(id INTEGER PRIMARY KEY,task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_id INTEGER NOT NULL REFERENCES video_assets(id),timestamp_seconds REAL NOT NULL,note TEXT NOT NULL,evidence_path TEXT NOT NULL,frame_index INTEGER NOT NULL,annotator TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS physical_error_records(id INTEGER PRIMARY KEY,task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_id INTEGER NOT NULL REFERENCES video_assets(id),timestamp_seconds REAL NOT NULL,category TEXT NOT NULL,severity TEXT NOT NULL,description TEXT NOT NULL,expected_event TEXT NOT NULL,observed_event TEXT NOT NULL,reason TEXT NOT NULL,evidence_path TEXT NOT NULL,frame_index INTEGER NOT NULL,annotator TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS video_rubrics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,version INTEGER NOT NULL,description TEXT NOT NULL,created_by TEXT NOT NULL,is_active INTEGER NOT NULL DEFAULT 1,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(name,version));
        CREATE TABLE IF NOT EXISTS video_rubric_criteria(id INTEGER PRIMARY KEY,rubric_id INTEGER NOT NULL REFERENCES video_rubrics(id) ON DELETE CASCADE,name TEXT NOT NULL,description TEXT NOT NULL,expected_behaviour TEXT NOT NULL,scale_json TEXT NOT NULL,severity TEXT NOT NULL,mandatory INTEGER NOT NULL,evidence_required INTEGER NOT NULL,UNIQUE(rubric_id,name));
        CREATE TABLE IF NOT EXISTS video_evaluations(id INTEGER PRIMARY KEY,task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_id INTEGER NOT NULL REFERENCES video_assets(id),rubric_id INTEGER NOT NULL REFERENCES video_rubrics(id),overall_assessment TEXT NOT NULL,first_error_seconds REAL,no_visible_error INTEGER NOT NULL,decision TEXT NOT NULL,justification TEXT NOT NULL,evaluator TEXT NOT NULL,review_status TEXT NOT NULL DEFAULT 'Pending',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS video_evaluation_scores(id INTEGER PRIMARY KEY,evaluation_id INTEGER NOT NULL REFERENCES video_evaluations(id) ON DELETE CASCADE,criterion_id INTEGER NOT NULL REFERENCES video_rubric_criteria(id),outcome TEXT NOT NULL,evidence TEXT NOT NULL DEFAULT '',UNIQUE(evaluation_id,criterion_id));
        CREATE TABLE IF NOT EXISTS video_preference_pairs(id INTEGER PRIMARY KEY,task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_a_id INTEGER NOT NULL REFERENCES video_assets(id),asset_b_id INTEGER NOT NULL REFERENCES video_assets(id),choice TEXT NOT NULL,weights_json TEXT NOT NULL,justification TEXT NOT NULL,evidence_timestamp REAL NOT NULL,evaluator TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,CHECK(asset_a_id<>asset_b_id));
        CREATE TABLE IF NOT EXISTS video_review_records(id INTEGER PRIMARY KEY,evaluation_id INTEGER NOT NULL REFERENCES video_evaluations(id),reviewer TEXT NOT NULL,decision TEXT NOT NULL,correction TEXT NOT NULL DEFAULT '',disagreement INTEGER NOT NULL,notes TEXT NOT NULL DEFAULT '',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS video_no_error_records(id INTEGER PRIMARY KEY,task_id INTEGER NOT NULL REFERENCES video_tasks(id),asset_id INTEGER NOT NULL REFERENCES video_assets(id),annotator TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(task_id,asset_id,annotator));
        CREATE INDEX IF NOT EXISTS idx_video_events_task_asset_time ON video_events(task_id,asset_id,timestamp_seconds);
        CREATE INDEX IF NOT EXISTS idx_video_errors_task_asset_time ON physical_error_records(task_id,asset_id,timestamp_seconds);
        CREATE INDEX IF NOT EXISTS idx_video_evaluations_status ON video_evaluations(review_status,created_at);
        CREATE INDEX IF NOT EXISTS idx_video_task_assets_asset ON video_task_assets(asset_id);
        """)
    ensure_default_rubric()

def ensure_default_rubric() -> int:
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        latest=c.execute("SELECT id,version FROM video_rubrics WHERE name=? ORDER BY version DESC LIMIT 1",("Physical Interaction Core",)).fetchone()
        if latest:
            count=c.execute("SELECT COUNT(*) FROM video_rubric_criteria WHERE rubric_id=?",(latest["id"],)).fetchone()[0]
            if count>=len(DEFAULT_CRITERIA): return int(latest["id"])
        version=int(c.execute("SELECT COALESCE(MAX(version),0)+1 FROM video_rubrics WHERE name=?",("Physical Interaction Core",)).fetchone()[0])
        rubric_id=int(c.execute("INSERT INTO video_rubrics(name,version,description,created_by) VALUES(?,?,?,?)",("Physical Interaction Core",version,"Human assessment of observable physical plausibility; not an automated correctness claim.","AITEL")).lastrowid)
        for name,description,expected,mandatory in DEFAULT_CRITERIA:
            c.execute("INSERT INTO video_rubric_criteria(rubric_id,name,description,expected_behaviour,scale_json,severity,mandatory,evidence_required) VALUES(?,?,?,?,?,?,?,1)",(rubric_id,name,description,expected,json.dumps(sorted(OUTCOMES)),"Major" if mandatory else "Minor",int(mandatory)))
        audit_in(c,"AITEL","created","video_rubric",rubric_id,{"name":"Physical Interaction Core","version":version})
    return rubric_id

def create_rubric(name:str,description:str,criteria:list[tuple[str,str,str,str,bool]],actor:str)->tuple[int,int]:
    if not name.strip() or not criteria or not actor.strip(): raise ValueError("Rubric name, criteria, and creator are required.")
    names=[item[0].strip().casefold() for item in criteria]
    if len(set(names))!=len(names): raise ValueError("Rubric criterion names must be unique.")
    for criterion_name,details,expected,severity,mandatory in criteria:
        if not all(value.strip() for value in (criterion_name,details,expected)):
            raise ValueError("Each criterion needs a name, description, and expected behavior.")
        if severity not in {"Minor","Major","Critical"} or not isinstance(mandatory,bool):
            raise ValueError("Choose a supported severity and yes/no mandatory value for each criterion.")
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        version=int(c.execute("SELECT COALESCE(MAX(version),0)+1 FROM video_rubrics WHERE name=?",(name.strip(),)).fetchone()[0])
        rubric_id=int(c.execute("INSERT INTO video_rubrics(name,version,description,created_by) VALUES(?,?,?,?)",(name.strip(),version,description.strip(),actor.strip())).lastrowid)
        for criterion_name,details,expected,severity,mandatory in criteria:
            c.execute("INSERT INTO video_rubric_criteria(rubric_id,name,description,expected_behaviour,scale_json,severity,mandatory,evidence_required) VALUES(?,?,?,?,?,?,?,1)",(rubric_id,criterion_name.strip(),details.strip(),expected.strip(),json.dumps(sorted(OUTCOMES)),severity,int(mandatory)))
        audit_in(c,actor.strip(),"created","video_rubric",rubric_id,{"name":name.strip(),"version":version})
    return rubric_id,version

def add_video(file_name: str, data: bytes, actor: str) -> dict[str,Any]:
    validate_upload(file_name,len(data),data)
    import hashlib
    digest=hashlib.sha256(data).hexdigest()
    existing=rows("SELECT * FROM video_assets WHERE sha256=?",(digest,))
    if existing: return existing[0]
    MEDIA_ROOT.mkdir(parents=True,exist_ok=True)
    uid=f"VID-{uuid.uuid4().hex[:12].upper()}"; target=MEDIA_ROOT/f"{uid}.mp4"
    try:
        target.write_bytes(data)
        meta=inspect_video(target)
    except Exception:
        target.unlink(missing_ok=True); raise
    thumb=MEDIA_ROOT/f"{uid}.jpg"
    try:
        frame,_=extract_frame(target,0); thumb.write_bytes(frame)
        with connection() as c:
            cur=c.execute("INSERT INTO video_assets(video_uid,display_name,file_path,sha256,mime_type,duration_seconds,frame_count,fps,width,height,thumbnail_path,created_by) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(uid,Path(file_name).name,str(target),digest,"video/mp4",meta['duration_seconds'],meta['frame_count'],meta['fps'],meta['width'],meta['height'],str(thumb),actor))
            asset_id=int(cur.lastrowid)
            audit_in(c,actor,"uploaded","video_asset",asset_id,meta)
    except Exception:
        target.unlink(missing_ok=True); thumb.unlink(missing_ok=True); raise
    return rows("SELECT * FROM video_assets WHERE id=?",(asset_id,))[0]

def create_video_task(description: str, scenario: str, start_point: str, expected_sequence: list[str], actor: str, asset_labels: dict[int,str]) -> int:
    if not description.strip(): raise ValueError("Task description is required.")
    if len(asset_labels)<1: raise ValueError("Associate at least one continuation.")
    if any(not str(label).strip() for label in asset_labels.values()): raise ValueError("Continuation labels cannot be blank.")
    if len({str(label).strip().casefold() for label in asset_labels.values()})!=len(asset_labels): raise ValueError("Continuation labels must be unique within a task.")
    with connection() as c:
        cur=c.execute("INSERT INTO video_tasks(task_uid,description,scenario,start_point,expected_sequence,created_by) VALUES(?,?,?,?,?,?)",(f"VT-{uuid.uuid4().hex[:10].upper()}",description.strip(),scenario,start_point.strip(),json.dumps(expected_sequence,ensure_ascii=False),actor))
        tid=int(cur.lastrowid)
        for asset_id,label in asset_labels.items(): c.execute("INSERT INTO video_task_assets(task_id,asset_id,continuation_label) VALUES(?,?,?)",(tid,asset_id,label))
        audit_in(c,actor,"created","video_task",tid,{"scenario":scenario,"assets":asset_labels})
    return tid

def save_event(task_id:int,asset_id:int,timestamp:float,event_type:str,description:str,evidence_path:str|None,frame_index:int,actor:str)->int:
    _validate_task_asset(task_id,asset_id)
    timestamp=_frame_aligned_timestamp(asset_id,timestamp,frame_index)
    _require_evidence(evidence_path,asset_id,frame_index)
    if not description.strip(): raise ValueError("Event description is required.")
    with connection() as c:
        cur=c.execute("INSERT INTO video_events(task_id,asset_id,timestamp_seconds,event_type,description,evidence_path,frame_index,annotator) VALUES(?,?,?,?,?,?,?,?)",(task_id,asset_id,timestamp,event_type,description.strip(),evidence_path,frame_index,actor))
        eid=int(cur.lastrowid); audit_in(c,actor,"created","video_event",eid,{"timestamp":timestamp})
    return eid

def save_annotation(task_id:int,asset_id:int,timestamp:float,note:str,evidence_path:str,frame_index:int,actor:str)->int:
    _validate_task_asset(task_id,asset_id)
    timestamp=_frame_aligned_timestamp(asset_id,timestamp,frame_index)
    _require_evidence(evidence_path,asset_id,frame_index)
    if not note.strip() or not evidence_path: raise ValueError("Annotation note and evidence frame are required.")
    with connection() as c:
        cur=c.execute("INSERT INTO video_annotations(task_id,asset_id,timestamp_seconds,note,evidence_path,frame_index,annotator) VALUES(?,?,?,?,?,?,?)",(task_id,asset_id,timestamp,note.strip(),evidence_path,frame_index,actor))
        aid=int(cur.lastrowid); audit_in(c,actor,"created","video_annotation",aid,{"timestamp":timestamp})
    return aid

def save_error(task_id:int,asset_id:int,timestamp:float,category:str,severity:str,description:str,expected:str,observed:str,reason:str,evidence_path:str,frame_index:int,actor:str)->int:
    _validate_task_asset(task_id,asset_id)
    timestamp=_frame_aligned_timestamp(asset_id,timestamp,frame_index)
    _require_evidence(evidence_path,asset_id,frame_index)
    if not all(x.strip() for x in [description,expected,observed,reason]) or not evidence_path: raise ValueError("Error description, expected/observed events, reason, and evidence are required.")
    if severity not in {"Minor","Major","Critical"}: raise ValueError("Invalid severity.")
    if category not in ERROR_CATEGORIES: raise ValueError("Invalid physical error category.")
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM video_no_error_records WHERE task_id=? AND asset_id=? LIMIT 1",(task_id,asset_id)).fetchone():
            raise ValueError("This task/video pair is already marked as having no visible error. Resolve that record before adding an error.")
        cur=c.execute("INSERT INTO physical_error_records(task_id,asset_id,timestamp_seconds,category,severity,description,expected_event,observed_event,reason,evidence_path,frame_index,annotator) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(task_id,asset_id,timestamp,category,severity,description.strip(),expected.strip(),observed.strip(),reason.strip(),evidence_path,frame_index,actor))
        eid=int(cur.lastrowid); audit_in(c,actor,"created","physical_error",eid,{"timestamp":timestamp,"category":category})
    return eid

def _validate_timestamp(asset_id:int,timestamp:float)->None:
    if not math.isfinite(timestamp) or timestamp<0: raise ValueError("Timestamp must be a finite non-negative number.")
    asset=rows("SELECT duration_seconds FROM video_assets WHERE id=?",(asset_id,))
    if not asset: raise ValueError("Video asset does not exist.")
    if timestamp>asset[0]['duration_seconds']: raise ValueError("Timestamp exceeds video duration.")

def _require_evidence(evidence_path:str|None,asset_id:int,frame_index:int)->None:
    evidence_root=(MEDIA_ROOT/"evidence").resolve()
    try:
        candidate=Path(evidence_path).resolve() if evidence_path else None
        valid=candidate is not None and candidate.is_relative_to(evidence_root) and candidate.is_file() and candidate.suffix.lower() in {".jpg",".jpeg"}
        if valid:
            asset=rows("SELECT file_path,fps,frame_count FROM video_assets WHERE id=?",(asset_id,))
            if not asset or frame_index<0 or frame_index>=asset[0]["frame_count"]:
                valid=False
            else:
                expected,expected_index=extract_frame(asset[0]["file_path"],frame_index/asset[0]["fps"])
                valid=expected_index==frame_index and candidate.read_bytes()==expected
    except (OSError,ValueError):
        valid=False
    if not valid: raise ValueError("Evidence must be a saved JPEG extracted from the selected video and frame.")

def _validate_task_asset(task_id:int,asset_id:int)->None:
    if not rows("SELECT 1 FROM video_task_assets WHERE task_id=? AND asset_id=?",(task_id,asset_id)):
        raise ValueError("Video must be associated with the selected task.")

def _frame_aligned_timestamp(asset_id:int,timestamp:float,frame_index:int)->float:
    _validate_timestamp(asset_id,timestamp)
    asset=rows("SELECT fps,frame_count FROM video_assets WHERE id=?",(asset_id,))[0]
    if frame_index<0 or frame_index>=asset['frame_count']: raise ValueError("Evidence frame index is outside the video.")
    aligned=frame_index/asset['fps']
    if abs(aligned-timestamp) > (0.51/asset['fps']): raise ValueError("Timestamp does not match the supporting evidence frame.")
    return aligned

def save_evaluation(task_id:int,asset_id:int,rubric_id:int,overall:str,first_error:float|None,no_error:bool,decision:str,justification:str,evaluator:str,scores:dict[int,tuple[str,str]])->int:
    _validate_task_asset(task_id,asset_id)
    _validate_timestamp(asset_id,first_error) if first_error is not None else None
    criteria=rows("SELECT id,mandatory,evidence_required FROM video_rubric_criteria WHERE rubric_id=?",(rubric_id,))
    if set(scores)!=set(c['id'] for c in criteria): raise ValueError("Score every criterion in the selected rubric.")
    for c in criteria:
        outcome,evidence=scores[c['id']]
        if outcome not in OUTCOMES: raise ValueError(f"Invalid outcome for criterion {c['id']}.")
        if c['evidence_required'] and outcome not in {"Not observable","Not applicable"} and not evidence.strip(): raise ValueError("Evidence is required for observable rubric scores.")
    if not justification.strip(): raise ValueError("Evaluation justification is required.")
    if no_error and first_error is not None: raise ValueError("A no-visible-error record cannot include a first error timestamp.")
    recorded_errors=rows("SELECT MIN(timestamp_seconds) AS first_error,COUNT(*) AS n FROM physical_error_records WHERE task_id=? AND asset_id=?",(task_id,asset_id))[0]
    if no_error and recorded_errors['n']: raise ValueError("Remove conflicting error records or submit this as an error-bearing evaluation.")
    if not no_error and first_error is not None and not recorded_errors['n']:
        raise ValueError("Add a timestamped physical error with evidence before submitting the first-error time.")
    if not no_error and recorded_errors['n'] and first_error is None:
        raise ValueError("Record the earliest physical error timestamp, or mark the clip as having no visible error.")
    if first_error is not None and recorded_errors['n'] and abs(first_error-recorded_errors['first_error']) > 1e-6:
        raise ValueError("First visible error time must match the earliest recorded error.")
    if overall not in {"Pass","Partial pass","Fail","Insufficient evidence"}: raise ValueError("Invalid overall assessment.")
    if decision not in {"Accept","Accept with concerns","Reject","Insufficient visual evidence"}: raise ValueError("Invalid evaluator decision.")
    if not evaluator.strip(): raise ValueError("Evaluator identity is required.")
    with connection() as c:
        cur=c.execute("INSERT INTO video_evaluations(task_id,asset_id,rubric_id,overall_assessment,first_error_seconds,no_visible_error,decision,justification,evaluator) VALUES(?,?,?,?,?,?,?,?,?)",(task_id,asset_id,rubric_id,overall,first_error,int(no_error),decision,justification.strip(),evaluator.strip()))
        eid=int(cur.lastrowid)
        for cid,(outcome,evidence) in scores.items(): c.execute("INSERT INTO video_evaluation_scores(evaluation_id,criterion_id,outcome,evidence) VALUES(?,?,?,?)",(eid,cid,outcome,evidence.strip()))
        if no_error: c.execute("INSERT OR IGNORE INTO video_no_error_records(task_id,asset_id,annotator) VALUES(?,?,?)",(task_id,asset_id,evaluator.strip()))
        audit_in(c,evaluator,"submitted","video_evaluation",eid,{"decision":decision,"first_error":first_error,"no_visible_error":no_error})
        complete_assignment_in(c,evaluator,"video_task",task_id)
    return eid

def save_preference(task_id:int,a:int,b:int,choice:str,weights:dict[str,float],justification:str,evidence_timestamp:float,evaluator:str)->int:
    if choice not in PREFERENCE_CHOICES: raise ValueError("Invalid pairwise choice.")
    if not justification.strip(): raise ValueError("A concise written justification is required.")
    if choice!="Insufficient visual evidence" and not any(ch.isdigit() for ch in justification): raise ValueError("Justification must identify an influential timestamp or event time.")
    _validate_timestamp(a,evidence_timestamp); _validate_timestamp(b,evidence_timestamp)
    if a==b: raise ValueError("Choose two different video continuations.")
    _validate_task_asset(task_id,a); _validate_task_asset(task_id,b)
    if not evaluator.strip(): raise ValueError("Evaluator identity is required.")
    if not weights or any(not math.isfinite(float(v)) or v<0 for v in weights.values()) or sum(weights.values())<=0: raise ValueError("Preference criteria weights must be finite, non-negative, and have a positive total.")
    with connection() as c:
        cur=c.execute("INSERT INTO video_preference_pairs(task_id,asset_a_id,asset_b_id,choice,weights_json,justification,evidence_timestamp,evaluator) VALUES(?,?,?,?,?,?,?,?)",(task_id,a,b,choice,json.dumps(weights),justification.strip(),evidence_timestamp,evaluator.strip()))
        pid=int(cur.lastrowid); audit_in(c,evaluator,"created","video_preference",pid,{"choice":choice})
        complete_assignment_in(c,evaluator,"video_task",task_id)
    return pid

def add_review(evaluation_id:int,reviewer:str,decision:str,correction:str,notes:str)->int:
    if not reviewer.strip(): raise ValueError("Reviewer identity is required.")
    if decision not in {"Approve","Needs correction","Reject"}: raise ValueError("Invalid review decision.")
    if decision in {"Needs correction","Reject"} and not correction.strip(): raise ValueError("Explain the required correction or rejection.")
    original=rows("SELECT evaluator FROM video_evaluations WHERE id=?",(evaluation_id,))
    if not original: raise ValueError("Evaluation not found.")
    if original[0]["evaluator"].strip().casefold()==reviewer.strip().casefold(): raise ValueError("A reviewer must be different from the original evaluator.")
    disagreement=int(decision in {"Reject","Needs correction"})
    with connection() as c:
        cur=c.execute("INSERT INTO video_review_records(evaluation_id,reviewer,decision,correction,disagreement,notes) VALUES(?,?,?,?,?,?)",(evaluation_id,reviewer.strip(),decision,correction.strip(),disagreement,notes.strip()))
        rid=int(cur.lastrowid)
        c.execute("UPDATE video_evaluations SET review_status=? WHERE id=?",("Approved" if decision=="Approve" else "Rejected" if decision=="Reject" else "Needs correction",evaluation_id))
        audit_in(c,reviewer,"reviewed","video_evaluation",evaluation_id,{"decision":decision,"correction":correction})
        task=c.execute("SELECT task_id FROM video_evaluations WHERE id=?",(evaluation_id,)).fetchone()
        if task:complete_assignment_in(c,reviewer,"video_task",int(task["task_id"]))
    return rid

def mark_no_visible_error(task_id:int,asset_id:int,annotator:str)->None:
    _validate_task_asset(task_id,asset_id)
    if not annotator.strip(): raise ValueError("Annotator identity is required.")
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM physical_error_records WHERE task_id=? AND asset_id=? LIMIT 1",(task_id,asset_id)).fetchone():
            raise ValueError("This task/video pair already has physical error records. Resolve them before marking no visible error.")
        c.execute("INSERT OR IGNORE INTO video_no_error_records(task_id,asset_id,annotator) VALUES(?,?,?)",(task_id,asset_id,annotator.strip()))
        audit_in(c,annotator,"marked_no_visible_error","video_asset",asset_id,{"task_id":task_id})

def clear_no_visible_error(task_id:int,asset_id:int,actor:str)->None:
    _validate_task_asset(task_id,asset_id)
    if not actor.strip(): raise ValueError("Annotator identity is required.")
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        submitted=c.execute("SELECT 1 FROM video_evaluations WHERE task_id=? AND asset_id=? AND no_visible_error=1 AND review_status NOT IN ('Needs correction','Rejected') LIMIT 1",(task_id,asset_id)).fetchone()
        if submitted: raise ValueError("A no-visible-error evaluation can be corrected after a reviewer requests changes or rejects it.")
        result=c.execute("DELETE FROM video_no_error_records WHERE task_id=? AND asset_id=?",(task_id,asset_id))
        if result.rowcount:
            audit_in(c,actor.strip(),"cleared_no_visible_error","video_asset",asset_id,{"task_id":task_id})

def seed_demo_scenarios(actor:str="AITEL") -> int:
    examples=[("Robot picks up a cup","robot_gripper_pick","gripper approaches cup; contact; cup lifts; cup remains stable"),("Robot opens drawer","drawer_opening","gripper approaches handle; contact; pulling motion; drawer opens"),("Robot moves bottle","robot_object_transfer","gripper closes on bottle; bottle moves; bottle is placed"),("Human places object","human_hand_place","hand approaches; contact; object moves; hand releases"),("Gripper releases object","gripper_release","gripper opens; object settles on surface")]
    count=0
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        for title,scenario,sequence in examples:
            # Scenarios are task templates, not fabricated or observed video records.
            if c.execute("SELECT id FROM video_tasks WHERE description=?",(title,)).fetchone(): continue
            tid=int(c.execute("INSERT INTO video_tasks(task_uid,description,scenario,start_point,expected_sequence,created_by) VALUES(?,?,?,?,?,?)",(f"TEMPLATE-{uuid.uuid4().hex[:8]}",title,scenario,"Upload real video continuations to associate with this template.",json.dumps(sequence.split("; ")),actor)).lastrowid)
            audit_in(c,actor,"created","video_task_template",tid,{"scenario":scenario})
            count+=1
    return count

def report(evaluation_id:int)->dict[str,Any]:
    e=rows("SELECT e.*,t.task_uid,t.description AS task_description,t.scenario,a.video_uid,a.display_name,a.duration_seconds,r.name AS rubric_name,r.version AS rubric_version FROM video_evaluations e JOIN video_tasks t ON t.id=e.task_id JOIN video_assets a ON a.id=e.asset_id JOIN video_rubrics r ON r.id=e.rubric_id WHERE e.id=?",(evaluation_id,))
    if not e: raise ValueError("Evaluation not found.")
    result=e[0]; result['scores']=rows("SELECT c.name,c.description,c.expected_behaviour,s.outcome,s.evidence FROM video_evaluation_scores s JOIN video_rubric_criteria c ON c.id=s.criterion_id WHERE s.evaluation_id=? ORDER BY c.id",(evaluation_id,)); result['errors']=rows("SELECT * FROM physical_error_records WHERE task_id=? AND asset_id=? ORDER BY timestamp_seconds",(result['task_id'],result['asset_id'])); result['events']=rows("SELECT * FROM video_events WHERE task_id=? AND asset_id=? ORDER BY timestamp_seconds",(result['task_id'],result['asset_id'])); result['annotations']=rows("SELECT * FROM video_annotations WHERE task_id=? AND asset_id=? ORDER BY timestamp_seconds",(result['task_id'],result['asset_id'])); result['reviews']=rows("SELECT * FROM video_review_records WHERE evaluation_id=? ORDER BY id",(evaluation_id,)); result['preferences']=rows("SELECT * FROM video_preference_pairs WHERE task_id=? AND (asset_a_id=? OR asset_b_id=?) ORDER BY id",(result['task_id'],result['asset_id'],result['asset_id'])); return result

def export_jsonl(evaluation_ids:list[int])->str:
    return "\n".join(json.dumps(report(i),ensure_ascii=False,default=str) for i in evaluation_ids)

def export_csv(evaluation_ids:list[int])->str:
    buf=io.StringIO(); fields=["id","video_uid","task_uid","task_description","scenario","overall_assessment","decision","first_error_seconds","no_visible_error","justification","evaluator","review_status","scores","errors","preferences"]
    writer=csv.DictWriter(buf,fieldnames=fields); writer.writeheader()
    for eid in evaluation_ids:
        r=report(eid); r['scores']=json.dumps(r['scores'],ensure_ascii=False); r['errors']=json.dumps(r['errors'],ensure_ascii=False); r['preferences']=json.dumps(r['preferences'],ensure_ascii=False); writer.writerow(safe_csv_row({k:r.get(k) for k in fields}))
    return buf.getvalue()
