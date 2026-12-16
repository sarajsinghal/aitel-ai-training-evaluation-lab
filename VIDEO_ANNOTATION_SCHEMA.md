# Video Annotation Schema

## Asset

`video_uid`, `display_name`, `file_path`, SHA-256, MIME type, duration seconds, frame count, FPS, width, height, optional thumbnail path, uploader and timestamp.

## Task and continuation

Task contains task UID, description, scenario, shared starting point, expected event sequence, author and timestamp. A task-to-asset association assigns a unique continuation label such as A or B.

## Timestamped observation

`task_id`, `asset_id`, `timestamp_seconds`, event type or note, neutral description, evidence frame path, frame index, annotator, timestamp. Frame-index-derived time uses nearest-frame rounding. Error records additionally include category, severity, expected event, observed event, and rejection rationale.

## Rubric score

A rubric version owns criteria with name, description, expected behavior, allowed scale, severity, mandatory flag, and evidence requirement. Score outcomes are Pass, Partial pass, Fail, Not observable, or Not applicable. Every evaluation references its exact rubric version and stores criterion outcomes plus evidence text.

## Evaluation

Task/video/rubric references, overall human assessment, first error timestamp (nullable), no-visible-error flag, decision, written justification, evaluator, review status, timestamp. Evaluation requires a complete set of rubric scores; a recorded earliest error must agree with the error evidence. Errors/events/annotations and reviewer records are joined into reports.

## Evidence path rules

Event, note, and physical error evidence must be a saved JPEG within the application's dedicated video evidence directory. The reference is checked before persistence to reject missing files and paths outside that directory.

## Preference record

Task ID, two different asset IDs, categorical choice, dimension weights, timestamp, written rationale, evaluator, creation time. JSONL represents each report as a structured record; CSV stores nested score/error collections as JSON-encoded cells.
