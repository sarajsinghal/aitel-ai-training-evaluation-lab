# Video Intelligence Lab architecture

The Video Intelligence Lab is an integrated AITEL Streamlit module. It uses the existing SQLite file through `aitel.db.connection`, `execute`, `rows`, and `audit`; it never creates a separate database. Uploaded MP4 files, thumbnails, and evidence JPEGs live under `outputs/media/videos/`, with paths and measured metadata stored in SQLite.

## Components

- `aitel/video_lab.py`: upload validation, OpenCV inspection/frame extraction, shared DB schema, task/event/annotation/error/evaluation/preference/review services, report exports.
- `app.py`: VIDEO INTELLIGENCE LAB navigation and eight integrated work areas.
- `video_assets` associates a unique content hash and ID with extracted duration, dimensions, FPS, frame count and thumbnail.
- `video_tasks` plus `video_task_assets` groups multiple continuations from a shared prompt/start point under anonymous continuation labels.
- `video_events`, `video_annotations`, and `physical_error_records` persist timestamped observations and evidence-frame paths.
- `video_rubrics` and `video_rubric_criteria` are versioned; evaluation scores refer to the exact criterion version used.
- `video_evaluations`, `video_evaluation_scores`, `video_preference_pairs`, and `video_review_records` preserve evaluator and reviewer decisions.

## Media and timestamps

MP4 is validated by suffix, ISO-BMFF `ftyp` signature, and byte limit, then opened by OpenCV; invalid metadata, clips over 10 minutes, clips over 33 megapixels, or undecodable files are rejected. Files receive generated names, identical bytes are deduplicated by SHA-256, and upload metadata plus audit are written transactionally. A failed decode, thumbnail, or database operation removes newly created media. Frame time is derived from frame index / measured FPS, with frame selection rounded to the nearest frame. Event, note, and error evidence must resolve to a JPEG inside the dedicated evidence folder and byte-match a newly extracted frame from the selected asset and frame index. The app uses Streamlit's built-in video player plus timestamp/frame stepping. Playback speed depends on browser-native controls.

## Human judgement boundary

This release is human-in-the-loop. It records what an evaluator says is visible; it does not infer contact, object identity, gravity, collisions, or physical correctness. “Not observable” and “Not applicable” are explicit rubric outcomes. A reviewer disagreement is a workflow signal, not proof either person is objectively correct.

## Security and operating limits

Uploads are capped at 200 MB, 10 minutes, and 33 megapixels and restricted to MP4 extensions plus container-signature and decoder validation. Evidence paths are canonicalized before use to reject missing files and traversal outside the evidence directory. Deploy only with non-sensitive demonstration data: authentication is not implemented and local media storage is not durable hosted storage. Operators still need quotas, access controls, retention policy, antivirus scanning, a hardened media-processing sandbox, and protected object storage before multi-user deployment. Hash deduplication avoids storing byte-identical assets twice.
