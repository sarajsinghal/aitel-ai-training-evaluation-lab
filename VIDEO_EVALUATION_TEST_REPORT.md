# Video Evaluation Test Report

**Run date:** 2026-12-16  
**Environment:** Windows, Python 3.12, Streamlit 1.68, OpenCV 4.14, SQLite  
**Result:** 9 tests passed; source compilation passed; Streamlit initial page and all eight Video Intelligence Lab sections rendered with zero app exceptions.

## Automated coverage

| Area | Verification |
|---|---|
| Upload validation | MP4 accepted, unsupported extension rejected, 200 MB limit enforced, invalid MP4 decoder rejection |
| Metadata | Generated local test MP4 reports frame count, dimensions, duration, and FPS |
| Frame extraction | Frame at 0.5s maps to frame 5 at 10 FPS; JPEG evidence bytes verified; out-of-range timestamp rejected |
| Database workflow | Task/continuation associations, event, note, physical error, evaluation scores, preferences, and review records persist |
| Timestamp integrity | Evidence frame index is range-checked; recorded observations are aligned to frame_index / FPS; unrelated task/video association rejected |
| Rubrics | All criteria required; visible outcomes require evidence; invalid incomplete evaluation rejected |
| Preference quality | Pairwise preference requires two task-associated clips, valid choice, positive weights, and justification with event time (except insufficient-evidence choice) |
| Reports | JSONL and CSV report exports generated and include scores, errors, reviews, and associated preferences |
| Existing modules | Four existing core tests pass alongside five video tests |

Test command: `.venv312\Scripts\python.exe -m unittest discover -s tests -v`

## Limitations

- Tests use a generated 2-second color-frame MP4 for video I/O and do not claim it depicts robotics behavior.
- Browser-native Streamlit video controls provide play/pause/seeking; frame-by-frame stepping is provided by explicit timestamp controls. Playback-speed adjustment is not exposed by the current Streamlit `st.video` API.
- Full browser interaction tests for uploading clips and completing a task were not automated; service-layer end-to-end workflow coverage verifies persistence and exports.
- No automated vision predictions or physical correctness claims are made.
- Reviewer agreement summaries are workflow consistency indicators, not objective truth.
- Authentication, public multi-user media access controls, retention/deletion UI, and durable cloud media storage are not implemented.

