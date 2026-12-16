# Video Evaluation Test Report

**Run date:** 2026-12-16  
**Environment:** Windows, Python 3.12, Streamlit 1.68, OpenCV 4.14, SQLite  
**Initial video milestone result:** 9 tests passed. This is retained as historical context; latest rectification verification is below.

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

## Latest technical rectification verification

**Environment:** Windows, Python 3.12, `.venv312`, scikit-learn in the installed supported range, SQLite temporary test databases.

- `python -m compileall -q app.py aitel tests`: passed.
- `.venv312\\Scripts\\python.exe -m unittest discover -s tests -v`: **27 tests passed** on the final independent review run. Coverage includes legacy migration preservation, database integrity/indexes, SQL authorizer attacks and execution limits, annotation quality and export, preference ties, seven-score evaluation, prompt history/export, ML reproducibility and atomic persistence, video evidence path and exact-frame validation, reviewer separation, rubric versioning, and task transaction rollback.
- Streamlit `AppTest`: **17 workspace views rendered; zero app exceptions**.
- Headless Streamlit server: health endpoint returned `200 / ok`; app root returned HTTP 200.
- `.venv312\\Scripts\\python.exe -m compileall -q app.py aitel tests`: passed on the final review run.
- `pip check`: passed; no broken requirements.
- `git diff --check`: passed. Git reported only expected LF-to-CRLF conversion notices for modified text files.
- Secret-pattern scan: previously clean; `.env.example` contains only the local database path and the app does not load it automatically. No API keys are required or committed.
- The final MP4 fixture is rejected by its container signature check before decoding; no decoder diagnostic is expected for that fixture.

The 17-view UI sweep uses Streamlit's AppTest harness; it is not a full browser automation run and does not simulate file selection/upload in a browser. The local headless startup was rerun in this independent pass using a disposable database: health returned `200 / ok` and the app root returned HTTP 200.

AppTest emits Streamlit's standard `missing ScriptRunContext` notice when run in bare test mode; it did not produce app exceptions. The invalid MP4 decoder test emits OpenCV's expected `moov atom not found` diagnostic while rejecting the fixture.

Test command: `.venv312\Scripts\python.exe -m unittest discover -s tests -v`

## Limitations

- Tests use a generated 2-second color-frame MP4 for video I/O and do not claim it depicts robotics behavior.
- Browser-native Streamlit video controls provide play/pause/seeking; frame-by-frame stepping is provided by explicit timestamp controls. Playback-speed adjustment is not exposed by the current Streamlit `st.video` API.
- Full browser interaction tests for uploading clips and completing a task were not automated; service-layer end-to-end workflow coverage verifies persistence and exports.
- No automated vision predictions or physical correctness claims are made.
- Reviewer agreement summaries are workflow consistency indicators, not objective truth.
- Authentication, public multi-user media access controls, retention/deletion UI, and durable cloud media storage are not implemented.

