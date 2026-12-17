# Drone Surveillance Pipeline — Project Report

**Project:** Flytbase drone video surveillance prototype  
**Prepared:** 17 December 2026  
**Status:** Implementation and design summary; no end-to-end run results are asserted in this report.

## 1. Overview

This project processes drone video alongside flight telemetry. It runs YOLO detection and BoT-SORT tracking, applies configurable deterministic activity and alert rules, writes annotated evidence and indexed records, and presents the results in Streamlit. LangGraph controls the ordered processing stages. A separate dashboard assistant can retrieve relevant records and ask a local Ollama model to summarize them.

The current implementation is a prototype. It does not establish industrial reliability, safety certification, or emergency response capability.

## 2. Approach and architecture

```text
Config + video + telemetry JSON
                │
                ▼
       Telemetry agent
 Load logs and align a record to each frame
                │
                ▼
 Detection / tracking agent ◄──── YOLO weights + BoT-SORT
                │
        ┌───────┴──────────┐
        ▼                  ▼
 Activity heuristics   Alert rules
        │                  │
        └────────┬─────────┘
                 ▼
      Annotated frame evidence
                 │
                 ▼
      Persistence and dashboard
       ├── JSONL / local files
       ├── S3 (optional)
       └── MySQL (optional)
                 │
                 ▼
       Streamlit visualization
       └── local Ollama Q&A (optional)
```

The processing graph is ordered: telemetry → detection/tracking → activity → evidence → persistence. The activity and alert stages are Python rules, not LLM decisions. The dashboard assistant is a separate feature. It uses retrieval functions over loaded frame, event, and alert records, then passes a compact evidence bundle to Ollama.

For telemetry, synthetic mode creates illustrative per-frame coordinates. File mode supports JSON record lists and Parrot-style `details_headers` / `details_data`. If timestamps and a video offset are available, each video frame is aligned to the nearest elapsed-time log sample. Otherwise, proportional buckets are used and the middle record of each bucket is selected, matching the stated example approach.

## 3. Assumptions

- The selected YOLO weights contain the object classes that the activity and alert configuration names. A COCO model does not automatically detect specialized classes such as ponds or roads.
- The tracking model supplies track IDs consistently enough for consecutive-frame rules and activity history. Track IDs can change or disappear when detections are missed.
- Pixel distances and bounding-box relationships can serve as initial activity cues. They are not ground distance estimates and vary with camera angle, altitude, and resolution.
- File telemetry has usable coordinates and, when timestamp matching is expected, ascending elapsed `time` values.
- Synthetic telemetry is a development aid only; it must never be presented as the drone's actual location.
- S3 and MySQL are optional. They require correctly configured credentials, network access, bucket region, and schema/table settings.

## 4. Tool choices

| Tool | Role and reason |
| --- | --- |
| YOLO via Ultralytics | Frame-level object detection with configurable weights and confidence/IoU thresholds. The repository already uses this inference interface. |
| BoT-SORT | Maintains track IDs across sampled frames so rules can reason about repeated observations. |
| LangGraph | Makes the processing stages and state handoffs explicit and ordered. The current graph does not use an LLM to choose tools. |
| Python activity and alert rules | Keeps decisions inspectable and configurable, with labels and thresholds in YAML. This is simpler to audit than free-form generation for this prototype. |
| OpenCV | Reads video frames and writes annotated evidence images. |
| JSONL | Provides simple append/read friendly local outputs for frames, events, and alerts. |
| S3 and MySQL (optional) | Separate object storage for evidence images from relational indexing and metadata. |
| Streamlit | Provides a lightweight dashboard for frame, event, alert, and evidence review. |
| Ollama (optional) | Runs dashboard Q&A against retrieved records using a locally hosted model. |

**CLIP vs. BLIP:** Neither is used in this implementation. The code uses YOLO for class detection and does not implement image-caption generation. A VLM could be evaluated later for descriptions, but it would need a defined evaluation set and should not replace verified evidence fields.

## 5. Testing and validation

The repository includes `test_connections.py`, which attempts MySQL `SELECT 1` and an S3 bucket reachability check using the configured environment and settings. It is a connectivity check, not an end-to-end pipeline test. No result from running it is recorded here.

No verified dynamic-input run, emergency scenario run, or measured model-quality result is present in the inspected project artifacts. These should be run and recorded before operational use. A useful validation matrix is:

| Scenario | Evidence to capture |
| --- | --- |
| Video with known synthetic telemetry | Frame count, generated sample count, and output schema; explicitly label coordinates synthetic. |
| Real video plus timestamped logs | Compare selected frame times and GPS samples against hand-checked examples. |
| Missing or malformed telemetry / unreadable video | Confirm clear failure without misleading partial output. |
| Dynamic detection and track loss | Check track IDs, alert counters, and whether gaps reset consecutive-frame logic as intended. |
| Activity near a road/pond or configured context | Compare emitted rule labels and pixel distances against manually reviewed frames. |
| Emergency-like test clip (e.g., sustained person detection) | Verify the configured alert record and evidence are produced; do not imply an external notification unless implemented. |
| S3 or MySQL unavailable mid-run | Verify error behavior, retained committed records, and recovery procedure. |
| Dashboard with empty or malformed outputs | Verify filters and image retrieval fail clearly and do not invent results. |

## 6. Results and example outputs

Actual counts, accuracy, latency, and example flight findings are **not reported** because no run artifacts or labeled evaluation results were provided for this report. The following are illustrative record shapes based on the configured rules and should not be read as observed detections.

Example frame description: “Frame 120 at 00:00:04.000: person detected (track 7, confidence 0.87); telemetry and annotated evidence are attached.” Confidence and frame values here are illustrative.

Example rule event: `humans_with_car`, primary class `person`, context class `car`, pixel distance, approaching flag, frame index, and aligned telemetry. This event is emitted only if configured classes and the proximity relationship match detections.

Example alert recommendation: a configured `person_detected` rule can produce a high severity alert record with frame/time, track ID, telemetry, message, and an optional evidence reference. “Recommendation” here means a rule-generated record; no live emergency dispatch is implemented.

## 7. AI tool usage and learning

The project requirement notes in `Agent_statements.txt` describe the intended six-agent responsibilities. The current implementation translates these into deterministic modules and a LangGraph workflow; it is not a six autonomous LLM-agent system.

For this documentation task, an AI coding assistant reviewed the repository files and drafted the README and report from the implementation. It did not run the pipeline, generate performance claims, or modify the surveillance algorithms. No evidence was found in the repository identifying prior AI tools used to author the implementation, so this report does not attribute code to Claude Code, ChatGPT, or another assistant.

The tools that may be new learning areas are LangGraph orchestration, YOLO tracking, telemetry alignment, and the S3/MySQL evidence path. The current design uses them in a narrow, inspectable way; additional evaluation and operational experience are needed before extending the agent behavior.

## 8. Next steps

1. Add repeatable automated tests for telemetry parsing/alignment, activity rules, alert timing, and storage failure handling.
2. Build a small labeled video set for target classes and activities; measure precision/recall and false alerts by scenario.
3. Calibrate camera geometry and replace pixel-only proximity with ground-plane distance where reliable telemetry and calibration allow it.
4. Test track gaps, occlusion, frame stride, and time-offset errors against expected outputs.
5. Add explicit run metadata, model/config versions, and reproducible audit logs.
6. Exercise recovery and idempotency for partial S3/MySQL failures.
7. Add authentication, access controls, retention policy, and operational monitoring before exposing the dashboard.
8. Only consider emergency response integration after defining human review, escalation ownership, and a tested service-level process.

## 9. Shareable artifact

This Markdown report is the source document. A DOCX companion is provided as `project-report.docx` for sharing or uploading to Drive. Upload the DOCX to Drive and use Drive's sharing controls to create a link; this repository cannot create or publish a Drive link.
