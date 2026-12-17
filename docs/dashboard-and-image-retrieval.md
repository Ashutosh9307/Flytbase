# Dashboard and image retrieval guide

This document describes how the surveillance workflow stores frame evidence and how the Streamlit dashboard reads and displays it.

## Overview

The workflow processes a video, writes frame/event/alert records, and stores annotated evidence images. With AWS and MySQL enabled, the image file lives in S3, while MySQL stores the frame's unique image ID and a separate lookup row containing its S3 URI. Streamlit uses the ID to retrieve the selected image only when it is displayed.

```text
Video frame with detections
        │
        ├─ annotate and write JPEG
        ├─ upload JPEG to S3 (when storage.backend is aws)
        ├─ assign UUID img_id
        └─ write frame record to frames.jsonl
                  │
                  └─ persistence_agent writes MySQL rows
                       ├─ frame_index: frame metadata + img_id
                       └─ image_links: img_id + image_url (S3 URI)

Streamlit image selection
        │
        └─ ImageRetrievalAgent(img_id)
             ├─ query image_links for image_url
             ├─ download the S3 object
             └─ return image bytes to Streamlit for display
```

`ImageRetrievalAgent` is deterministic application code. It is not an LLM and is not a node in the video-processing LangGraph. It is invoked by the dashboard when an image is selected.

## Processing and storage flow

1. `detection_tracking_agent` reads each video frame and runs detection on frames selected by `pipeline.frame_stride`.
2. A frame with detections is annotated and written as a JPEG under `storage.local_dir` as a temporary/local evidence file.
3. `EventStore.save_image` generates a UUID `img_id` for that image.
   - With `storage.backend: aws`, the annotated JPEG is uploaded to S3 at `s3://<bucket>/<prefix>/<img_id>/<filename>`; the default prefix is `surveillance/events`.
   - With `storage.backend: local`, the image stays on disk and the image mapping points to its absolute local path.
4. `frames.jsonl` gets one record per video frame. Frames with detections include `img_id` and `image_url`; frames without detections have null image fields. The JSON frame/alert/event artifacts are also written to the selected storage backend.
5. At the start of detection, the workflow initializes the MySQL tables. Immediately after an image upload succeeds, the live SQL persistence agent commits its `img_id` to S3-URI mapping to `image_links`. At the end of processing that frame, it commits the `frame_index` row and any associated activity events and alerts. Each write is committed during processing, so earlier committed records survive a later process or machine failure. The final `persistence_agent` handles end-of-run artifacts and reporting; it does not reinsert SQL rows.
6. The dashboard can read either the JSONL files or MySQL. In MySQL mode, it joins `frame_index.img_id` to `image_links.img_id` to discover which frames have an image.

### MySQL tables used for images

| Table | Relevant fields | Purpose |
| --- | --- | --- |
| `frame_index` | `frame_index`, `frame_time`, `detections`, `telemetry`, `img_id`, `has_detection` | One row per video frame; `img_id` is null when no evidence image was produced. |
| `image_links` | `img_id`, `image_url`, `created_at` | Maps each UUID to an `s3://bucket/key` URI or local path. |

The mapping table name is configurable with `database.image_table` and defaults to `image_links`. The frame table name is configurable with `database.frame_table` and defaults to `frame_index`. Existing frame tables created by the previous schema are upgraded when `persistence_agent` initializes MySQL; old non-null `image_url` values are copied to `image_links` and assigned UUIDs.

Activity-event and alert records retain their own `image_url` fields for the associated evidence. The `img_id` mapping described above is used by the frame index viewer.

## Conditions for S3-backed image viewing

For the full S3 + MySQL + dashboard path, all of these conditions must hold:

- `storage.backend` is `aws` and `storage.s3_bucket` names the intended bucket.
- `storage.region` matches the bucket's AWS region.
- AWS credentials are available to the process through `.env`, the standard AWS environment, an AWS profile, or an attached role. The identity needs permission to upload objects (`s3:PutObject`) while processing and read them (`s3:GetObject`) while viewing.
- `database.enabled` is `true`; MySQL is reachable with the configured host, port, user, database, and password environment variable.
- The workflow has completed its persistence stage, so the `frame_index` and `image_links` rows exist. S3 upload happens during detection; MySQL index rows are written in the later persistence stage.
- Streamlit is using MySQL mode and can connect to the same database. The configured `img_id` must have a matching row in `image_links`, and that row's S3 object must still exist.

The dashboard fetches only the chosen image. It queries MySQL by `img_id`, parses the stored S3 URI, calls S3 `GetObject`, reads the returned bytes, and passes those bytes to `st.image`. The bucket can remain private; Streamlit's AWS identity needs `GetObject` access. The dashboard does not need to expose an S3 URL in the browser.

If MySQL mode is off, the dashboard reads JSONL. Local file paths are displayed directly. S3 URIs in JSONL are converted to short-lived presigned links for display; that path needs AWS signing credentials. The dedicated ID lookup agent is used when MySQL mode is on.

## Starting the dashboard

Run locally from the project directory:

```bash
streamlit run dashboard.py
```

Or use the dashboard service in Docker Compose:

```bash
docker compose up --build dashboard
```

Open `http://localhost:8501`. With `database.enabled: true`, **Read from MySQL** is selected by default. Turn it off to read JSONL files from the fixed project folder `data/output`. Streamlit reruns the script when a control changes, so the selected image is retrieved again on rerun.

## Dashboard controls and content

### Sidebar

| Control | What it selects or changes |
| --- | --- |
| Config path | Fixed to `config.yaml` in the project directory; it is not an editable dashboard control. |
| Output folder | Fixed to `data/output` in the project directory; it is not an editable dashboard control. |
| **Read from MySQL** | Reads frame, event, and alert rows from configured MySQL when on; reads JSONL files when off. MySQL mode requires reachable MySQL and initialized tables. |
| **Detected object** | Filters frames to those with at least one detection matching a selected class. By default, every class present in the loaded frames is selected. Clearing all selected classes shows all frames. |
| **Frame range** | Limits visible frames to the selected inclusive frame-index range. The range is calculated after the object-class filter. It appears when there are matching frames. |

### Summary metrics

- **Indexed frames**: number of loaded frame records.
- **Frames with detections**: loaded frames whose detections list is non-empty.
- **Activity events**: number of loaded activity records.
- **Triggered alerts**: number of loaded alert records.

These totals describe the loaded dataset; the sidebar frame filters affect the frame table and image choices, not the metric totals.

### Frame index tab

The table lists matching frame index, frame time, detected object labels with confidence values, and `img_id` when an image exists. The **Select an image** menu contains only matching frames that have an image URL. Its label shows the frame number and image ID (or “local image” if no ID is present).

After selection, the page displays the annotated evidence image, the selected frame's detections, and its telemetry. With MySQL selected, the dashboard invokes `ImageRetrievalAgent` using that frame's `img_id`; the agent resolves the URL in `image_links`, downloads from S3 (or reads a local path), and returns image bytes. If the image row, object, credentials, or permissions are missing, the dashboard shows a retrieval error.

### Activity events tab

The **Activity type** multiselect filters events by activity; all available activity types are selected initially. The table displays the visible event fields except the full telemetry payload. Expanders show up to the latest eight visible events, including their evidence image when available and selected context such as coordinates, track ID, context class, pixel distance, and approaching status.

### Alerts tab

The **Severity** multiselect filters alerts; all available severities are selected initially. The table displays visible alert fields except the full telemetry payload. Expanders show up to the latest ten visible alerts, the evidence image when available, and rule/object/telemetry summary fields.

### Ask the flight assistant tab

This tab accepts a short natural-language question about the currently loaded records. It uses the local Ollama server and does not send the question or dashboard data to a hosted model service. The model is selected by backend configuration, not by a dashboard control.

| Control | What it does |
| --- | --- |
| **Your question** | Accepts a question about frames, detections, activity events, or alerts. |
| **Ask** | Runs the dashboard search tool and sends its top matching records to Ollama for a short answer. |

Before generation, the assistant routes the question through these local tools:

- **Dataset summary** returns loaded frame/event/alert totals, frame range, common activities and severities, detection observations by class, and unique tracked object counts by class.
- **Record search** ranks records across frames, events, and alerts by query-term overlap and returns up to four compact matches.
- **Filtered lookup** returns exact match counts plus a small sample for a class, activity, alert severity, or rule.
- **Aggregation** produces group counts, such as alert counts by severity or event counts by activity. Frame class statistics distinguish detection observations across frames from unique tracker IDs.
- **Frame lookup** retrieves the detections and telemetry for a requested frame number, plus events and alerts recorded at that frame.

These tools operate on the records currently loaded by the dashboard. They return a small evidence bundle rather than putting the whole dataset into Ollama's context. The tools are also exposed to Ollama for follow-up lookups; the agent allows at most two tool-call rounds before requesting a final response. Most questions can be answered from the initial tool results. The request caps generated output at 120 tokens, defaults to an 8,192-token context, and keeps the model loaded for ten minutes after use. If Ollama still reports a context overflow, the agent retries once without tool schemas or conversation history and with a compact evidence bundle.

Ollama must return JSON containing an answer, a confidence score from 0 to 1, and evidence IDs. The dashboard only shows the answer when the score is at least 0.7 and at least one cited ID points to a direct tool result. If no relevant records are found, the response cannot be parsed, confidence is below the threshold, or citations are missing or invalid, the dashboard shows a polite apology instead of a guessed answer. Confidence is the local model's estimate checked against the retrieved evidence and IDs; it is not a statistically calibrated probability. Requests for wall-clock periods such as “today” or “last week” are declined because the current records use video-relative times.

The assistant uses lexical matching, not a vector database. It is useful for questions that share terms with the records, such as “Which alerts involved a person?” or “What activity was reported near frame 120?” It can miss paraphrases with no overlapping words, and answers about the flight are limited to the records already loaded in this dashboard run. It does not inspect image pixels or infer details that are not recorded in detections, events, or alerts.

#### Ollama requirements

- The local Ollama service must be running and have at least one model installed.
- The default API address is `http://127.0.0.1:11434`. Override it with `OLLAMA_HOST` if needed.
- Set `OLLAMA_MODEL` in the backend environment to use a specific local model. If unset, the first model returned by Ollama's installed-model list is used.
- The assistant requests an 8,192-token context by default. Set `OLLAMA_NUM_CTX` in the backend environment to adjust it; larger contexts use more memory and can reduce generation speed.
- The model must support chat. It does not need Ollama native tool-calling support; dashboard record search runs locally before the chat request.
- When Streamlit runs inside Docker, `127.0.0.1` refers to the dashboard container. Set `OLLAMA_HOST` to a host address reachable from the container if Ollama runs on the host.

If Ollama cannot be reached, the dashboard reports the connection issue. If no model is installed and none is named in `OLLAMA_MODEL`, install/pull a model locally before asking a question.

## Troubleshooting image display

- **No image choices:** check the class and frame-range filters. Images are created only for frames with detections. In MySQL mode, confirm `frame_index.img_id` joins to a row in `image_links`.
- **MySQL connection error:** check `MYSQL_HOST`, database settings, MySQL service availability, and credentials. `MYSQL_HOST` should be only a hostname, such as `localhost` or a database service name.
- **S3 `NoCredentialsError`:** the Streamlit process cannot see AWS credentials. Ensure `.env` or the AWS credential chain is available to the process, and restart Streamlit after changing environment settings.
- **S3 access denied:** verify the AWS identity has `s3:GetObject` for the bucket/key. Processing also needs `s3:PutObject`.
- **Missing key/object:** verify the S3 bucket and region, and ensure the object has not been deleted. The stored URI has the form `s3://<bucket>/<prefix>/<img_id>/<filename>`.
- **MySQL frame rows but no mapping rows:** rerun processing through the persistence stage; it writes the frame and image mapping records together. Confirm SQL storage is enabled.

