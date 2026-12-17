# Drone Surveillance Pipeline

A configuration driven video processing prototype that combines frame aligned drone telemetry, YOLO object detection and tracking, explainable activity rules, evidence images, alerts, persistence, and a Streamlit dashboard. LangGraph coordinates the processing stages; the stages themselves use deterministic Python rules and YOLO inference rather than an LLM deciding what to do.

> **Project status:** This repository is a prototype, not an industrial or safety certified surveillance system. Activity labels and image space thresholds need calibration and validation on representative flights before operational use.

## What it does

1. Reads a video and either a JSON telemetry log or generates illustrative synthetic telemetry.
2. Aligns telemetry to video frames. When a known time offset and elapsed log times are available, it selects the nearest timestamp. Otherwise, it partitions the log proportionally and selects the middle record in each bucket.
3. Runs YOLO detection and BoT-SORT tracking on sampled frames.
4. Applies configured activity relationships and alert rules to detections and tracks.
5. Saves frame indexes, alerts, event records, and annotated evidence images.
6. Optionally persists evidence to S3 and records to MySQL.
7. Presents saved records in a Streamlit dashboard. The dashboard can also use a local Ollama model to answer questions about the currently loaded records using retrieval tools.

## Repository layout

```text
surveillance/       Pipeline stages, telemetry, activity, alerts, storage, dashboard assistant
main.py             CLI entry point
dashboard.py        Streamlit dashboard
config.yaml         Runtime configuration (edit paths and service settings for your machine)
models/             YOLO model weights
data/input/         Suggested location for video and telemetry inputs
data/output/        JSONL results and local evidence
docs/               Design and dashboard documentation
Dockerfile          Dashboard/processor image
docker-compose.yml  Dashboard service and on-demand processor service
```

## Requirements and setup

Python 3.10 or newer is required. The dependencies are declared in `pyproject.toml` and `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Edit `config.yaml` before running. Set `pipeline.video_path` to an accessible video and `pipeline.model_path` to a compatible YOLO weights file or model name. The checked-in configuration uses synthetic telemetry by default, so it does not need a log file. Synthetic coordinates are for demonstration only and are not real aircraft telemetry.

For real logs, set `telemetry.mode: file` and add `pipeline.logs_path`. Telemetry input must be a JSON list of records, an object containing `logs`, `data`, or `records`, or a Parrot style object with `details_headers` and `details_data`. Coordinate aliases `latitude`/`lat`, `longitude`/`lon`/`lng`, and `altitude`/`alt`/`altitude_m` are accepted. If the log contains elapsed `time` values, the pipeline can align by timestamp when it knows the video offset. Set `pipeline.video_start_offset_seconds` when automatic metadata alignment is unavailable. Otherwise it uses proportional alignment.

Then run the processor and dashboard:

```bash
python main.py --config config.yaml
streamlit run dashboard.py --server.address 0.0.0.0
```

The CLI defaults to `config.yaml`; the installed `surveillance` command is also available:

```bash
surveillance --config config.yaml
```

## Configuration guide

The main settings live in `config.yaml`:

| Section | Purpose |
| --- | --- |
| `pipeline` | Video, model, output directory, confidence/IoU thresholds, device, tracker, and frame stride |
| `telemetry` | `synthetic` or `file` mode and synthetic path settings |
| `activities` | Classes, relationship rules, pixel thresholds, and event labels |
| `alerts` | Class-based detection or consecutive-frame alert rules |
| `storage` | Local or AWS evidence and artifact storage |
| `database` | Optional MySQL connection and table settings |

Activity thresholds such as `proximity_px` operate in image pixels. They are camera and resolution dependent. Rule class names must exist in the selected model's labels. The repository's sample configuration includes common COCO classes; custom classes such as roads or ponds require model weights that can detect those classes and corresponding relationship configuration.

## Output

The processor writes to `pipeline.output_dir` (default `data/output`):

- `frames.jsonl`: one record per video frame, with detections, aligned telemetry, sampling status, and optional evidence references.
- `events.jsonl`: estimated activity events.
- `alerts.jsonl`: triggered alerts.
- `synthetic_telemetry.json`: generated telemetry when synthetic mode is enabled.
- `evidence/`: annotated JPEGs for frames with detections (or the configured `storage.local_dir`).

The pipeline may also write individual JSON artifacts to the configured storage backend. See [Dashboard and image retrieval](docs/dashboard-and-image-retrieval.md) for the image and MySQL data path.

## Storage configuration

Local storage is the simplest development mode. Set `storage.backend: local` to keep evidence and JSON artifacts on disk. For AWS, set `storage.backend: aws`, provide the bucket name without surrounding whitespace, set its actual region, and ensure the AWS SDK has credentials with the required S3 permissions. Never commit access keys.

To enable MySQL, set `database.enabled: true`, configure the host/user/database values, and provide the password through the environment variable named by `database.password_env` (default `MYSQL_PASSWORD`). Use `.env` locally and keep it out of source control. Database tables are initialized by the processor. The dashboard can read MySQL or local JSONL output.

The repository's `config.yaml` contains machine-specific paths and service values. Review every setting before use; do not assume its configured video, bucket, region, or database is valid in another environment.

## Dashboard assistant

The dashboard's question answering feature uses Ollama configured through backend environment settings such as `OLLAMA_HOST` and `OLLAMA_MODEL`. It searches the records already loaded by the dashboard and sends compact matching evidence to the local model. An Ollama server and a pulled model are needed to use this feature. This assistant is separate from the video-processing LangGraph.

## Docker

After preparing `config.yaml` and `.env`, start the dashboard:

```bash
docker compose up -d --build dashboard
```

Run processing on demand:

```bash
docker compose --profile processing run --rm processor
```

The Compose file mounts `data/`, `models/`, and `config.yaml`; place inputs and weights in those mounted paths or update the configuration. Put authentication and network access controls in front of Streamlit before exposing it beyond a trusted network.

## Architecture

```text
Video + JSON telemetry/config
             │
             ▼
      Telemetry agent
  load and align per frame
             │
             ▼
 Detection + tracking agent ───► YOLO / BoT-SORT
             │
             ├──► Activity rules and alert rules
             ├──► Annotated evidence images
             └──► Frame index and live SQL writes
                         │
                         ▼
                 Evidence + persistence
                  ├── local files / S3
                  └── MySQL (optional)
                         │
                         ▼
                  Streamlit dashboard
                  └── optional local Ollama Q&A
```

LangGraph runs the ordered processing stages: telemetry → detection/tracking → activity → evidence → persistence. The assistant's retrieval tools run in the dashboard and are not processing graph nodes.

## Checks and limitations

`test_connections.py` checks configured MySQL and S3 connectivity without changing remote data. It does not validate detection quality or activity accuracy. This documentation does not claim a successful end-to-end run or dynamic/emergency scenario test; perform and record those checks with representative video, logs, and reachable services before deployment.

Important current limits include image-pixel rather than world-coordinate activity reasoning, possible timestamp alignment uncertainty, model-dependent classes, and alert logic that depends on track IDs. There is no claim of emergency response delivery or safety-grade detection. See the [shareable DOCX report](docs/project-report.docx), [HTML report](docs/project-report.html), or [Markdown source](docs/project-report.md) for design choices, assumptions, evidence limits, and proposed next steps.
