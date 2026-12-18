"""Frame, event, and security-alert dashboard."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from surveillance.config import load_config
from surveillance.dashboard_assistant import DashboardAssistantAgent
from surveillance.image_retrieval import ImageRetrievalAgent
from surveillance.storage import EventStore


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _json_value(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _show_evidence_image(image_ref: str, caption: str, store: EventStore) -> bool:
    if not image_ref:
        return False
    try:
        if image_ref.startswith("s3://"):
            image_bytes = ImageRetrievalAgent(store).get_image_from_url(image_ref)
            st.image(image_bytes, caption=caption, use_container_width=True)
        elif image_ref.startswith(("http://", "https://")):
            st.image(image_ref, caption=caption, use_container_width=True)
        else:
            image_path = Path(image_ref)
            if not image_path.is_file():
                return False
            st.image(str(image_path), caption=caption, use_container_width=True)
        return True
    except Exception as exc:
        st.warning(f"Could not retrieve evidence image: {exc}")
        return False


st.set_page_config(page_title="Drone Security Analyst", page_icon="🛡️", layout="wide")
st.title("🛡️ Drone Security Analyst")
st.caption("Searchable video frames, detected objects, telemetry, and rule triggered alerts.")

config_path = Path("config.yaml")
output_dir = Path("data/output")
config = load_config(config_path) if config_path.exists() else None
use_mysql = st.sidebar.toggle(
    "Data source: Local / Server (MySQL)", value=bool(config and config.get("database", {}).get("enabled", False)),
    help="Enabled uses the server MySQL database. Disabled reads local JSONL results.")

frames, events, alerts = [], [], []
store = None
if config:
    store = EventStore(config)
if use_mysql:
    if config is None:
        st.error(f"Config not found: {config_path}")
        st.stop()
    try:
        db_frames, db_events, db_alerts = store.load_dashboard_data()
        frames = [{**row, "detections": _json_value(row.get("detections")),
                   "telemetry": _json_value(row.get("telemetry")),
                   "frame_time": row.get("frame_time"),
                   "image_url": row.get("resolved_image_url", row.get("image_url")),
                   "img_id": row.get("img_id")}
                  for row in db_frames]
        events = [_json_value(row.get("data")) for row in db_events]
        alerts = [_json_value(row.get("data")) for row in db_alerts]
    except Exception as exc:
        st.error(f"Could not read MySQL: {exc}")
        st.stop()
else:
    frames = _read_jsonl(output_dir / "frames.jsonl")
    events = _read_jsonl(output_dir / "events.jsonl")
    alerts = _read_jsonl(output_dir / "alerts.jsonl")

if not frames and not events and not alerts:
    st.info("No results yet. Run `python main.py --config config.yaml` to process a video.")
    st.stop()

metric_cols = st.columns(4)
metric_cols[0].metric("Indexed frames", len(frames))
metric_cols[1].metric("Frames with detections", sum(bool(row.get("detections")) for row in frames))
metric_cols[2].metric("Activity events", len(events))
metric_cols[3].metric("Triggered alerts", len(alerts))

frame_df = pd.DataFrame(frames)
event_df = pd.DataFrame(events)
alert_df = pd.DataFrame(alerts)
all_classes = sorted({d.get("class_name", "") for row in frames for d in (row.get("detections") or []) if d.get("class_name")})
selected_classes = st.sidebar.multiselect("Detected object", all_classes, default=all_classes)
if frame_df.empty:
    filtered_frames = frame_df
else:
    filtered_frames = frame_df[frame_df["detections"].apply(
        lambda ds: not selected_classes or any(d.get("class_name") in selected_classes for d in (ds or [])))]
    if "frame_index" in filtered_frames and len(filtered_frames):
        lo, hi = int(filtered_frames.frame_index.min()), int(filtered_frames.frame_index.max())
        if lo < hi:
            frame_range = st.sidebar.slider("Frame range", lo, hi, (lo, hi))
            filtered_frames = filtered_frames[filtered_frames.frame_index.between(*frame_range)]
        else:
            st.sidebar.caption(f"Frame range: {lo} (only one frame matches)")

frame_tab, event_tab, alert_tab, assistant_tab = st.tabs(
    ["Frame index", "Activity events", "Alerts", "Ask the flight assistant"])
with frame_tab:
    st.subheader("Frame by frame index")
    if filtered_frames.empty:
        st.info("No indexed frames match these filters.")
    else:
        view = filtered_frames.copy()
        view["objects"] = view["detections"].apply(lambda ds: ", ".join(
            f"{d.get('class_name')} ({d.get('confidence', 0):.2f})" for d in (ds or [])) or "—")
        st.dataframe(view[[c for c in ("frame_index", "frame_time", "objects", "img_id") if c in view]],
                     use_container_width=True, hide_index=True)
        st.markdown("#### View frame image")
        image_rows = filtered_frames[filtered_frames["image_url"].notna()].reset_index(drop=True)
        if image_rows.empty:
            st.info("No images match the current filters.")
        else:
            choice = st.selectbox(
                "Select an image",
                range(len(image_rows)),
                format_func=lambda i: (
                    f"Frame {image_rows.iloc[i].get('frame_index')} · "
                    f"{image_rows.iloc[i].get('img_id') or 'local image'}"
                ),
            )
            selected = image_rows.iloc[choice]
            try:
                if use_mysql and selected.get("img_id") and store:
                    image_bytes = ImageRetrievalAgent(store).get_image(str(selected["img_id"]))
                    st.image(image_bytes, caption=f"Frame {selected.get('frame_index')} · {selected.get('img_id')}",
                             use_container_width=True)
                else:
                    image_ref = str(selected.get("image_url", ""))
                    if image_ref.startswith("s3://") and store:
                        image_ref = store.preview_url(image_ref) or image_ref
                    local_image = Path(image_ref) if not image_ref.startswith(("http://", "https://")) else None
                    if local_image and local_image.is_file():
                        st.image(str(local_image), caption=f"Frame {selected.get('frame_index')}",
                                 use_container_width=True)
                    elif image_ref.startswith(("http://", "https://")):
                        st.image(image_ref, caption=f"Frame {selected.get('frame_index')}",
                                 use_container_width=True)
                    else:
                        st.error(f"Image could not be found for {selected.get('img_id')}.")
                col_meta, _ = st.columns([1, 1])
                col_meta.write("**Objects**")
                col_meta.json(selected.get("detections", []))
                col_meta.write("**Telemetry**")
                col_meta.json(selected.get("telemetry", {}))
            except Exception as exc:
                st.error(f"Could not retrieve image {selected.get('img_id')}: {exc}")

with event_tab:
    st.subheader("Activity events")
    if event_df.empty:
        st.info("No activity events were produced.")
    else:
        activities = sorted(event_df.activity.dropna().unique())
        chosen = st.multiselect("Activity type", activities, default=activities, key="activity_filter")
        visible = event_df[event_df.activity.isin(chosen)]
        st.dataframe(visible.drop(columns=["telemetry"], errors="ignore"), use_container_width=True, hide_index=True)
        for _, row in visible.tail(8).iloc[::-1].iterrows():
            with st.expander(f"{row.get('event_time')} · {row.get('activity')} · frame {row.get('frame_index')}"):
                image_ref = str(row.get("image_url", ""))
                _show_evidence_image(image_ref, f"Frame {row.get('frame_index')}", store)
                st.json({k: row.get(k) for k in ("latitude", "longitude", "altitude", "track_id", "context_class", "distance_px", "approaching")})

with alert_tab:
    st.subheader("Security and safety alerts")
    if alert_df.empty:
        st.info("No rules triggered for this video.")
    else:
        severities = sorted(alert_df.severity.dropna().unique())
        selected_severity = st.multiselect("Severity", severities, default=severities)
        visible_alerts = alert_df[alert_df.severity.isin(selected_severity)]
        st.dataframe(visible_alerts.drop(columns=["telemetry"], errors="ignore"),
                     use_container_width=True, hide_index=True)
        for _, row in visible_alerts.tail(10).iloc[::-1].iterrows():
            with st.expander(f"{row.get('severity', 'info').upper()} · {row.get('message')} · "
                             f"{row.get('alert_time')} · frame {row.get('frame_index')}"):
                image_ref = str(row.get("image_url", ""))
                _show_evidence_image(image_ref, f"Frame {row.get('frame_index')}", store)
                st.json({k: row.get(k) for k in ("rule_id", "class_name", "track_id", "latitude", "longitude", "altitude")})

with assistant_tab:
    st.subheader("Flight assistant")
    st.caption("Ask about the agent pipeline or loaded flight data. Follow-up questions keep the conversation context.")
    if "flight_assistant_messages" not in st.session_state:
        st.session_state["flight_assistant_messages"] = []
    for message in st.session_state["flight_assistant_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask about the agents, frames, events, or alerts…", key="flight_assistant_input")
    if question:
        st.session_state["flight_assistant_messages"].append({"role": "user", "content": question})
        try:
            with st.spinner("The flight assistant is thinking…"):
                agent_context_path = Path("Agent_statements.txt")
                agent_context = agent_context_path.read_text(encoding="utf-8") if agent_context_path.exists() else ""
                assistant = DashboardAssistantAgent(frames, events, alerts, agent_context=agent_context)
                history = st.session_state["flight_assistant_messages"][:-1]
                answer, used_model = assistant.ask(question, history=history)
            st.session_state["flight_assistant_messages"].append({"role": "assistant", "content": answer})
            st.session_state["flight_assistant_model"] = used_model
        except Exception as exc:
            error = f"Could not answer with Ollama: {exc}"
            st.session_state["flight_assistant_messages"].append({"role": "assistant", "content": error})
        st.rerun()
    if st.session_state.get("flight_assistant_model"):
        st.caption(f"Local model: {st.session_state['flight_assistant_model']}")
