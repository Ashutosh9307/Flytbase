"""Local Ollama assistant with bounded tools over dashboard data."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv


_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOP_WORDS = {
    "a", "an", "and", "are", "about", "did", "do", "does", "for", "from",
    "give", "has", "have", "how", "in", "is", "it", "me", "of", "on", "or",
    "please", "show", "tell", "that", "the", "there", "these", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "with",
}
_APOLOGY = (
    "Sorry, I can’t answer that accurately from the available dashboard data. "
    "Please try asking about the loaded frames, activity events, or alerts."
)
_TOOLS = [
    {"type": "function", "function": {
        "name": "dataset_summary",
        "description": "Get exact counts, frame range, detection observations and unique tracked object counts, activity totals, and alert severity totals for the currently loaded dashboard data.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "search_records",
        "description": "Search frame, activity-event, and alert records by keywords. Returns a bounded top-k result and total match count.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "source": {"type": "string", "enum": ["all", "frames", "events", "alerts"]},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "filter_records",
        "description": "Filter loaded records by an exact class, activity, alert severity, or alert rule and return exact counts with a small sample.",
        "parameters": {"type": "object", "properties": {
            "source": {"type": "string", "enum": ["frames", "events", "alerts"]},
            "field": {"type": "string", "enum": ["class_name", "activity", "severity", "rule_id"]},
            "value": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        }, "required": ["source", "field", "value"]},
    }},
    {"type": "function", "function": {
        "name": "aggregate_records",
        "description": "Calculate exact grouped counts over all currently loaded records, including classes, activities, and alert severities.",
        "parameters": {"type": "object", "properties": {
            "source": {"type": "string", "enum": ["frames", "events", "alerts"]},
            "group_by": {"type": "string", "enum": ["class_name", "detection_total", "has_detection", "activity", "primary_class", "severity", "rule_id"]},
        }, "required": ["source", "group_by"]},
    }},
    {"type": "function", "function": {
        "name": "get_frame",
        "description": "Get the detections and telemetry for one frame, plus activity events and alerts recorded at that frame index.",
        "parameters": {"type": "object", "properties": {
            "frame_index": {"type": "integer"},
        }, "required": ["frame_index"]},
    }},
]


class DashboardAssistantAgent:
    """Run focused data tools, then ask Ollama for a concise evidence-based answer."""

    def __init__(self, frames: list[dict[str, Any]], events: list[dict[str, Any]],
                 alerts: list[dict[str, Any]], agent_context: str = ""):
        load_dotenv()
        self.datasets = {"frames": frames, "events": events, "alerts": alerts}
        self.agent_context = agent_context.strip()
        self.model = os.getenv("OLLAMA_MODEL", "").strip()
        self.host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

    def ask(self, question: str, history: list[dict[str, str]] | None = None) -> tuple[str, str]:
        question = question.strip()
        if not question:
            raise ValueError("Enter a question first.")
        if not self._is_technical_query(question) and not any(
                self._is_technical_query(item.get("content", ""))
                for item in (history or [])[-4:] if item.get("role") == "user"):
            return self._ask_general(question, history), self.model
        direct_alert_answer = self._answer_alert_class_question(question)
        if direct_alert_answer is not None:
            return direct_alert_answer, self.model
        evidence, _ = self._run_tools(question)
        if self.agent_context:
            evidence.append({"tool": "agent_context", "evidence_id": "agent_context",
                             "context": self.agent_context})
        if self._unsupported_time_question(question):
            return _APOLOGY, self.model
        if not self.model:
            self.model = self._first_installed_model(self.host)
        try:
            num_ctx = max(2048, min(131072, int(os.getenv("OLLAMA_NUM_CTX", "8192"))))
        except ValueError:
            num_ctx = 8192

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the dashboard user's question using only the supplied tool results. "
                    "You may also explain the surveillance agent pipeline from the provided agent context; "
                    "clearly distinguish pipeline design facts from facts observed in this flight's data. "
                    "Use the available tools when the supplied evidence does not directly answer the question. "
                    "Do not infer facts that are absent from the results. If the requested fact is not supported, "
                    "return low confidence. Keep the answer to one or two short sentences (60 words maximum). "
                    "Return only JSON with keys: answer (string), confidence (number from 0 to 1), and "
                    "evidence_ids (array of IDs from tool results that support the answer). Confidence must "
                    "reflect whether evidence directly answers the question, not how plausible a guess is. "
                    "For distinct object/person counts, use unique track counts; use detection observations only "
                    "when asked how many detections or observations there were. Search results may be a sample: "
                    "never claim a list is complete when the tool reports more matches than it returned."
                ),
            },
            {
                "role": "user",
                "content": f"Agent context:\n{self.agent_context or 'No agent description supplied.'}\n\n"
                           f"Question: {question}\n\nInitial tool results:\n"
                           f"{json.dumps(evidence, ensure_ascii=False, default=str)}",
            },
        ]
        for item in (history or [])[-8:]:
            role = item.get("role")
            content = item.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.insert(-1, {"role": role, "content": content})
        request_body = {
            "model": self.model,
            "messages": messages,
            "tools": _TOOLS,
            "format": "json",
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.0, "num_predict": 120, "num_ctx": num_ctx},
        }
        for _ in range(2):
            response = self._request_with_context_fallback(request_body, evidence, question)
            message = response.get("message", {})
            calls = message.get("tool_calls") or []
            if not calls:
                return self._validated_answer(message.get("content", ""), evidence, question)
            messages.append(message)
            for call in calls:
                function = call.get("function", {})
                tool_result = self._execute_tool(function.get("name", ""), function.get("arguments", {}))
                evidence.append(tool_result)
                messages.append({
                    "role": "tool",
                    "tool_name": function.get("name", "unknown"),
                    "content": json.dumps(tool_result, ensure_ascii=False, default=str),
                })
        # Once the bounded tool calls are complete, request the final concise answer.
        request_body.pop("tools", None)
        response = self._request_with_context_fallback(request_body, evidence, question)
        return self._validated_answer(response.get("message", {}).get("content", ""), evidence, question)

    def _ask_general(self, question: str, history: list[dict[str, str]] | None) -> str:
        """Handle ordinary conversation without dashboard tools or evidence formatting."""
        if not self.model:
            self.model = self._first_installed_model(self.host)
        try:
            num_ctx = max(2048, min(131072, int(os.getenv("OLLAMA_NUM_CTX", "8192"))))
        except ValueError:
            num_ctx = 8192
        messages = [{"role": "system", "content": (
            "You are a friendly, conversational chatbot for a drone surveillance dashboard. "
            "Respond naturally to greetings, general questions, and casual conversation. "
            "Keep replies clear and appropriately brief. Do not claim you inspected flight data "
            "or performed actions unless a technical query supplied that evidence."
        )}]
        for item in (history or [])[-12:]:
            role, content = item.get("role"), item.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": question})
        response = self._request("/api/chat", {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.7, "num_predict": 300, "num_ctx": num_ctx},
        })
        answer = str(response.get("message", {}).get("content", "")).strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty response. Check that the selected model is running.")
        return answer

    @staticmethod
    def _is_technical_query(question: str) -> bool:
        """Route dashboard, agent, or flight-data questions through evidence tools."""
        return bool(re.search(
            r"\b(agent|pipeline|surveillance|drone|flight|video|frame|detection|detected|"
            r"object|track|telemetry|latitude|longitude|altitude|alert|activity|event|"
            r"mysql|database|record|evidence|image|yolo|model|ollama|data|dashboard)\b",
            question.lower(),
        ))

    def _answer_alert_class_question(self, question: str) -> str | None:
        """Answer straightforward alert/class lookups from alert rows directly."""
        text = question.lower()
        if "alert" not in text or not re.search(r"\b(person|people|human|humans)\b", text):
            return None

        alerts = self.datasets["alerts"]
        if not alerts:
            return "No alert records are loaded in the dashboard."

        person_alerts = []
        for alert in alerts:
            if not isinstance(alert, dict):
                continue
            searchable = " ".join(str(alert.get(field, "")) for field in (
                "class_name", "message", "rule_id", "primary_class",
            )).lower().replace("_", " ")
            if re.search(r"\b(person|people|human|humans)\b", searchable):
                person_alerts.append(alert)

        if not person_alerts:
            return "No loaded alert records involve a person."

        descriptions = []
        for alert in person_alerts[:5]:
            rule = str(alert.get("rule_id") or "unnamed rule")
            severity = str(alert.get("severity") or "severity not recorded")
            frame = alert.get("frame_index")
            message = str(alert.get("message") or "").strip()
            detail = f"{rule} ({severity} severity)"
            if frame is not None:
                detail += f" at frame {frame}"
            if message and message.lower() != rule.lower():
                detail += f": {message}"
            descriptions.append(detail)

        answer = "Person related alert" if len(person_alerts) == 1 else "Person related alerts"
        answer += ": " + "; ".join(descriptions)
        if len(person_alerts) > len(descriptions):
            answer += f". Showing {len(descriptions)} of {len(person_alerts)} matching alerts."
        else:
            answer += "."
        return answer

    def _request_with_context_fallback(self, body: dict[str, Any],
                                       evidence: list[dict[str, Any]],
                                       question: str) -> dict[str, Any]:
        try:
            return self._request("/api/chat", body)
        except RuntimeError as exc:
            if "context" not in str(exc).lower():
                raise
        # Retry once with no function schemas or accumulated tool-call history.
        compact_evidence = self._compact_evidence(evidence)
        compact_body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": (
                    "Answer only from the evidence. Return JSON with answer, confidence from 0 to 1, "
                    "and evidence_ids. If unsupported, use low confidence. Keep the answer brief."
                )},
                {"role": "user", "content": f"Question: {question}\nEvidence: {compact_evidence}"},
            ],
            "format": "json",
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.0, "num_predict": 100,
                        "num_ctx": body.get("options", {}).get("num_ctx", 8192)},
        }
        try:
            return self._request("/api/chat", compact_body)
        except RuntimeError as exc:
            if "context" in str(exc).lower():
                return {"message": {"content": ""}}
            raise

    @staticmethod
    def _compact_evidence(evidence: list[dict[str, Any]]) -> str:
        compact = []
        for item in evidence:
            name = item.get("tool")
            if name == "dataset_summary":
                keep = {key: item.get(key) for key in (
                    "evidence_id", "counts", "frame_index_range", "unique_tracked_objects_by_class",
                    "event_counts_by_activity", "alert_counts_by_severity") if key in item}
            elif name == "search_records":
                keep = {"evidence_id": item.get("evidence_id"),
                        "matched_records": item.get("matched_records"),
                        "top_matches": item.get("top_matches", [])[:2]}
            elif name == "filter_records":
                keep = {key: value for key, value in item.items() if key != "returned_records"}
                keep["returned_records"] = item.get("returned_records", [])[:2]
            elif name == "get_frame":
                keep = {key: item.get(key) for key in (
                    "evidence_id", "record", "detection_counts_by_class", "event_count", "alert_count")
                        if key in item}
                keep["events"] = item.get("events", [])[:2]
                keep["alerts"] = item.get("alerts", [])[:2]
            else:
                keep = item
            compact.append(keep)
        text = json.dumps(compact, ensure_ascii=False, default=str)
        while len(text) > 5000:
            shortened = False
            for item in reversed(compact):
                for key in ("top_matches", "returned_records", "events", "alerts"):
                    if isinstance(item.get(key), list) and len(item[key]) > 1:
                        item[key].pop()
                        shortened = True
                        break
                if shortened:
                    break
            if not shortened:
                # Keep the compact summary and the first relevant result only.
                compact = compact[:2]
                text = json.dumps(compact, ensure_ascii=False, default=str)
                break
            text = json.dumps(compact, ensure_ascii=False, default=str)
        return text

    def _validated_answer(self, content: str, evidence: list[dict[str, Any]],
                          question: str) -> tuple[str, str]:
        parsed = self._parse_answer(content)
        if parsed is None:
            return self._fallback_answer(question, evidence), self.model
        answer, confidence, cited_ids = parsed
        valid_ids = self._collect_evidence_ids(evidence)
        if confidence < 0.7 or not answer or not cited_ids or not set(cited_ids) <= valid_ids:
            return self._fallback_answer(question, evidence), self.model
        direct_ids = {item for item in valid_ids
                      if item.startswith(("aggregate:", "filter:", "frame:", "event:", "alert:"))}
        if not direct_ids.intersection(cited_ids) and cited_ids != ["dataset_summary"] \
                and "agent_context" not in cited_ids:
            return self._fallback_answer(question, evidence), self.model
        return answer, self.model

    def _fallback_answer(self, question: str, evidence: list[dict[str, Any]]) -> str:
        """Render a concise answer from structured results if the model format fails."""
        filters = [item for item in evidence if item.get("tool") == "filter_records"]
        for item in reversed(filters):
            source = item.get("source", "records")
            filter_spec = item.get("filter", {})
            field = str(filter_spec.get("field", "record"))
            value = str(filter_spec.get("value", ""))
            count = int(item.get("exact_match_count", item.get("matching_frame_count", 0)))
            if count == 0:
                return f"No loaded {source} matched {field} '{value}'."

            if source == "frames" and field == "class_name":
                tracks = item.get("unique_track_count")
                observations = item.get("detection_observation_count")
                if tracks is not None:
                    return (f"There are {tracks} uniquely tracked {value} object(s) across {count} frame(s), "
                            f"with {observations} detection observations.")

            records = [entry.get("record", {}) for entry in item.get("returned_records", [])]
            details = [self._describe_record(source, record) for record in records]
            details = [detail for detail in details if detail]
            noun = {"alerts": "alert", "events": "event", "frames": "frame"}.get(source, "record")
            if details:
                sample = "; ".join(details[:4])
                more = f" Showing {min(len(details), 4)} of {count}." if count > len(details) else "."
                return f"Found {count} matching {noun}(s): {sample}{more}"
            return f"Found {count} matching {noun}(s) in the loaded dashboard data."

        for item in reversed(evidence):
            if item.get("tool") == "aggregate_records":
                counts = item.get("group_counts", {})
                if (re.search(r"\b(how many|count|number|total)\b", question.lower())
                        and " by " not in f" {question.lower()} "
                        and "record_count" in item):
                    return f"There are {item['record_count']} loaded {item.get('source')} record(s)."
                if counts:
                    rendered = ", ".join(f"{name}: {count}" for name, count in counts.items())
                    return f"Loaded {item.get('source')} grouped by {item.get('group_by')}: {rendered}."
                if "detection_observation_count" in item:
                    return (f"There are {item['detection_observation_count']} detection observations and "
                            f"{item.get('unique_tracked_object_count', 0)} uniquely tracked objects.")

            if item.get("tool") == "get_frame":
                frame = item.get("record") or {}
                detections = frame.get("detections", [])
                telemetry = frame.get("telemetry") or {}
                if any(term in question.lower() for term in ("where", "location", "coordinate", "latitude", "longitude")):
                    latitude = telemetry.get("latitude", telemetry.get("lat"))
                    longitude = telemetry.get("longitude", telemetry.get("lon", telemetry.get("lng")))
                    altitude = telemetry.get("altitude", telemetry.get("alt", telemetry.get("altitude_m")))
                    if latitude is not None and longitude is not None:
                        result = (f"Frame {frame.get('frame_index')} telemetry: "
                                  f"latitude {latitude}, longitude {longitude}")
                        if altitude is not None:
                            result += f", altitude {altitude}"
                        return result + "."
                labels = ", ".join(str(row.get("class_name", "object")) for row in detections)
                if labels:
                    return f"Frame {frame.get('frame_index')} contains: {labels}."
                if frame:
                    return f"Frame {frame.get('frame_index')} has no recorded detections."

            if item.get("tool") == "search_records":
                matches = item.get("top_matches", [])
                details = []
                for match in matches:
                    detail = self._describe_record(match.get("source", ""), match.get("record", {}))
                    if detail:
                        details.append(detail)
                if details:
                    total = int(item.get("matched_records", len(details)))
                    return (f"Relevant loaded records ({total} match(es)): "
                            + "; ".join(details[:4]) + ".")

        if any(self.datasets.values()):
            return "I couldn't find a matching record in the currently loaded dashboard data."
        return "No flight records are loaded in the dashboard."

    @staticmethod
    def _describe_record(source: str, record: dict[str, Any]) -> str:
        if not isinstance(record, dict):
            return ""
        if source == "alerts":
            rule = record.get("rule_id", "alert")
            severity = record.get("severity")
            frame = record.get("frame_index")
            message = record.get("message")
            pieces = [str(rule)]
            if severity:
                pieces.append(f"{severity} severity")
            if frame is not None:
                pieces.append(f"frame {frame}")
            if message and str(message) != str(rule):
                pieces.append(str(message))
            return f"{pieces[0]} ({', '.join(pieces[1:])})" if len(pieces) > 1 else pieces[0]
        if source == "events":
            activity = record.get("activity", "activity")
            frame = record.get("frame_index")
            context = record.get("context_class")
            detail = str(activity)
            if context:
                detail += f" with {context}"
            if frame is not None:
                detail += f" at frame {frame}"
            return detail
        if source == "frames":
            frame = record.get("frame_index")
            detections = record.get("detections", [])
            labels = ", ".join(str(row.get("class_name", "object")) for row in detections)
            return f"frame {frame}: {labels}" if labels else f"frame {frame}"
        return ""

    def _execute_tool(self, name: str, arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return {"tool": name, "error": "Invalid JSON arguments."}
        if not isinstance(arguments, dict):
            return {"tool": name, "error": "Tool arguments must be an object."}
        source = str(arguments.get("source", "all"))
        if name == "dataset_summary":
            return self.dataset_summary_tool()
        if name == "search_records":
            return self.search_records_tool(
                str(arguments.get("query", "")),
                source=source if source in {"all", *self.datasets} else "all",
                top_k=min(5, max(1, int(arguments.get("top_k", 4)))),
            )
        if name == "filter_records":
            field = str(arguments.get("field", ""))
            if source not in self.datasets or field not in {
                "class_name", "activity", "severity", "rule_id"
            }:
                return {"tool": name, "error": "Unsupported source or filter field."}
            return self.filter_records_tool(
                source, field, str(arguments.get("value", "")),
                limit=min(10, max(1, int(arguments.get("limit", 5)))),
            )
        if name == "aggregate_records":
            group_by = str(arguments.get("group_by", ""))
            if source not in self.datasets or group_by not in {
                "class_name", "detection_total", "has_detection", "activity",
                "primary_class", "severity", "rule_id",
            }:
                return {"tool": name, "error": "Unsupported source or aggregation field."}
            return self.aggregate_records_tool(source, group_by)
        if name == "get_frame":
            try:
                frame_index = int(arguments["frame_index"])
            except (KeyError, TypeError, ValueError):
                return {"tool": name, "error": "A valid frame_index is required."}
            return self.get_frame_tool(frame_index) or {
                "evidence_id": f"frame:{frame_index}", "tool": name,
                "error": "No frame, event, or alert exists at that index in the loaded data.",
            }
        return {"tool": name or "unknown", "error": "Tool is not available."}

    def _run_tools(self, question: str) -> tuple[list[dict[str, Any]], bool]:
        """Route a question through bounded summary/search/filter/aggregate tools."""
        results: list[dict[str, Any]] = [self.dataset_summary_tool()]
        relevant = False
        count_question = bool(re.search(
            r"\b(how many|count|number|total|most|least|frequency|breakdown|distribution)\b",
            question.lower(),
        ))
        overview_question = bool(re.search(r"\b(summary|summarize|overview)\b", question.lower()))

        frame_match = re.search(r"\bframe\s*#?\s*(\d+)\b", question.lower())
        frame_record = None
        if frame_match:
            frame_record = self.get_frame_tool(int(frame_match.group(1)))
            if frame_record:
                results.append(frame_record)
                relevant = True

        source = self._source_for_question(question)
        if frame_match:
            # get_frame_tool includes exact detections, events, and alerts for this frame.
            relevant = frame_record is not None
        elif count_question:
            group_by = self._group_for_question(question, source)
            aggregate = self.aggregate_records_tool(source, group_by)
            results.append(aggregate)
            relevant = True
            filter_spec = self._filter_for_question(question, source)
            if filter_spec:
                field, value = filter_spec
                filtered = self.filter_records_tool(source, field, value, limit=5)
                results.append(filtered)
                relevant = bool(filtered.get("exact_match_count", 0)) or bool(
                    filtered.get("matching_frame_count", 0)) or relevant
        elif not frame_record:
            search = self.search_records_tool(question, source="all", top_k=4)
            results.append(search)
            relevant = bool(search["matched_records"])
            filter_spec = self._filter_for_question(question, source)
            if filter_spec:
                field, value = filter_spec
                filtered = self.filter_records_tool(source, field, value, limit=5)
                results.append(filtered)
                relevant = relevant or bool(filtered.get("exact_match_count", 0)) or bool(
                    filtered.get("matching_frame_count", 0))

        if overview_question:
            relevant = True
        # The current evidence has video-relative event times, not wall-clock
        # timestamps, so reject requests that imply an unsupported date range.
        if self._unsupported_time_question(question):
            relevant = False
        return results, relevant

    @staticmethod
    def _unsupported_time_question(question: str) -> bool:
        return bool(re.search(
            r"\b(today|yesterday|last\s+(hour|day|week|month)|this\s+(week|month)|"
            r"last\s+\d+\s+(minutes?|hours?|days?|weeks?)|past\s+\d+\s+(minutes?|hours?|days?|weeks?))\b|"
            r"\b(since|before|after)\s+20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b",
            question.lower(),
        ))

    def dataset_summary_tool(self) -> dict[str, Any]:
        frames = self.datasets["frames"]
        events = self.datasets["events"]
        alerts = self.datasets["alerts"]
        frame_numbers = [self._frame_number(row) for row in frames]
        frame_numbers = [number for number in frame_numbers if number >= 0]
        object_counts: Counter[str] = Counter()
        object_tracks: dict[str, set[str]] = {}
        for frame in frames:
            for detection in frame.get("detections") or []:
                class_name = str(detection.get("class_name", "unknown"))
                object_counts[class_name] += 1
                track_id = detection.get("track_id")
                if track_id is not None:
                    object_tracks.setdefault(class_name, set()).add(str(track_id))
        activity_counts = Counter(str(row.get("activity", "unknown")) for row in events)
        severity_counts = Counter(str(row.get("severity", "unknown")) for row in alerts)
        return {
            "evidence_id": "dataset_summary",
            "tool": "dataset_summary",
            "counts": {"frames": len(frames), "activity_events": len(events), "alerts": len(alerts)},
            "frame_index_range": [min(frame_numbers), max(frame_numbers)] if frame_numbers else None,
            "detection_observation_counts_by_class": dict(object_counts.most_common(15)),
            "unique_tracked_objects_by_class": {
                name: len(object_tracks.get(name, set())) for name, _ in object_counts.most_common(15)
            },
            "event_counts_by_activity": dict(activity_counts.most_common(15)),
            "alert_counts_by_severity": dict(severity_counts),
        }

    def search_records_tool(self, query: str, source: str = "all", top_k: int = 4) -> dict[str, Any]:
        terms = self._normalized_terms(query)
        ranked: list[tuple[int, int, str, dict[str, Any]]] = []
        order = 0
        sources = self.datasets if source == "all" else {source: self.datasets.get(source, [])}
        for dataset_name, rows in sources.items():
            for row in sorted(rows, key=self._frame_number, reverse=True):
                order += 1
                record = {"source": dataset_name, **row}
                searchable = json.dumps(record, ensure_ascii=False, default=str).lower()
                words = self._normalized_terms(searchable)
                score = sum(1 for term in terms if term in words)
                if score:
                    ranked.append((score, -order, dataset_name, record))
        ranked.sort(reverse=True, key=lambda item: (item[0], item[1]))
        matches = []
        for score, _, dataset_name, record in ranked[:max(1, min(top_k, 5))]:
            evidence_id = self._evidence_id(dataset_name, record)
            matches.append({
                "evidence_id": evidence_id,
                "source": dataset_name,
                "score": score,
                "record": self._compact_record(dataset_name, record),
            })
        return {
            "evidence_id": "record_search",
            "tool": "search_records",
            "matched_records": len(ranked),
            "top_matches": matches,
        }

    def filter_records_tool(self, source: str, field: str, value: str,
                            limit: int = 5) -> dict[str, Any]:
        rows = self.datasets.get(source, [])
        normalized = value.lower()
        matches = [row for row in rows if self._row_matches(row, source, field, normalized)]
        result_records = []
        for row in sorted(matches, key=self._frame_number, reverse=True)[:max(1, min(limit, 10))]:
            result_records.append({
                "evidence_id": self._evidence_id(source, row),
                "record": self._compact_record(source, row),
            })
        result = {
            "evidence_id": f"filter:{source}:{field}:{normalized}",
            "tool": "filter_records",
            "source": source,
            "filter": {"field": field, "value": value},
            "returned_records": result_records,
        }
        if source == "frames" and field == "class_name":
            detections = [
                detection
                for row in matches
                for detection in row.get("detections") or []
                if str(detection.get("class_name", "")).lower() == normalized
            ]
            result["matching_frame_count"] = len(matches)
            result["detection_observation_count"] = len(detections)
            result["unique_track_count"] = len({
                str(item["track_id"]) for item in detections if item.get("track_id") is not None
            })
        else:
            result["exact_match_count"] = len(matches)
        return result

    def aggregate_records_tool(self, source: str, group_by: str) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        rows = self.datasets.get(source, [])
        tracks: dict[str, set[str]] = {}
        if source == "frames" and group_by == "detection_total":
            detections = [detection for row in rows for detection in row.get("detections") or []]
            return {
                "evidence_id": f"aggregate:{source}:detection_total",
                "tool": "aggregate_records",
                "source": source,
                "detection_observation_count": len(detections),
                "unique_tracked_object_count": len({
                    str(item["track_id"]) for item in detections if item.get("track_id") is not None
                }),
            }
        if source == "frames" and group_by == "class_name":
            for frame in rows:
                for detection in frame.get("detections") or []:
                    class_name = str(detection.get("class_name", "unknown"))
                    counts[class_name] += 1
                    if detection.get("track_id") is not None:
                        tracks.setdefault(class_name, set()).add(str(detection["track_id"]))
        else:
            for row in rows:
                if source == "frames" and group_by == "has_detection":
                    value = "yes" if row.get("detections") else "no"
                else:
                    value = row.get(group_by)
                if value is not None:
                    counts[str(value)] += 1
        result = {
            "evidence_id": f"aggregate:{source}:{group_by}",
            "tool": "aggregate_records",
            "source": source,
            "group_by": group_by,
            "record_count": len(rows),
            "group_counts": dict(counts.most_common(20)),
        }
        if source == "frames" and group_by == "class_name":
            result["unique_track_counts"] = {
                name: len(tracks.get(name, set())) for name, _ in counts.most_common(20)
            }
        return result

    def get_frame_tool(self, frame_index: int) -> dict[str, Any] | None:
        row = next((row for row in self.datasets["frames"]
                    if self._frame_number(row) == frame_index), None)
        detections = (row or {}).get("detections") or []
        detection_counts = Counter(str(item.get("class_name", "unknown")) for item in detections)
        events = [item for item in self.datasets["events"]
                  if self._frame_number(item) == frame_index]
        alerts = [item for item in self.datasets["alerts"]
                  if self._frame_number(item) == frame_index]
        if row is None and not events and not alerts:
            return None
        return {
            "evidence_id": f"frame:{frame_index}",
            "tool": "get_frame",
            "record": self._compact_record("frames", row) if row else None,
            "detection_counts_by_class": dict(detection_counts),
            "event_count": len(events),
            "alert_count": len(alerts),
            "events": [{"evidence_id": self._evidence_id("events", item),
                        "record": self._compact_record("events", item)} for item in events],
            "alerts": [{"evidence_id": self._evidence_id("alerts", item),
                        "record": self._compact_record("alerts", item)} for item in alerts],
        }

    def _source_for_question(self, question: str) -> str:
        text = question.lower()
        if "alert" in text or "severity" in text or "rule" in text:
            return "alerts"
        if "event" in text or "activit" in text or (
            " with " in f" {text} " and any(word in text for word in ("human", "person", "car", "animal"))
        ):
            return "events"
        if any(word in text for word in ("frame", "detection", "object", "class")):
            return "frames"
        return "frames"

    @staticmethod
    def _group_for_question(question: str, source: str) -> str:
        text = question.lower()
        if source == "alerts":
            return "severity" if any(x in text for x in ("severity", "high", "medium", "low")) else "rule_id"
        if source == "events":
            if any(x in text for x in ("activit", "event", " with ", "humans_with_car", "human_with_animal")):
                return "activity"
            return "primary_class" if any(x in text for x in ("class", "object", "person", "car")) else "activity"
        if "by class" in text or "by object" in text:
            return "class_name"
        if "frame" in text and "detection" in text:
            return "has_detection"
        return "detection_total" if "detection" in text else "class_name"

    def _mentioned_class(self, terms: set[str]) -> str | None:
        known = set()
        for frame in self.datasets["frames"]:
            known.update(str(item.get("class_name", "")).lower()
                         for item in frame.get("detections") or [])
        for source in ("events", "alerts"):
            known.update(str(row.get("class_name", row.get("primary_class", ""))).lower()
                         for row in self.datasets[source])
        aliases = {"human": "person", "humans": "person", "people": "person", "animals": "animal"}
        normalized_terms = {aliases.get(term, term) for term in terms}
        return next((name for name in sorted(known, key=len, reverse=True)
                     if name and name in normalized_terms), None)

    def _filter_for_question(self, question: str, source: str) -> tuple[str, str] | None:
        text = question.lower()
        if source == "alerts":
            for severity in ("high", "medium", "low"):
                if re.search(rf"\b{severity}\b", text):
                    return "severity", severity
        if source == "events":
            for row in self.datasets["events"]:
                activity = str(row.get("activity", "")).lower()
                if activity and activity.replace("_", " ") in text.replace("_", " "):
                    return "activity", activity
        mentioned_class = self._mentioned_class(self._normalized_terms(question))
        if mentioned_class:
            return "class_name", mentioned_class
        return None

    @staticmethod
    def _row_matches(row: dict[str, Any], source: str, field: str, value: str) -> bool:
        if source == "frames" and field == "class_name":
            return any(str(det.get("class_name", "")).lower() == value
                       for det in row.get("detections") or [])
        if source == "events" and field == "class_name":
            return any(str(row.get(name, "")).lower() == value
                       for name in ("primary_class", "context_class"))
        allowed = {
            "events": {"activity", "primary_class", "context_class"},
            "alerts": {"severity", "class_name", "rule_id"},
        }.get(source, set())
        return field in allowed and str(row.get(field, "")).lower() == value

    @staticmethod
    def _compact_record(source: str, row: dict[str, Any]) -> dict[str, Any]:
        fields = {
            "frames": ("frame_index", "frame_time", "detections", "telemetry", "img_id"),
            "events": ("frame_index", "event_time", "activity", "primary_class", "context_class",
                       "track_id", "latitude", "longitude", "altitude", "distance_px", "approaching"),
            "alerts": ("frame_index", "alert_time", "rule_id", "severity", "message",
                       "class_name", "track_id", "latitude", "longitude", "altitude"),
        }.get(source, tuple(row.keys()))
        compact = {key: row[key] for key in fields if key in row}
        encoded = json.dumps(compact, ensure_ascii=False, default=str)
        if len(encoded) > 750:
            encoded = encoded[:750] + "…"
            return {"truncated_record": encoded}
        return compact

    @staticmethod
    def _evidence_id(source: str, row: dict[str, Any]) -> str:
        frame = row.get("frame_index", "?")
        if source == "frames":
            return f"frame:{frame}"
        if source == "alerts":
            return f"alert:{row.get('rule_id', '?')}:{frame}:{row.get('track_id', '?')}"
        return f"event:{frame}:{row.get('track_id', '?')}:{row.get('activity', '?')}"

    @staticmethod
    def _frame_number(row: dict[str, Any]) -> int:
        try:
            return int(row.get("frame_index", -1))
        except (TypeError, ValueError):
            return -1

    @staticmethod
    def _normalized_terms(text: str) -> set[str]:
        normalized = set()
        for word in _WORD_RE.findall(text.lower()):
            if word in _STOP_WORDS:
                continue
            if len(word) > 4 and word.endswith("ies"):
                word = word[:-3] + "y"
            elif len(word) > 4 and word.endswith("s"):
                word = word[:-1]
            normalized.add(word)
        return normalized

    @staticmethod
    def _parse_answer(content: str) -> tuple[str, float, list[str]] | None:
        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            match = re.search(r"\{.*\}", str(content), re.DOTALL)
            if not match:
                return None
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        try:
            answer = str(payload["answer"]).strip()
            confidence = float(payload["confidence"])
            evidence_ids = [str(item) for item in payload["evidence_ids"]]
        except (KeyError, TypeError, ValueError):
            return None
        if not 0 <= confidence <= 1:
            return None
        return answer, confidence, evidence_ids

    @staticmethod
    def _collect_evidence_ids(value: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(value, dict):
            if isinstance(value.get("evidence_id"), str):
                found.add(value["evidence_id"])
            for child in value.values():
                found.update(DashboardAssistantAgent._collect_evidence_ids(child))
        elif isinstance(value, list):
            for child in value:
                found.update(DashboardAssistantAgent._collect_evidence_ids(child))
        return found

    @staticmethod
    @lru_cache(maxsize=8)
    def _first_installed_model(host: str) -> str:
        response = DashboardAssistantAgent._http_request(host, "/api/tags", method="GET")
        models = response.get("models", [])
        if not models:
            raise RuntimeError("No Ollama model is installed. Set OLLAMA_MODEL in the backend environment.")
        return str(models[0].get("name") or models[0].get("model"))

    def _request(self, path: str, body: dict[str, Any] | None = None,
                 method: str = "POST") -> dict[str, Any]:
        return self._http_request(self.host, path, body=body, method=method)

    @staticmethod
    def _http_request(host: str, path: str, body: dict[str, Any] | None = None,
                      method: str = "POST") -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(host + path, data=data, method=method,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=90) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and "context length" in detail.lower():
                raise RuntimeError(
                    "The prompt exceeds Ollama's active context window. Set OLLAMA_NUM_CTX=8192 "
                    "or higher in the backend environment, use a model with a larger context, "
                    "and restart Streamlit."
                ) from exc
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {host}. Start the local Ollama service and try again."
            ) from exc
