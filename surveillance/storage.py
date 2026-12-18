from altair import datasets
from streamlit.proto import SelectWidgetFilterMode_pb2
from networkx.generators import spectral_graph_forge
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = """CREATE TABLE IF NOT EXISTS `{table}` (
 id BIGINT AUTO_INCREMENT PRIMARY KEY,
 data JSON NOT NULL,
 event_time VARCHAR(64) NOT NULL,
 frame_index INT NOT NULL,
 activity VARCHAR(128) NOT NULL,
 primary_class VARCHAR(128),
 track_id BIGINT,
 imglink TEXT NOT NULL,
 drone_latitude DOUBLE, drone_longitude DOUBLE, drone_altitude DOUBLE,
 exclusion TINYINT(1) NOT NULL DEFAULT 0,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 INDEX idx_event_time (event_time), INDEX idx_activity (activity)
)"""

FRAME_SCHEMA = """CREATE TABLE IF NOT EXISTS `{table}` (
 id BIGINT AUTO_INCREMENT PRIMARY KEY,
 frame_index BIGINT NOT NULL,
 frame_time VARCHAR(64) NOT NULL,
 detections JSON NOT NULL,
 telemetry JSON NOT NULL,
 img_id CHAR(36) NULL,
 has_detection BOOLEAN NOT NULL,
 INDEX idx_frame_time (frame_time)
)"""

IMAGE_SCHEMA = """CREATE TABLE IF NOT EXISTS `{table}` (
 img_id CHAR(36) PRIMARY KEY,
 image_url TEXT NOT NULL,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)"""

ALERT_SCHEMA = """CREATE TABLE IF NOT EXISTS `{table}` (
 id BIGINT AUTO_INCREMENT PRIMARY KEY,
 rule_id VARCHAR(128) NOT NULL,
 severity VARCHAR(32) NOT NULL,
 message TEXT NOT NULL,
 class_name VARCHAR(128),
 track_id BIGINT,
 frame_index BIGINT NOT NULL,
 alert_time VARCHAR(64) NOT NULL,
 image_url TEXT NULL,
 data JSON NOT NULL,
 INDEX idx_alert_time (alert_time), INDEX idx_severity (severity)
)"""


class EventStore:
    def __init__(self, config: dict[str, Any]):
        # Load project credentials before any S3 operation. Uploads happen before
        # the SQL connection is opened, so loading .env only in _connect is too late.
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        self.config = config
        self.storage = config.get("storage", {})
        self.database = config.get("database", {})

    # def _connect(self):
    #     import mysql.connector
    #     db = self.database
    #     password = os.environ.get(db.get("password_env", "MYSQL_PASSWORD"), "")
    #     return mysql.connector.connect(host=os.environ.get("MYSQL_HOST", "localhost"),
    #                                    port=int(db.get("port", 3306)),
    #                                    user=db.get("user"), password=password, database=db.get("database"))

    def _connect(self):
        import streamlit as st
        import mysql.connector
        import os

        db = self.database

        # Read credentials from Streamlit Secrets
        if "mysql" in st.secrets:
            mysql_config = st.secrets["mysql"]

            host = mysql_config["host"]
            port = int(mysql_config.get("port", 3306))
            user = mysql_config["user"]
            password = mysql_config["password"]
            database = mysql_config["database"]

        else:
            # Local development fallback
            password = os.environ.get(
                db.get("password_env", "MYSQL_PASSWORD"), ""
            )

            host = os.environ.get("MYSQL_HOST", "localhost")
            port = int(db.get("port", 3306))
            user = db.get("user")
            database = db.get("database")

        return mysql.connector.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            connection_timeout=15
        )

    def live_sql_writer(self):
        return LiveSQLPersistenceAgent(self)

    def s3_client(self):
        """Create an S3 client from Streamlit secrets or the normal AWS env/role chain."""
        import boto3

        import streamlit as st

        aws = st.secrets.get("aws", {})
        access_key = aws.get("access_key_id") or os.environ.get("AWS_ACCESS_KEY_ID")
        secret_key = aws.get("secret_access_key") or os.environ.get("AWS_SECRET_ACCESS_KEY")
        region = (aws.get("region") or self.storage.get("region")
                  or os.environ.get("AWS_DEFAULT_REGION"))
        options: dict[str, Any] = {"region_name": region}
        if access_key and secret_key:
            options.update(aws_access_key_id=access_key, aws_secret_access_key=secret_key)
        return boto3.client("s3", **options)

    def _table(self, setting: str = "table", default: str = "events") -> str:
        table = self.database.get(setting, default)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
            raise ValueError("database.table must be a simple SQL identifier (letters, digits, underscore).")
        return table

    def initialize_database(self) -> None:
        """Create the configured event table before processing starts."""
        if not self.database.get("enabled", False):
            return
        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute(SCHEMA.format(table=self._table()))
            cursor.execute(FRAME_SCHEMA.format(table=self._table("frame_table", "frame_index")))
            cursor.execute(IMAGE_SCHEMA.format(table=self._table("image_table", "image_links")))
            cursor.execute(ALERT_SCHEMA.format(table=self._table("alert_table", "alerts")))
            # Upgrade databases created before frame rows used img_id.
            frame_table = self._table("frame_table", "frame_index")
            cursor.execute(f"SHOW COLUMNS FROM `{frame_table}` LIKE 'img_id'")
            if cursor.fetchone() is None:
                cursor.execute(f"ALTER TABLE `{frame_table}` ADD COLUMN img_id CHAR(36) NULL")
            cursor.execute(f"SHOW COLUMNS FROM `{frame_table}` LIKE 'image_url'")
            if cursor.fetchone() is not None:
                # Preserve URLs from older frame-index rows during the schema upgrade.
                cursor.execute(
                    f"SELECT id, image_url FROM `{frame_table}` "
                    "WHERE image_url IS NOT NULL AND img_id IS NULL")
                legacy_rows = cursor.fetchall()
                for row_id, image_url in legacy_rows:
                    img_id = str(uuid.uuid4())
                    cursor.execute(
                        f"INSERT INTO `{self._table('image_table', 'image_links')}` (img_id, image_url) "
                        "VALUES (%s,%s)", (img_id, image_url))
                    cursor.execute(
                        f"UPDATE `{frame_table}` SET img_id=%s WHERE id=%s", (img_id, row_id))
            conn.commit()
        finally:
            conn.close()

    def save_image(self, image_path: Path) -> tuple[str, str]:
        img_id = str(uuid.uuid4())
        if self.storage.get("backend", "local") == "aws":
            bucket = self.storage["s3_bucket"].strip()
            key = f"{self.storage.get('s3_prefix', 'surveillance/events').strip('/')}/{img_id}/{image_path.name}"
            self.s3_client().upload_file(str(image_path), bucket, key)
            return img_id, f"s3://{bucket}/{key}"
        return img_id, str(image_path.resolve())

    def save_json(self, category: str, filename: str, payload: dict[str, Any]) -> str:
        """Store a frame/alert manifest beside its image in the configured backend."""
        body = json.dumps(payload, default=str).encode("utf-8")
        if self.storage.get("backend", "local") == "aws":
            bucket = self.storage["s3_bucket"].strip()
            prefix = self.storage.get("s3_prefix", "surveillance/events").strip("/")
            key = f"{prefix}/{category}/{filename}"
            self.s3_client().put_object(
                Bucket=bucket, Key=key, Body=body, ContentType="application/json")
            return f"s3://{bucket}/{key}"
        target = Path(self.storage.get("local_dir", "data/output/evidence")).parent / category / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        return str(target.resolve())

    def save_event(self, event: dict[str, Any]) -> None:
        if not self.database.get("enabled", False):
            return
        table = self._table()
        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute(
                f"INSERT INTO `{table}` "
                "(data, event_time, frame_index, activity, primary_class, track_id, imglink, "
                "drone_latitude, drone_longitude, drone_altitude) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (json.dumps(event, default=str), event["event_time"], event["frame_index"],
                 event["activity"], event.get("primary_class"), event.get("track_id"), event["image_url"],
                 event.get("latitude"), event.get("longitude"), event.get("altitude")))
            conn.commit()
        finally:
            conn.close()

    def save_frames(self, frames: list[dict[str, Any]]) -> None:
        if not self.database.get("enabled", False) or not frames:
            return
        table = self._table("frame_table", "frame_index")
        conn = self._connect()
        try:
            cursor = conn.cursor()
            image_table = self._table("image_table", "image_links")
            images = [(row["img_id"], row["image_url"]) for row in frames if row.get("img_id") and row.get("image_url")]
            if images:
                cursor.executemany(
                    f"INSERT INTO `{image_table}` (img_id, image_url) VALUES (%s,%s) "
                    "ON DUPLICATE KEY UPDATE image_url=VALUES(image_url)", images)
            cursor.executemany(
                f"INSERT INTO `{table}` (frame_index, frame_time, detections, telemetry, img_id, has_detection) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                [(row["frame_index"], row["frame_time"], json.dumps(row["detections"]),
                  json.dumps(row["telemetry"], default=str), row.get("img_id"), bool(row["detections"]))
                 for row in frames])
            conn.commit()
        finally:
            conn.close()

    def save_alert(self, alert: dict[str, Any]) -> None:
        if not self.database.get("enabled", False):
            return
        table = self._table("alert_table", "alerts")
        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute(
                f"INSERT INTO `{table}` (rule_id, severity, message, class_name, track_id, frame_index, alert_time, image_url, data) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (alert["rule_id"], alert["severity"], alert["message"], alert.get("class_name"),
                 alert.get("track_id"), alert["frame_index"], alert["alert_time"], alert.get("image_url"),
                 json.dumps(alert, default=str)))
            conn.commit()
        finally:
            conn.close()

    def load_dashboard_data(self, limit: int = 10000) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Load recent frame, event, and alert rows for the Streamlit view."""
        if not self.database.get("enabled", False):
            return [], [], []
        conn = self._connect()
        try:
            cursor = conn.cursor(dictionary=True)
            frame_table = self._table("frame_table", "frame_index")
            image_table = self._table("image_table", "image_links")
            event_table = self._table()
            alert_table = self._table("alert_table", "alerts")
            cursor.execute(
                f"SELECT f.*, i.image_url AS resolved_image_url FROM `{frame_table}` f "
                f"LEFT JOIN `{image_table}` i ON f.img_id=i.img_id "
                "ORDER BY f.frame_index DESC LIMIT %s", (limit,))
            frames = cursor.fetchall()
            cursor.execute(f"SELECT * FROM `{event_table}` ORDER BY id DESC LIMIT %s", (limit,))
            events = cursor.fetchall()
            cursor.execute(f"SELECT * FROM `{alert_table}` ORDER BY id DESC LIMIT %s", (limit,))
            alerts = cursor.fetchall()
            return frames, events, alerts
        finally:
            conn.close()

    def preview_url(self, image_url: str) -> str | None:
        if image_url.startswith("s3://"):
            bucket, key = image_url[5:].split("/", 1)
            return self.s3_client().generate_presigned_url(
                "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=3600)
        return image_url if image_url.startswith(("http://", "https://")) else None


class LiveSQLPersistenceAgent:
    """Commit each processed frame and its events/alerts to SQL immediately."""

    def __init__(self, store: EventStore):
        self.store = store
        self.conn = None
        if store.database.get("enabled", False):
            self.conn = store._connect()
            self.cursor = self.conn.cursor()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.conn is not None:
            if exc_type is not None:
                self.conn.rollback()
            self.conn.close()

    def persist_image_link(self, img_id: str, image_url: str) -> None:
        """Commit the image-ID to object-URL mapping as soon as upload completes."""
        if self.conn is None:
            return
        image_table = self.store._table("image_table", "image_links")
        try:
            self.cursor.execute(
                f"INSERT INTO `{image_table}` (img_id, image_url) VALUES (%s,%s) "
                "ON DUPLICATE KEY UPDATE image_url=VALUES(image_url)",
                (img_id, image_url),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def persist_frame(self, frame: dict[str, Any], events: list[dict[str, Any]],
                      alerts: list[dict[str, Any]]) -> None:
        if self.conn is None:
            return
        frame_table = self.store._table("frame_table", "frame_index")
        event_table = self.store._table()
        alert_table = self.store._table("alert_table", "alerts")
        try:
            self.cursor.execute(
                f"INSERT INTO `{frame_table}` "
                "(frame_index, frame_time, detections, telemetry, img_id, has_detection) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (frame["frame_index"], frame["frame_time"], json.dumps(frame["detections"]),
                 json.dumps(frame["telemetry"], default=str), frame.get("img_id"),
                 bool(frame["detections"])))
            for event in events:
                self.cursor.execute(
                    f"INSERT INTO `{event_table}` "
                    "(data, event_time, frame_index, activity, primary_class, track_id, imglink, "
                    "drone_latitude, drone_longitude, drone_altitude) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (json.dumps(event, default=str), event["event_time"], event["frame_index"],
                     event["activity"], event.get("primary_class"), event.get("track_id"),
                     event["image_url"], event.get("latitude"), event.get("longitude"),
                     event.get("altitude")))
            for alert in alerts:
                self.cursor.execute(
                    f"INSERT INTO `{alert_table}` "
                    "(rule_id, severity, message, class_name, track_id, frame_index, alert_time, image_url, data) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (alert["rule_id"], alert["severity"], alert["message"], alert.get("class_name"),
                     alert.get("track_id"), alert["frame_index"], alert["alert_time"],
                     alert.get("image_url"), json.dumps(alert, default=str)))
            # Commit once per input frame so all earlier frames survive a later crash.
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise


def event_time(frame_index: int, fps: float) -> str:
    seconds = frame_index / fps if fps else 0
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
