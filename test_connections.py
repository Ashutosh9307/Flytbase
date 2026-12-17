"""Check the configured MySQL and S3 connections without changing remote data."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def test_mysql(config: dict) -> bool:
    db = config.get("database", {})
    host = os.getenv("MYSQL_HOST", "localhost").strip()
    port = int(db.get("port", 3306))
    user = db.get("user", "")
    database = db.get("database", "")

    # Never print credentials. A host containing @ is usually a user@host mix-up.
    print(f"MySQL target: {user}@{host}:{port}/{database}")
    if "@" in host:
        print("MySQL FAILED: MYSQL_HOST should contain only a hostname, such as localhost.")
        return False

    try:
        import mysql.connector

        conn = mysql.connector.connect(
            host=host,
            port=port,
            user=user,
            password=os.getenv(db.get("password_env", "MYSQL_PASSWORD"), ""),
            database=database,
            connection_timeout=5,
        )
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
        finally:
            conn.close()
        print("MySQL OK: connected and ran SELECT 1.")
        return True
    except Exception as exc:
        print(f"MySQL FAILED: {exc}")
        return False


def test_s3(config: dict) -> bool:
    storage = config.get("storage", {})
    bucket = str(storage.get("s3_bucket", "")).strip()
    region = storage.get("region") or os.getenv("AWS_DEFAULT_REGION")
    print(f"S3 target: bucket={bucket or '<not configured>'}, region={region or '<default>'}")
    if not bucket:
        print("S3 FAILED: storage.s3_bucket is empty in config.yaml.")
        return False

    try:
        import boto3

        client = boto3.client("s3", region_name=region)
        client.head_bucket(Bucket=bucket)
        print("S3 OK: bucket is reachable with the configured AWS credentials.")
        return True
    except Exception as exc:
        print(f"S3 FAILED: {exc}")
        return False


def main() -> int:
    config_path = ROOT / "config.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        print(f"Could not load {config_path.name}: {exc}")
        return 2

    mysql_ok = test_mysql(config)
    s3_ok = test_s3(config)
    print(f"\nResult: MySQL {'PASS' if mysql_ok else 'FAIL'}; S3 {'PASS' if s3_ok else 'FAIL'}.")
    return 0 if mysql_ok and s3_ok else 1


if __name__ == "__main__":
    sys.exit(main())
