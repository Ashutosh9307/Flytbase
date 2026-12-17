"""Retrieve a stored frame image by its database image ID."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .storage import EventStore


class ImageRetrievalAgent:
    """Resolve an image ID through SQL and return display-ready image bytes."""

    def __init__(self, store: EventStore):
        self.store = store

    def get_image(self, img_id: str) -> bytes:
        return self.get_image_from_url(self._lookup_url(img_id))

    def get_image_from_url(self, image_url: str) -> bytes:
        """Fetch image bytes from a stored S3 URI, HTTP URL, or local path."""
        if image_url.startswith("s3://"):
            import boto3

            bucket, key = image_url[5:].split("/", 1)
            response = boto3.client(
                "s3", region_name=self.store.storage.get("region")
            ).get_object(Bucket=bucket, Key=key)
            try:
                return response["Body"].read()
            finally:
                response["Body"].close()
        if image_url.startswith(("http://", "https://")):
            from urllib.request import urlopen

            with urlopen(image_url, timeout=20) as response:
                return response.read()
        image_path = Path(image_url)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file for {img_id} was not found.")
        return image_path.read_bytes()

    def _lookup_url(self, img_id: str) -> str:
        if not self.store.database.get("enabled", False):
            raise RuntimeError("Image lookup requires the configured MySQL database.")
        conn = self.store._connect()
        try:
            cursor = conn.cursor()
            table = self.store._table("image_table", "image_links")
            cursor.execute(f"SELECT image_url FROM `{table}` WHERE img_id=%s", (img_id,))
            row = cursor.fetchone()
            if row is None:
                raise LookupError(f"No image is registered for ID {img_id}.")
            return str(row[0])
        finally:
            conn.close()
