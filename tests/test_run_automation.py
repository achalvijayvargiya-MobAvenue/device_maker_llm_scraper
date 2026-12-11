"""
Unit tests for pre-scrape S3 folder checking in run_automation.py.
"""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from run_automation import (
    DEFAULT_SCRAPPED_S3_PATH,
    filter_already_scraped_devices,
    load_existing_devices_from_s3,
    parse_s3_uri,
)


class _FakePaginator:
    def __init__(self, pages):
        self._pages = pages

    def paginate(self, Bucket: str, Prefix: str):
        assert Bucket == "mobavenue-simplismart-aws-s3-apse-sg"
        assert Prefix == "rtb/data/ml/device_features/scrapped_data/"
        return iter(self._pages)


class _FakeS3Client:
    def __init__(self, pages, objects: dict[str, bytes]):
        self._pages = pages
        self._objects = objects

    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        return _FakePaginator(self._pages)

    def get_object(self, Bucket: str, Key: str):
        return {"Body": io.BytesIO(self._objects[Key])}


class TestParseS3Uri:
    def test_default_uri_normalizes_trailing_slash(self):
        bucket, prefix = parse_s3_uri(DEFAULT_SCRAPPED_S3_PATH.rstrip("/"))
        assert bucket == "mobavenue-simplismart-aws-s3-apse-sg"
        assert prefix == "rtb/data/ml/device_features/scrapped_data/"

    def test_invalid_uri_raises(self):
        with pytest.raises(ValueError, match="Invalid S3 URI"):
            parse_s3_uri("https://example.com/bucket/path")


class TestLoadExistingDevicesFromS3:
    def test_scans_all_csv_and_json_files_across_pages(self):
        prefix = "rtb/data/ml/device_features/scrapped_data/"
        pages = [
            {
                "Contents": [
                    {"Key": prefix, "Size": 0},
                    {"Key": f"{prefix}_SUCCESS", "Size": 10},
                    {"Key": f"{prefix}batch1.csv", "Size": 120},
                ]
            },
            {
                "Contents": [
                    {"Key": f"{prefix}20261210/batch2.csv", "Size": 150},
                    {"Key": f"{prefix}batch3.json", "Size": 90},
                ]
            },
        ]
        # batch1 includes UTF-8 BOM (as produced by clean_and_save_data)
        csv1 = "\ufeffdevice_manufacturer,device_model,ram_gb\nSamsung,Galaxy S24,8\n".encode("utf-8")
        csv2 = "brand,model\n Xiaomi , Redmi Note 13 \n".encode("utf-8")
        json3 = json.dumps(
            [{"device_manufacturer": "Apple", "device_model": "iPhone 15"}]
        ).encode("utf-8")

        client = _FakeS3Client(
            pages=pages,
            objects={
                f"{prefix}_SUCCESS": b"",
                f"{prefix}batch1.csv": csv1,
                f"{prefix}20261210/batch2.csv": csv2,
                f"{prefix}batch3.json": json3,
            },
        )

        keys, files_checked = load_existing_devices_from_s3(client, DEFAULT_SCRAPPED_S3_PATH)

        assert files_checked == 3
        assert keys == {
            ("samsung", "galaxy s24"),
            ("xiaomi", "redmi note 13"),
            ("apple", "iphone 15"),
        }


class TestFilterAlreadyScrapedDevices:
    def test_filters_matching_devices_case_and_whitespace_insensitive(self):
        df = pd.DataFrame(
            {
                "device_model": ["Galaxy S24", "Pixel 9", "Redmi Note 13"],
                "device_manufacturer": ["samsung", "Google", "  XIAOMI "],
            }
        )
        existing = {("samsung", "galaxy s24"), ("xiaomi", "redmi note 13")}

        filtered, skipped = filter_already_scraped_devices(df, existing)

        assert skipped == 2
        assert len(filtered) == 1
        assert filtered.iloc[0]["device_manufacturer"] == "Google"
        assert filtered.iloc[0]["device_model"] == "Pixel 9"
