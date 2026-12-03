"""Feature contract shared by training and serving."""

from __future__ import annotations

TARGET = "Class"
FEATURES: list[str] = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
