#!/usr/bin/env python3
"""Read first user/admin API key from a .env API_KEYS_JSON value (no output unless requested)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    env_path = Path(sys.argv[1])
    role = sys.argv[2]
    raw = None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if line.startswith("API_KEYS_JSON="):
            value = line.split("=", 1)[1].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            raw = value
            break
    if not raw:
        return 1
    data = json.loads(raw)
    for secret, entry in data.items():
        if isinstance(entry, dict) and entry.get("role") == role:
            print(secret)
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
