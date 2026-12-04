"""Append PyPI download counts to a CSV file.

PyPI Stats updates once per day, so run this at most once per day. The script
uses only the standard library and writes one row per UTC date; rerunning on
the same date replaces that row rather than duplicating it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://pypistats.org/api/packages"
FIELDS = [
    "checked_at",
    "last_day",
    "last_week",
    "last_month",
    "latest_day",
    "latest_day_downloads_no_mirrors",
]


def fetch(package: str, endpoint: str) -> dict:
    url = f"{BASE_URL}/{package}/{endpoint}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "kasi-download-tracker/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise RuntimeError("PyPI Stats rate limit reached; try again later") from exc
        raise RuntimeError(f"PyPI Stats request failed: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"PyPI Stats request failed: {exc.reason}") from exc


def latest_daily_count(overall: dict) -> tuple[str, int]:
    rows = [row for row in overall.get("data", []) if row.get("category") == "without_mirrors"]
    if not rows:
        return "", 0
    newest = max(rows, key=lambda row: row["date"])
    return newest["date"], int(newest["downloads"])


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="kasi-compiler")
    parser.add_argument("--csv", type=Path, default=Path("downloads.csv"))
    args = parser.parse_args()

    try:
        recent = fetch(args.package, "recent")
        overall = fetch(args.package, "overall")
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = recent.get("data", {})
    latest_day, latest_count = latest_daily_count(overall)
    now = datetime.now(timezone.utc)
    row = {
        "checked_at": now.strftime("%Y-%m-%d"),
        "last_day": str(summary.get("last_day", 0)),
        "last_week": str(summary.get("last_week", 0)),
        "last_month": str(summary.get("last_month", 0)),
        "latest_day": latest_day,
        "latest_day_downloads_no_mirrors": str(latest_count),
    }

    rows = [existing for existing in read_rows(args.csv) if existing.get("checked_at") != row["checked_at"]]
    rows.append(row)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{args.package}: last day={row['last_day']} last week={row['last_week']} last month={row['last_month']}")
    print(f"latest reported day {latest_day or 'n/a'}: {latest_count} downloads (no mirrors)")
    print(f"saved to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
