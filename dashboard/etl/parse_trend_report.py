"""Parse Wang Yining's `predictive_analysis_report.txt` into structured artefacts.

Input : <repo>/trend_prediction - Wang Yining/predictive_analysis_report.txt
Outputs:
  - <repo>/dashboard/data/trend_combinations.csv
      one row per (brand, product, platform, campaign, category)
  - <repo>/dashboard/data/trend_summary.json
      dataset-level metadata (thresholds, model performance, top / bottom 3)

The report has these sections (discovered by inspection):

    --- MODEL PERFORMANCE SUMMARY ---           # tabular block
    --- DYNAMIC THRESHOLDS (...) ---            # Q25/Q75 thresholds
    --- KEY FINDINGS & INSIGHTS ---             # totals
    --- HIGH RISK DETAILS (...) ---             # long list, 2 lines per entry
    --- HIGH OPPORTUNITY DETAILS (...) ---      # long list, 2 lines per entry
    --- TOP 3 HIGHEST SENTIMENT COMBINATIONS ...# 3 rows
    --- BOTTOM 3 LOWEST SENTIMENT COMBINATIONS .# 3 rows
    --- RECOMMENDATIONS ---
    --- END OF REPORT ---

Each entry line pair is:

    - Brand: <B>, Product: <P>, Platform: <PL>, Campaign: <C>
      Details: B:<bs>, P:<ps>, C:<cs>, Combined Vol: <v>

Top/Bottom 3 format:

    - <B> - <P> - <PL> - <C>: <sentiment>
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd

from dashboard.logger import get_logger
from dashboard.paths import (
    TREND_COMBINATIONS_CSV,
    TREND_REPORT_TXT,
    TREND_SUMMARY_JSON,
    ensure_data_dir,
)

LOG = get_logger(__name__)

HEADER_RE = re.compile(
    r"- Brand:\s*(?P<brand>[^,]+?),\s*"
    r"Product:\s*(?P<product>[^,]+?),\s*"
    r"Platform:\s*(?P<platform>[^,]+?),\s*"
    r"Campaign:\s*(?P<campaign>.+?)\s*$"
)
DETAIL_RE = re.compile(
    r"Details:\s*B:\s*(?P<bs>-?\d+(?:\.\d+)?),\s*"
    r"P:\s*(?P<ps>-?\d+(?:\.\d+)?),\s*"
    r"C:\s*(?P<cs>-?\d+(?:\.\d+)?),\s*"
    r"Combined Vol:\s*(?P<vol>-?\d+(?:\.\d+)?)"
)
TOP_BOTTOM_RE = re.compile(
    r"^-\s*(?P<brand>.+?)\s+-\s+(?P<product>.+?)\s+-\s+"
    r"(?P<platform>.+?)\s+-\s+(?P<campaign>.+?)\s*:\s*"
    r"(?P<sentiment>-?\d+(?:\.\d+)?)\s*$"
)
THRESHOLD_RE = re.compile(
    r"^(?P<name>[A-Za-z][A-Za-z0-9 ]*?)\s*(?:\((?P<qualifier>[^)]*)\))?\s*:\s*(?P<value>-?\d+(?:\.\d+)?)\s*$"
)


@dataclass
class Section:
    name: str
    lines: list[str] = field(default_factory=list)


def _iter_sections(report: str) -> Iterator[Section]:
    current: Section | None = None
    for raw in report.splitlines():
        stripped = raw.rstrip()
        if stripped.startswith("--- ") and stripped.endswith(" ---"):
            if current is not None:
                yield current
            current = Section(name=stripped.strip("- ").strip())
        elif current is not None:
            current.lines.append(raw)
    if current is not None:
        yield current


def _parse_combination_block(lines: list[str], category: str) -> list[dict]:
    """Parse a block of alternating header/detail lines."""

    rows: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        header_match = HEADER_RE.match(line)
        if not header_match:
            i += 1
            continue

        detail_match = None
        if i + 1 < len(lines):
            detail_match = DETAIL_RE.search(lines[i + 1])

        if detail_match is None:
            LOG.warning("Missing detail line for header: %s", line)
            i += 1
            continue

        rows.append(
            {
                "category": category,
                "brand": header_match.group("brand").strip(),
                "product": header_match.group("product").strip(),
                "platform": header_match.group("platform").strip(),
                "campaign": header_match.group("campaign").strip(),
                "brand_sentiment": float(detail_match.group("bs")),
                "product_sentiment": float(detail_match.group("ps")),
                "campaign_sentiment": float(detail_match.group("cs")),
                "combined_volume": float(detail_match.group("vol")),
            }
        )
        i += 2

    return rows


def _parse_top_bottom(lines: list[str]) -> list[dict]:
    """Parse the 3-entry top/bottom sections into simple rows."""

    rows: list[dict] = []
    for line in lines:
        match = TOP_BOTTOM_RE.match(line.strip())
        if match is None:
            continue
        rows.append(
            {
                "brand": match.group("brand").strip(),
                "product": match.group("product").strip(),
                "platform": match.group("platform").strip(),
                "campaign": match.group("campaign").strip(),
                "sentiment": float(match.group("sentiment")),
            }
        )
    return rows


def _parse_thresholds(lines: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        match = THRESHOLD_RE.match(stripped)
        if not match:
            continue
        base = match.group("name").strip().replace(" ", "_").lower()
        qualifier = (match.group("qualifier") or "").strip().lower()
        key = f"{base}_{qualifier}" if qualifier else base
        try:
            out[key] = float(match.group("value"))
        except ValueError:
            continue
    return out


def _parse_key_findings(lines: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    patterns = {
        "total_combinations": re.compile(
            r"Total Significant Combinations Identified:\s*(\d+)"
        ),
        "high_risk_count": re.compile(r"High Risk:\s*(\d+)"),
        "high_opportunity_count": re.compile(r"High Opportunity:\s*(\d+)"),
    }
    text = "\n".join(lines)
    for key, pattern in patterns.items():
        match = pattern.search(text)
        if match:
            out[key] = int(match.group(1))
    return out


_KNOWN_DIMENSIONS = {"brand_name", "platform", "product_name", "campaign_name"}
_KNOWN_TARGETS = {"post_volume", "avg_sentiment_score"}
_PERF_ROW_RE = re.compile(
    r"^\s*(?P<dimension>brand_name|platform|product_name|campaign_name)\s+"
    r"(?P<target_variable>post_volume|avg_sentiment_score)\s+"
    r"(?P<best_model>.+?)\s+"
    r"(?P<final_test_r2>-?\d+(?:\.\d+)?)\s+"
    r"(?P<features_used>\d+)\s*$"
)


def _parse_model_performance(lines: list[str]) -> list[dict]:
    """Parse the pandas-to-string table; pick known dimensions/targets, use regex for the rest."""

    rows: list[dict] = []
    for raw in lines:
        stripped = raw.rstrip()
        if not stripped.strip():
            continue
        match = _PERF_ROW_RE.match(stripped)
        if not match:
            continue
        rows.append(
            {
                "dimension": match.group("dimension"),
                "target_variable": match.group("target_variable"),
                "best_model": match.group("best_model").strip(),
                "final_test_r2": float(match.group("final_test_r2")),
                "features_used": int(match.group("features_used")),
            }
        )
    return rows


def parse_report(report_path: Path | None = None) -> dict:
    src = Path(report_path) if report_path else TREND_REPORT_TXT

    if not src.exists():
        raise FileNotFoundError(f"Trend report not found at {src}")

    LOG.info("Reading report %s (%.2f MB)", src, src.stat().st_size / 1e6)

    try:
        report_text = src.read_text(encoding="utf-8")
    except Exception as exc:
        LOG.error("Failed to read %s: %s", src, exc, exc_info=True)
        raise

    summary: dict = {
        "source": str(src),
        "model_performance": [],
        "thresholds": {},
        "key_findings": {},
        "top_sentiment_combinations": [],
        "bottom_sentiment_combinations": [],
    }
    combination_rows: list[dict] = []

    for section in _iter_sections(report_text):
        lowered = section.name.lower()
        if lowered.startswith("model performance summary"):
            summary["model_performance"] = _parse_model_performance(section.lines)
        elif lowered.startswith("dynamic thresholds"):
            summary["thresholds"] = _parse_thresholds(section.lines)
        elif lowered.startswith("key findings"):
            summary["key_findings"] = _parse_key_findings(section.lines)
        elif lowered.startswith("high risk details"):
            combination_rows.extend(_parse_combination_block(section.lines, "HIGH_RISK"))
        elif lowered.startswith("high opportunity details"):
            combination_rows.extend(
                _parse_combination_block(section.lines, "HIGH_OPPORTUNITY")
            )
        elif lowered.startswith("top 3 highest sentiment"):
            summary["top_sentiment_combinations"] = _parse_top_bottom(section.lines)
        elif lowered.startswith("bottom 3 lowest sentiment"):
            summary["bottom_sentiment_combinations"] = _parse_top_bottom(section.lines)

    summary["parsed_combination_rows"] = len(combination_rows)
    LOG.info(
        "Parsed %d combinations | HIGH_RISK=%d HIGH_OPPORTUNITY=%d",
        len(combination_rows),
        sum(1 for r in combination_rows if r["category"] == "HIGH_RISK"),
        sum(1 for r in combination_rows if r["category"] == "HIGH_OPPORTUNITY"),
    )
    return {"combinations": combination_rows, "summary": summary}


def write_outputs(result: dict, csv_path: Path | None = None, json_path: Path | None = None) -> tuple[Path, Path]:
    csv_out = Path(csv_path) if csv_path else TREND_COMBINATIONS_CSV
    json_out = Path(json_path) if json_path else TREND_SUMMARY_JSON
    ensure_data_dir()

    frame = pd.DataFrame(result["combinations"])
    frame["abs_sentiment"] = frame[
        ["brand_sentiment", "product_sentiment", "campaign_sentiment"]
    ].abs().sum(axis=1)
    frame.sort_values(
        ["category", "combined_volume"], ascending=[True, False]
    ).to_csv(csv_out, index=False)

    json_out.write_text(
        json.dumps(result["summary"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    LOG.info("Wrote %s (%d rows) and %s", csv_out, len(frame), json_out)
    return csv_out, json_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse trend report -> CSV + JSON")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    result = parse_report(args.input)
    write_outputs(result, args.csv, args.json)


if __name__ == "__main__":
    main()
