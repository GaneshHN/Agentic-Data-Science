"""Validated CSV request ingestion, brief parsing, and request understanding (Phases 2 & 3)."""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


REQUIRED_REQUEST_COLUMNS = [
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
]


class MarketingRequestRow(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: Optional[str] = None
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    @field_validator("case_id", "campaign_id", "question", "as_of", "objective", "success_event", "secondary_metric")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        val = (v or "").strip()
        if not val:
            raise ValueError("Required text field cannot be empty.")
        return val

    @field_validator("as_of")
    @classmethod
    def _valid_iso_date(cls, v: str) -> str:
        date.fromisoformat(v.strip())
        return v.strip()

    @field_validator("decision_deadline")
    @classmethod
    def _valid_optional_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not str(v).strip():
            return None
        s = str(v).strip()
        date.fromisoformat(s)
        return s

    @field_validator("budget_usd")
    @classmethod
    def _non_negative_budget(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"budget_usd cannot be negative: {v}")
        return float(v)

    @field_validator("secondary_operator")
    @classmethod
    def _valid_operator(cls, v: str) -> str:
        s = (v or "").strip()
        if s not in ("<=", ">=", "<", ">", "=="):
            raise ValueError(f"Unsupported secondary_operator: {s}")
        return s


class ParsedBriefSummary(BaseModel):
    campaign_id: str
    brief_file: str
    title: Optional[str] = None
    summary: Optional[str] = None
    primary_metric_desc: Optional[str] = None
    qualifying_outcome_desc: Optional[str] = None
    total_budget_text: Optional[str] = None
    testing_allowance_text: Optional[str] = None
    decision_deadline_text: Optional[str] = None
    raw_content: str


class StructuredRequestContext(BaseModel):
    case_id: str
    campaign_id: str
    objective: str
    success_event: str
    budget_usd: float
    as_of: str
    decision_deadline: Optional[str] = None
    decision_window_days: Optional[int] = None
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_constraint: dict[str, Any]
    target_audiences: list[str] = Field(default_factory=list)
    platform_preferences: list[str] = Field(default_factory=list)
    eligible_placements: list[dict[str, Any]] = Field(default_factory=list)
    ineligible_placements: list[dict[str, Any]] = Field(default_factory=list)
    requires_creative_inspection: bool = False
    requires_ab_analysis_or_proposal: bool = False
    mentions_test_cost_or_deadline: bool = False
    brief_summary: Optional[ParsedBriefSummary] = None
    question: str


def _parse_optional_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if s == "":
        return None
    return float(s)


def load_marketing_requests(csv_path: Path) -> list[MarketingRequestRow]:
    """Load and validate a marketing requests CSV into typed MarketingRequestRow objects."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Marketing requests CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header row: {csv_path}")
        missing_cols = [c for c in REQUIRED_REQUEST_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required CSV columns {missing_cols} in {csv_path}")

        rows: list[MarketingRequestRow] = []
        seen_ids: set[str] = set()
        for idx, raw in enumerate(reader, start=2):
            cid = (raw.get("case_id") or "").strip()
            if cid in seen_ids:
                raise ValueError(f"Duplicate case_id '{cid}' at line {idx} in {csv_path}")
            seen_ids.add(cid)
            rows.append(
                MarketingRequestRow(
                    case_id=cid,
                    campaign_id=(raw.get("campaign_id") or "").strip(),
                    question=(raw.get("question") or "").strip(),
                    as_of=(raw.get("as_of") or "").strip(),
                    decision_deadline=raw.get("decision_deadline"),
                    budget_usd=float(raw["budget_usd"]),
                    objective=(raw.get("objective") or "").strip(),
                    success_event=(raw.get("success_event") or "").strip(),
                    outcome_value_usd=_parse_optional_float(raw.get("outcome_value_usd")),
                    incentive_cost_usd=_parse_optional_float(raw.get("incentive_cost_usd")),
                    secondary_metric=(raw.get("secondary_metric") or "").strip(),
                    secondary_operator=(raw.get("secondary_operator") or "").strip(),
                    secondary_limit_pct=float(raw["secondary_limit_pct"]),
                )
            )
    return rows


def parse_campaign_brief(campaign_id: str, brief_file: str, content: str) -> ParsedBriefSummary:
    """Extract structured sections from a campaign brief markdown file without inventing missing values."""
    title_m = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    about_m = re.search(r"##\s+What the campaign is about\s+(.+?)(?=\n##|\Z)", content, re.DOTALL)
    pm_m = re.search(r"\*\*Primary metric\*\*\s+(.+)", content)
    qo_m = re.search(r"\*\*Qualifying outcome\*\*\s+(.+)", content)
    tb_m = re.search(r"\*\*Total budget\*\*\s+(.+)", content)
    ta_m = re.search(r"\*\*Testing allowance\*\*\s+(.+)", content)
    dd_m = re.search(r"\*\*Decision deadline\*\*\s+(.+)", content)
    return ParsedBriefSummary(
        campaign_id=campaign_id,
        brief_file=brief_file,
        title=title_m.group(1).strip() if title_m else None,
        summary=about_m.group(1).strip() if about_m else None,
        primary_metric_desc=pm_m.group(1).strip() if pm_m else None,
        qualifying_outcome_desc=qo_m.group(1).strip() if qo_m else None,
        total_budget_text=tb_m.group(1).strip() if tb_m else None,
        testing_allowance_text=ta_m.group(1).strip() if ta_m else None,
        decision_deadline_text=dd_m.group(1).strip() if dd_m else None,
        raw_content=content,
    )


def build_request_context(
    req: MarketingRequestRow,
    scopes: list[dict[str, Any]],
    brief_summary: Optional[ParsedBriefSummary] = None,
) -> StructuredRequestContext:
    """Build a structured request understanding object combining request fields, scopes, and brief."""
    window_days: Optional[int] = None
    if req.decision_deadline:
        window_days = (date.fromisoformat(req.decision_deadline) - date.fromisoformat(req.as_of)).days

    audiences = sorted({str(s["audience"]) for s in scopes if s.get("eligible") and s.get("audience")})
    if not audiences:
        audiences = sorted({str(s["audience"]) for s in scopes if s.get("audience")})

    platforms = sorted({
        f"{s.get('platform')}/{s.get('channel')} ({s.get('os') or 'any'}, {s.get('language') or 'any'})"
        for s in scopes
        if s.get("eligible")
    })
    eligible_placements = [
        {
            "scope_id": s["scope_id"],
            "country": s.get("country"),
            "region": s.get("region"),
            "platform": s.get("platform"),
            "channel": s.get("channel"),
            "device": s.get("device"),
            "os": s.get("os"),
            "language": s.get("language"),
            "age_band": s.get("age_band"),
            "max_spend_usd": s.get("max_spend_usd"),
        }
        for s in scopes
        if s.get("eligible")
    ]
    ineligible_placements = [
        {
            "scope_id": s["scope_id"],
            "country": s.get("country"),
            "region": s.get("region"),
            "audience": s.get("audience"),
            "platform": s.get("platform"),
            "channel": s.get("channel"),
            "os": s.get("os"),
            "language": s.get("language"),
            "age_band": s.get("age_band"),
        }
        for s in scopes
        if not s.get("eligible")
    ]

    q_lower = req.question.lower()
    creative_kw = (
        "video", "image", "still", "copy", "cta", "caption", "headline", "opening",
        "frame", "shot", "timestamp", "creative", "peer", "competitor", "cup", "poster",
        "language", "brief",
    )
    ab_kw = ("a/b", "ab ", "test", "comparison", "arm", "follow-up", "isolate", "compare")
    cost_deadline_kw = ("fee", "per arm", "test cost", "test budget", "settle", "days to", "before")

    return StructuredRequestContext(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        objective=req.objective,
        success_event=req.success_event,
        budget_usd=req.budget_usd,
        as_of=req.as_of,
        decision_deadline=req.decision_deadline,
        decision_window_days=window_days,
        outcome_value_usd=req.outcome_value_usd,
        incentive_cost_usd=req.incentive_cost_usd,
        secondary_constraint={
            "metric": req.secondary_metric,
            "operator": req.secondary_operator,
            "limit_pct": req.secondary_limit_pct,
        },
        target_audiences=audiences,
        platform_preferences=platforms,
        eligible_placements=eligible_placements,
        ineligible_placements=ineligible_placements,
        requires_creative_inspection=any(k in q_lower for k in creative_kw),
        requires_ab_analysis_or_proposal=any(k in q_lower for k in ab_kw),
        mentions_test_cost_or_deadline=any(k in q_lower for k in cost_deadline_kw),
        brief_summary=brief_summary,
        question=req.question,
    )
