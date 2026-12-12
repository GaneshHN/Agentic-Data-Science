#!/usr/bin/env python3
"""Analyze campaign performance and recommend a constrained media budget."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


DATA_FIELDS = (
    "platform",
    "placement",
    "ad_id",
    "impressions",
    "clicks",
    "conversions",
    "spend",
    "revenue",
)
REQUIREMENT_FIELDS = {
    "budget",
    "objective",
    "target_roas",
    "max_cpa",
    "allowed_platforms",
    "allowed_placements",
    "min_channel_budget",
    "max_channel_budget",
}


def _number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return number


def _normalize_rows(rows):
    normalized = []
    for row_number, row in enumerate(rows, start=1):
        missing = [field for field in DATA_FIELDS if field not in row]
        if missing:
            raise ValueError(f"row {row_number} is missing: {', '.join(missing)}")
        platform = str(row["platform"]).strip()
        placement = str(row["placement"]).strip()
        ad_id = str(row["ad_id"]).strip()
        if not platform or not placement or not ad_id:
            raise ValueError(f"row {row_number} must include platform, placement, and ad_id")

        metrics = {
            field: _number(row[field], f"row {row_number} {field}")
            for field in DATA_FIELDS[3:]
        }
        if metrics["clicks"] > metrics["impressions"]:
            raise ValueError(f"row {row_number} clicks cannot exceed impressions")
        if metrics["conversions"] > metrics["clicks"]:
            raise ValueError(f"row {row_number} conversions cannot exceed clicks")
        normalized.append(
            {
                "platform": platform,
                "placement": placement,
                "ad_id": ad_id,
                **metrics,
            }
        )
    if not normalized:
        raise ValueError("campaign data must contain at least one row")
    return normalized


def _metrics(totals):
    spend = totals["spend"]
    conversions = totals["conversions"]
    clicks = totals["clicks"]
    impressions = totals["impressions"]
    return {
        "impressions": impressions,
        "clicks": clicks,
        "conversions": conversions,
        "spend": spend,
        "revenue": totals["revenue"],
        "ctr": clicks / impressions if impressions else None,
        "conversion_rate": conversions / clicks if clicks else None,
        "cpa": spend / conversions if conversions else None,
        "roas": totals["revenue"] / spend if spend else None,
    }


def _round_metrics(metrics):
    return {
        key: round(value, 4) if value is not None else None
        for key, value in metrics.items()
    }


def _allocate_budget(channels, budget, minimum, maximum):
    count = len(channels)
    if minimum * count > budget:
        raise ValueError("budget is too small to meet min_channel_budget")
    if maximum is not None and maximum * count < budget:
        raise ValueError("budget is too large for max_channel_budget")

    allocations = {channel["key"]: minimum for channel in channels}
    remaining = budget - minimum * count
    active = {channel["key"] for channel in channels}
    scores = {channel["key"]: channel["score"] for channel in channels}

    while remaining > 1e-9 and active:
        total_score = sum(scores[key] for key in active)
        weights = (
            {key: scores[key] / total_score for key in active}
            if total_score
            else {key: 1 / len(active) for key in active}
        )
        distributed = 0.0
        capped = set()
        for key in active:
            proposed = remaining * weights[key]
            capacity = (
                maximum - allocations[key]
                if maximum is not None
                else float("inf")
            )
            addition = min(proposed, capacity)
            allocations[key] += addition
            distributed += addition
            if capacity <= proposed + 1e-9:
                capped.add(key)
        remaining -= distributed
        active -= capped
        if distributed <= 1e-9:
            break

    if remaining > 1e-6:
        raise ValueError("unable to allocate the full budget within channel limits")

    cents = {
        key: math.floor(amount * 100 + 1e-8)
        for key, amount in allocations.items()
    }
    difference = round(budget * 100) - sum(cents.values())
    order = sorted(
        channels,
        key=lambda channel: (
            -(allocations[channel["key"]] * 100 - cents[channel["key"]]),
            channel["key"],
        ),
    )
    while difference > 0:
        changed = False
        for channel in order:
            key = channel["key"]
            if maximum is None or cents[key] < round(maximum * 100):
                cents[key] += 1
                difference -= 1
                changed = True
                if difference == 0:
                    break
        if not changed:
            raise ValueError("unable to allocate the full budget within channel limits")
    while difference < 0:
        changed = False
        for channel in reversed(order):
            key = channel["key"]
            if cents[key] > round(minimum * 100):
                cents[key] -= 1
                difference += 1
                changed = True
                if difference == 0:
                    break
        if not changed:
            raise ValueError("unable to allocate the full budget within channel limits")
    return {key: amount / 100 for key, amount in cents.items()}


def analyze_campaign(rows, requirements):
    """Return ad evaluations and a budget recommendation for campaign rows."""
    if not isinstance(requirements, dict):
        raise ValueError("requirements must be a JSON object")
    unknown = set(requirements) - REQUIREMENT_FIELDS
    if unknown:
        raise ValueError(f"unknown requirement(s): {', '.join(sorted(unknown))}")
    if "budget" not in requirements:
        raise ValueError("requirements must include budget")
    budget = round(_number(requirements["budget"], "budget"), 2)
    if budget <= 0:
        raise ValueError("budget must be greater than zero")

    objective = requirements.get("objective", "revenue")
    if objective not in ("revenue", "conversions"):
        raise ValueError("objective must be 'revenue' or 'conversions'")
    target_roas = (
        _number(requirements["target_roas"], "target_roas")
        if requirements.get("target_roas") is not None
        else None
    )
    max_cpa = (
        _number(requirements["max_cpa"], "max_cpa")
        if requirements.get("max_cpa") is not None
        else None
    )
    minimum = round(
        _number(requirements.get("min_channel_budget", 0), "min_channel_budget"), 2
    )
    maximum = (
        round(_number(requirements["max_channel_budget"], "max_channel_budget"), 2)
        if requirements.get("max_channel_budget") is not None
        else None
    )
    if maximum is not None and minimum > maximum:
        raise ValueError("min_channel_budget cannot exceed max_channel_budget")

    allowed_platforms = requirements.get("allowed_platforms")
    allowed_placements = requirements.get("allowed_placements")
    if allowed_platforms is not None and (
        not isinstance(allowed_platforms, list)
        or not all(isinstance(value, str) for value in allowed_platforms)
    ):
        raise ValueError("allowed_platforms must be a list of strings")
    if allowed_placements is not None and (
        not isinstance(allowed_placements, list)
        or not all(isinstance(value, str) for value in allowed_placements)
    ):
        raise ValueError("allowed_placements must be a list of strings")

    normalized = _normalize_rows(rows)
    ad_totals = defaultdict(lambda: defaultdict(float))
    channel_totals = defaultdict(lambda: defaultdict(float))
    for row in normalized:
        ad_key = (row["platform"], row["placement"], row["ad_id"])
        channel_key = (row["platform"], row["placement"])
        for field in DATA_FIELDS[3:]:
            ad_totals[ad_key][field] += row[field]
            channel_totals[channel_key][field] += row[field]

    ads = []
    for (platform, placement, ad_id), totals in sorted(ad_totals.items()):
        metrics = _metrics(totals)
        ads.append(
            {
                "platform": platform,
                "placement": placement,
                "ad_id": ad_id,
                **_round_metrics(metrics),
                "meets_targets": _meets_targets(metrics, target_roas, max_cpa),
            }
        )

    candidates = []
    for (platform, placement), totals in sorted(channel_totals.items()):
        if allowed_platforms is not None and platform not in allowed_platforms:
            continue
        if allowed_placements is not None and placement not in allowed_placements:
            continue
        metrics = _metrics(totals)
        score = (
            metrics["revenue"] / metrics["spend"]
            if objective == "revenue" and metrics["spend"]
            else metrics["conversions"] / metrics["spend"]
            if objective == "conversions" and metrics["spend"]
            else 0.0
        )
        candidates.append(
            {
                "key": (platform, placement),
                "platform": platform,
                "placement": placement,
                "metrics": metrics,
                "score": score,
                "meets_targets": _meets_targets(metrics, target_roas, max_cpa),
            }
        )
    if not candidates:
        raise ValueError("no campaign channels match the allowed platforms and placements")

    eligible = [channel for channel in candidates if channel["meets_targets"]]
    target_fallback = bool(target_roas is not None or max_cpa is not None) and not eligible
    selected = eligible or candidates
    allocations = _allocate_budget(selected, budget, minimum, maximum)

    recommendations = []
    projected_revenue = 0.0
    projected_conversions = 0.0
    for channel in selected:
        allocation = allocations[channel["key"]]
        metrics = channel["metrics"]
        revenue_per_dollar = metrics["revenue"] / metrics["spend"] if metrics["spend"] else 0
        conversions_per_dollar = (
            metrics["conversions"] / metrics["spend"] if metrics["spend"] else 0
        )
        projected_revenue += allocation * revenue_per_dollar
        projected_conversions += allocation * conversions_per_dollar
        recommendations.append(
            {
                "platform": channel["platform"],
                "placement": channel["placement"],
                "budget": round(allocation, 2),
                "historical_roas": round(metrics["roas"], 4)
                if metrics["roas"] is not None
                else None,
                "historical_cpa": round(metrics["cpa"], 2)
                if metrics["cpa"] is not None
                else None,
                "expected_revenue": round(allocation * revenue_per_dollar, 2),
                "expected_conversions": round(allocation * conversions_per_dollar, 2),
                "meets_targets": channel["meets_targets"],
            }
        )
    recommendations.sort(key=lambda item: (-item["budget"], item["platform"], item["placement"]))

    notes = [
        "Projections assume each channel maintains its historical average performance; "
        "they are estimates, not guarantees."
    ]
    if target_fallback:
        notes.append(
            "No channel met all performance targets; budget was allocated across allowed "
            "channels using the selected objective instead."
        )

    return {
        "objective": objective,
        "budget": round(budget, 2),
        "ads": ads,
        "recommendations": recommendations,
        "projected_revenue": round(projected_revenue, 2),
        "projected_conversions": round(projected_conversions, 2),
        "targets_met": not target_fallback,
        "notes": notes,
    }


def _meets_targets(metrics, target_roas, max_cpa):
    if target_roas is not None and (
        metrics["roas"] is None or metrics["roas"] < target_roas
    ):
        return False
    if max_cpa is not None and (metrics["cpa"] is None or metrics["cpa"] > max_cpa):
        return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate marketing ads and recommend a platform/placement budget."
    )
    parser.add_argument("campaign_csv", type=Path, help="campaign performance CSV")
    parser.add_argument("requirements_json", type=Path, help="client requirements JSON")
    parser.add_argument("-o", "--output", type=Path, help="write JSON output to this file")
    args = parser.parse_args(argv)

    try:
        with args.campaign_csv.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            missing = set(DATA_FIELDS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"campaign CSV is missing columns: {', '.join(sorted(missing))}")
            result = analyze_campaign(reader, json.loads(args.requirements_json.read_text()))
        output = json.dumps(result, indent=2)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
