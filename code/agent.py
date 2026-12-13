"""Gemini multi-turn tool-calling agent for marketing campaign budget planning (Phase 8)."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from google import genai
from google.genai import types

from data_tools import MarketingDataToolkit
from request_parser import MarketingRequestRow, build_request_context, parse_campaign_brief
from schemas import CampaignPlanOutput
from usage_tracker import UsageTracker

logger = logging.getLogger("orchestrate.agent")


SYSTEM_INSTRUCTION = """You are a senior marketing analytics & media-planning agent at an agency.
Your job is to inspect all evidence available by the request's `as_of` cutoff date for a client campaign request and output a rigorous, fully grounded campaign plan.

Follow these core rules strictly:
1. EVIDENCE RETRIEVAL & CUTOFF (`as_of`):
   - Start by calling `get_case_evidence_bundle` to retrieve the brief, scopes, active limits, performance metrics, deterministic optimal budget allocation, A/B tests, campaign/peer ads, and video segments up to `as_of` in one fast call.
   - Whenever `requires_creative_inspection=true` or the question asks about images, videos, opening shots, timestamps, visual differences, cup/item counts, or peer creatives, ALSO call `inspect_ad_media` (VLM inspection) for the relevant `ad_id`(s) and `get_video_segments` (for peer videos if needed) rather than guessing.
   - Use ONLY evidence reported/effective on or before `as_of`. If a metric report has status `pending` (e.g., settles after `as_of`) or `unavailable`, do NOT treat it as confirmed and do NOT assume a pending test will pass.

2. ALLOCATIONS & CONSTRAINTS:
   - Fund ONLY eligible scopes (`eligible == true`) and variants whose secondary metric is confirmed to meet the client's limit (`meets_limit == true`) and whose primary performance is confirmed.
   - Respect ALL spend caps: `scope_max_spend_usd`, active `ad_limits` (`effective_max_spend_usd`, `remaining_capacity`), and total `budget_usd`.
   - Optimize for the client's `objective`:
     * `cost_per_outcome`: lower USD per qualifying outcome is better.
     * `max_confirmed_outcomes`: more qualifying outcomes (subject to budget and caps) is better.
     * `net_value`: `qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd`; rank eligible options by net value / net contribution per dollar of spend.
   - Leave any unsupported, capped-out, or unconfirmed budget in `unallocated_budget_usd` so `sum(allocations) + unallocated_budget_usd == budget_usd`.
   - Never fabricate or invent numbers. Call `verify_plan_constraints` with your planned allocations and decision_metrics before finalizing.

3. STRUCTURED OUTPUT FIELDS:
   - `decision_metrics_json`: Include the primary and secondary metrics for every ad & scope that affects your decision (winners, rejected/failed variants, pending variants, and key scopes mentioned in the question), with exact `spend_usd`, `qualifying_outcomes`, `status` (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`), `operator`, `limit`, and `meets_limit` (`true`, `false`, or `null`).
   - `creative_recommendations_json`: Include concrete creative edits or new creative briefs when the request or evidence calls for one. Cite exact `reference` (e.g. `00:03-00:04`, exact copy sentence, or observed image detail), `source_id` (e.g. `video-segment_02` or `ad_139`), and `reason`. Use `ad_variant_id: null` for a brand-new creative concept with no base variant.
   - `comparisons_json`:
     * For completed tests reported by `as_of`, set `status: "analyzed"`, use the recorded `comparison_id` and `arms` IDs, list `varied` and `held_fixed`, and write a precise `finding` with primary & secondary numbers and whether the secondary limit was met. Do not claim a winner if `validity_analysis.sufficient_evidence` is false.
     * When more evidence is needed or requested, add a `status: "proposed"` entry (`comparison_id: null`) naming short `arms`, `varied`, `held_fixed`, and a specific `decision_rule`. If the request specifies test prices/fees or a deadline for using test results, call `check_proposed_test_feasibility` and include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and (when a test-result deadline is given) `fits_deadline`.
   - `evidence_refs_json`: Cite exact `source_id`s you relied on (`case_id`, `scope_id`, `delivery_id`, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `ab-test_*`, `video-segment_*`, `ad_*`) with concise `detail` notes.
   - `rationale`: Write a concise, accurate summary explaining the allocation, any unallocated budget, metric limits, creative/test findings, and directly answering every sub-question in the client's prompt.
"""


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for Gemini API calls."""

    def __init__(self, rpm: float = 0.0) -> None:
        self.min_interval = (60.0 / rpm) if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self.min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


class CampaignPlannerAgent:
    """Multi-turn tool-calling Gemini agent that produces CampaignPlanOutput + trace."""

    def __init__(
        self,
        toolkit: MarketingDataToolkit,
        model: Optional[str] = None,
        client: Optional[genai.Client] = None,
        usage_tracker: Optional[UsageTracker] = None,
        max_tool_turns: int = 8,
        rate_limiter: Optional[RateLimiter] = None,
    ) -> None:
        self.toolkit = toolkit
        self.model = model or os.getenv("GEMINI_AGENT_MODEL", "gemini-3.5-flash-lite")
        self._client = client
        self.usage_tracker = usage_tracker
        self.max_tool_turns = max_tool_turns
        self.rate_limiter = rate_limiter

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _tool_declarations(self) -> list[types.FunctionDeclaration]:
        return [
            types.FunctionDeclaration(
                name="get_case_evidence_bundle",
                description="Consolidated as_of-aware retrieval: brief, scopes, active limits, performance metrics, optimal allocation, A/B tests, ads/peer ads, and video segments.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "campaign_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                        "budget_usd": types.Schema(type=types.Type.NUMBER),
                        "objective": types.Schema(type=types.Type.STRING),
                        "success_event": types.Schema(type=types.Type.STRING),
                        "secondary_metric": types.Schema(type=types.Type.STRING),
                        "secondary_operator": types.Schema(type=types.Type.STRING),
                        "secondary_limit_pct": types.Schema(type=types.Type.NUMBER),
                        "outcome_value_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                        "incentive_cost_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                    },
                    required=[
                        "case_id",
                        "campaign_id",
                        "as_of",
                        "budget_usd",
                        "objective",
                        "success_event",
                        "secondary_metric",
                        "secondary_operator",
                        "secondary_limit_pct",
                    ],
                ),
            ),
            types.FunctionDeclaration(
                name="get_campaign_brief",
                description="Retrieve and parse the campaign brief markdown for campaign_id.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"campaign_id": types.Schema(type=types.Type.STRING)},
                    required=["campaign_id"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_case_scopes_and_limits",
                description="Retrieve all scopes (eligible and ineligible) for case_id and active/upcoming ad_limits at as_of.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                    },
                    required=["case_id", "as_of"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_performance_by_scope",
                description=(
                    "Query deliveries, ad metadata, latest outcome_reports and secondary_reports up to as_of, "
                    "pool multi-delivery (scope_id, ad_id) pairs, and compute primary, secondary, and funnel metrics (CTR/CPC/CVR/CPA/ROAS)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                        "objective": types.Schema(type=types.Type.STRING),
                        "success_event": types.Schema(type=types.Type.STRING),
                        "secondary_metric": types.Schema(type=types.Type.STRING),
                        "secondary_operator": types.Schema(type=types.Type.STRING),
                        "secondary_limit_pct": types.Schema(type=types.Type.NUMBER),
                        "outcome_value_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                        "incentive_cost_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                    },
                    required=[
                        "case_id",
                        "as_of",
                        "objective",
                        "success_event",
                        "secondary_metric",
                        "secondary_operator",
                        "secondary_limit_pct",
                    ],
                ),
            ),
            types.FunctionDeclaration(
                name="compare_alternatives",
                description="Deterministically compare and rank eligible ad alternatives within each scope at as_of.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                        "objective": types.Schema(type=types.Type.STRING),
                        "success_event": types.Schema(type=types.Type.STRING),
                        "secondary_metric": types.Schema(type=types.Type.STRING),
                        "secondary_operator": types.Schema(type=types.Type.STRING),
                        "secondary_limit_pct": types.Schema(type=types.Type.NUMBER),
                        "outcome_value_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                        "incentive_cost_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                    },
                    required=[
                        "case_id",
                        "as_of",
                        "objective",
                        "success_event",
                        "secondary_metric",
                        "secondary_operator",
                        "secondary_limit_pct",
                    ],
                ),
            ),
            types.FunctionDeclaration(
                name="recommend_budget_allocation",
                description="Compute deterministic constrained optimal budget allocations respecting eligibility, scope/ad caps, and secondary limits.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                        "budget_usd": types.Schema(type=types.Type.NUMBER),
                        "objective": types.Schema(type=types.Type.STRING),
                        "success_event": types.Schema(type=types.Type.STRING),
                        "secondary_metric": types.Schema(type=types.Type.STRING),
                        "secondary_operator": types.Schema(type=types.Type.STRING),
                        "secondary_limit_pct": types.Schema(type=types.Type.NUMBER),
                        "outcome_value_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                        "incentive_cost_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                    },
                    required=[
                        "case_id",
                        "as_of",
                        "budget_usd",
                        "objective",
                        "success_event",
                        "secondary_metric",
                        "secondary_operator",
                        "secondary_limit_pct",
                    ],
                ),
            ),
            types.FunctionDeclaration(
                name="get_ab_tests",
                description="Retrieve completed A/B comparisons reported by as_of with validity, parity, and confounding analysis.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "campaign_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                        "objective": types.Schema(type=types.Type.STRING),
                        "success_event": types.Schema(type=types.Type.STRING, nullable=True),
                        "secondary_metric": types.Schema(type=types.Type.STRING, nullable=True),
                        "secondary_operator": types.Schema(type=types.Type.STRING, nullable=True),
                        "secondary_limit_pct": types.Schema(type=types.Type.NUMBER, nullable=True),
                    },
                    required=["case_id", "campaign_id", "as_of"],
                ),
            ),
            types.FunctionDeclaration(
                name="check_proposed_test_feasibility",
                description="Deterministically compute proposed A/B test estimated_cost_usd, fits_budget, and fits_deadline.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "arm_cost_usd": types.Schema(type=types.Type.NUMBER),
                        "num_arms": types.Schema(type=types.Type.INTEGER),
                        "one_time_fee_usd": types.Schema(type=types.Type.NUMBER),
                        "available_for_test_usd": types.Schema(type=types.Type.NUMBER),
                        "as_of": types.Schema(type=types.Type.STRING, nullable=True),
                        "test_needed_by": types.Schema(type=types.Type.STRING, nullable=True),
                        "delivery_days": types.Schema(type=types.Type.INTEGER),
                        "reporting_wait_days": types.Schema(type=types.Type.INTEGER),
                    },
                    required=["arm_cost_usd", "available_for_test_usd"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_ads_and_peer_benchmarks",
                description="Retrieve all client and peer ads for campaign_id (copy, CTA, media_path) plus peer delivery/outcome reports up to as_of.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "campaign_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                    },
                    required=["campaign_id", "as_of"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_video_segments",
                description="Retrieve timestamped video segment engagement metrics (playbacks, retention, CTA clicks) reported by as_of.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "ad_id_or_delivery_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                    },
                    required=["ad_id_or_delivery_id", "as_of"],
                ),
            ),
            types.FunctionDeclaration(
                name="inspect_ad_media",
                description="Inspect an ad's actual .jpg image or .mp4 video using the Gemini VLM Creative Inspector.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "ad_id": types.Schema(type=types.Type.STRING),
                        "focus_question": types.Schema(type=types.Type.STRING),
                    },
                    required=["ad_id"],
                ),
            ),
            types.FunctionDeclaration(
                name="verify_plan_constraints",
                description="Deterministically verify proposed allocations, unallocated_budget_usd, and decision_metrics against eligibility, caps, budget, and secondary limits.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "case_id": types.Schema(type=types.Type.STRING),
                        "as_of": types.Schema(type=types.Type.STRING),
                        "budget_usd": types.Schema(type=types.Type.NUMBER),
                        "objective": types.Schema(type=types.Type.STRING),
                        "success_event": types.Schema(type=types.Type.STRING),
                        "secondary_metric": types.Schema(type=types.Type.STRING),
                        "secondary_operator": types.Schema(type=types.Type.STRING),
                        "secondary_limit_pct": types.Schema(type=types.Type.NUMBER),
                        "allocations": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(
                                type=types.Type.OBJECT,
                                properties={
                                    "ad_variant_id": types.Schema(type=types.Type.STRING),
                                    "scope": types.Schema(
                                        type=types.Type.OBJECT,
                                        properties={"scope_id": types.Schema(type=types.Type.STRING)},
                                        required=["scope_id"],
                                    ),
                                    "allocation_usd": types.Schema(type=types.Type.NUMBER),
                                },
                                required=["ad_variant_id", "scope", "allocation_usd"],
                            ),
                        ),
                        "unallocated_budget_usd": types.Schema(type=types.Type.NUMBER),
                        "outcome_value_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                        "incentive_cost_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                    },
                    required=[
                        "case_id",
                        "as_of",
                        "budget_usd",
                        "objective",
                        "success_event",
                        "secondary_metric",
                        "secondary_operator",
                        "secondary_limit_pct",
                        "allocations",
                        "unallocated_budget_usd",
                    ],
                ),
            ),
        ]

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = getattr(self.toolkit, name, None)
        if fn is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            return fn(**args)
        except Exception as exc:
            logger.warning("Tool %s failed: %s", name, exc)
            return {"error": f"Tool '{name}' raised {type(exc).__name__}: {exc}"}

    def _generate_with_retry(
        self,
        contents: list[Any],
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        last_err: Optional[Exception] = None
        for attempt in range(7):
            try:
                if self.rate_limiter is not None:
                    self.rate_limiter.wait()
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                if self.usage_tracker is not None:
                    self.usage_tracker.record_response("agent", self.model, resp)
                if not getattr(resp, "candidates", None):
                    raise ValueError("Gemini returned empty candidates list.")
                return resp
            except Exception as exc:
                last_err = exc
                status_code = getattr(exc, "code", None)
                err_str = str(exc)
                is_auth_or_bad_req = (
                    status_code in (400, 401, 403, 404)
                    or "API_KEY_INVALID" in err_str
                    or "PERMISSION_DENIED" in err_str
                )
                is_daily_quota = "GenerateRequestsPerDay" in err_str or "PerDay" in err_str
                logger.warning("Agent API call attempt %d failed: %s", attempt + 1, type(exc).__name__)
                if is_auth_or_bad_req or is_daily_quota:
                    raise RuntimeError(f"Non-retryable Gemini API error: {exc}") from exc
                delay_m = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", err_str)
                sleep_s = float(delay_m.group(1)) + 2.0 if delay_m else min(30.0, 2.0 * (2 ** attempt))
                time.sleep(min(65.0, sleep_s))
        raise RuntimeError(f"Gemini agent request failed after retries: {last_err}")

    def _build_structured_context(self, request_row: dict[str, Any]) -> dict[str, Any]:
        req_model = MarketingRequestRow(
            case_id=request_row["case_id"],
            campaign_id=request_row["campaign_id"],
            question=request_row["question"],
            as_of=request_row["as_of"],
            decision_deadline=request_row.get("decision_deadline"),
            budget_usd=float(request_row["budget_usd"]),
            objective=request_row["objective"],
            success_event=request_row["success_event"],
            outcome_value_usd=(
                float(request_row["outcome_value_usd"])
                if request_row.get("outcome_value_usd") not in (None, "")
                else None
            ),
            incentive_cost_usd=(
                float(request_row["incentive_cost_usd"])
                if request_row.get("incentive_cost_usd") not in (None, "")
                else None
            ),
            secondary_metric=request_row["secondary_metric"],
            secondary_operator=request_row["secondary_operator"],
            secondary_limit_pct=float(request_row["secondary_limit_pct"]),
        )
        scopes_info = self.toolkit.get_case_scopes_and_limits(req_model.case_id, req_model.as_of)
        brief_info = self.toolkit.get_campaign_brief(req_model.campaign_id)
        brief_summary = None
        if "content" in brief_info:
            brief_summary = parse_campaign_brief(
                req_model.campaign_id, brief_info["brief_file"], brief_info["content"]
            )
        ctx = build_request_context(req_model, scopes_info["scopes"], brief_summary)
        return ctx.model_dump(exclude={"brief_summary": {"raw_content"}})

    def run_case(self, request_row: dict[str, str], trace_dir: Optional[Path] = None) -> dict[str, Any]:
        """Run the multi-turn agent on a single marketing request row and return plan + trace."""
        case_id = request_row["case_id"]
        budget_usd = float(request_row["budget_usd"])
        outcome_val = float(request_row["outcome_value_usd"]) if request_row.get("outcome_value_usd") else None
        incentive_cost = float(request_row["incentive_cost_usd"]) if request_row.get("incentive_cost_usd") else None
        sec_limit = float(request_row["secondary_limit_pct"])

        parsed_context = self._build_structured_context(request_row)

        user_prompt = (
            "Analyze the following marketing budget request and produce the final campaign plan.\n\n"
            f"Parsed Request Context:\n{json.dumps(parsed_context, indent=2, ensure_ascii=False)}\n\n"
            "Instructions:\n"
            "1. Call `get_case_evidence_bundle` first. If visual/video/test-feasibility details matter, call `inspect_ad_media` for ALL relevant ads in parallel in a single turn (and `check_proposed_test_feasibility` if applicable).\n"
            "2. Do NOT call `verify_plan_constraints` as a separate turn—deterministic verification runs automatically during synthesis.\n"
            "3. Once you have retrieved the needed evidence, output a brief 1-sentence confirmation to proceed to structured JSON synthesis."
        )

        tool_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_budget=1024),
            tools=[types.Tool(function_declarations=self._tool_declarations())],
        )

        contents: list[Any] = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
        ]
        trace_steps: list[dict[str, Any]] = []
        called_tools: set[str] = set()

        for turn in range(self.max_tool_turns):
            response = self._generate_with_retry(contents=contents, config=tool_config)
            candidate = response.candidates[0]
            if candidate.content is not None:
                contents.append(candidate.content)

            fn_calls = response.function_calls or []
            if not fn_calls:
                trace_steps.append({
                    "turn": turn + 1,
                    "type": "agent_summary",
                    "text": (response.text or "").strip(),
                })
                break

            fn_response_parts: list[types.Part] = []
            for call in fn_calls:
                args = dict(call.args or {})
                result = self._execute_tool(call.name, args)
                called_tools.add(call.name)
                # Trim bulky raw arrays before feeding tool output back to LLM context
                compact_result = result
                if call.name == "get_performance_by_scope" and isinstance(result, dict) and "candidates" in result:
                    compact_cands = []
                    for c in result["candidates"]:
                        compact_cands.append({
                            "scope_id": c["scope_id"],
                            "ad_id": c["ad_id"],
                            "eligible": c["eligible"],
                            "scope_details": c["scope_details"],
                            "ad_details": c["ad_details"],
                            "delivery_ids": c["delivery_ids"],
                            "pooled_spend_usd": c["pooled_spend_usd"],
                            "pooled_impressions": c["pooled_impressions"],
                            "pooled_clicks": c["pooled_clicks"],
                            "qualifying_outcomes": c["qualifying_outcomes"],
                            "performance_bundle": c["performance_bundle"],
                            "outcome_report_ids": [o["report_id"] for o in c.get("outcome_reports", [])],
                            "funnel_reports": [
                                {"report_id": f["report_id"], "event": f["event"], "count": f["count"], "settles_on": f["settles_on"]}
                                for f in c.get("funnel_reports", [])
                            ],
                            "outcome_settles_on": c["outcome_settles_on"],
                            "primary": c["primary"],
                            "secondary": c["secondary"],
                            "secondary_report_ids": [s["report_id"] for s in c.get("secondary_reports", [])],
                            "other_secondary_reports": [
                                {"report_id": s["report_id"], "metric": s["metric"], "numerator": s["numerator"], "denominator": s["denominator"], "window_days": s["window_days"], "settles_on": s["settles_on"]}
                                for s in c.get("other_secondary_reports", [])
                            ],
                            "active_ad_limit": c["active_ad_limit"],
                            "effective_max_spend_usd": c["effective_max_spend_usd"],
                        })
                    compact_result = {
                        "case_id": result["case_id"],
                        "as_of": result["as_of"],
                        "objective": result["objective"],
                        "success_event": result["success_event"],
                        "upcoming_ad_limits_reported_by_as_of": result.get("upcoming_ad_limits_reported_by_as_of", []),
                        "candidates": compact_cands,
                    }
                trace_steps.append({
                    "turn": turn + 1,
                    "type": "tool_call",
                    "tool": call.name,
                    "args": args,
                    "result_preview": json.dumps(compact_result, ensure_ascii=False)[:1500],
                })
                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": compact_result},
                    )
                )
            contents.append(types.Content(role="user", parts=fn_response_parts))

        struct_prompt = (
            "Now synthesize everything you observed from the tool calls into the exact `CampaignPlanOutput` JSON schema. "
            "Use exact IDs, exact numbers from the tool outputs, compact `rationale`, and valid `evidence_refs_json`. "
            f"IMPORTANT: The available budget for THIS specific request is budget_usd={budget_usd} "
            "(do NOT substitute the campaign brief's overall multi-case budget). "
            f"Ensure sum(allocation_usd) + unallocated_budget_usd == {budget_usd}."
        )
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=struct_prompt)]))

        struct_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_budget=2048),
            response_mime_type="application/json",
            response_schema=CampaignPlanOutput,
        )

        plan: Optional[CampaignPlanOutput] = None
        verification: dict[str, Any] = {}
        for fix_attempt in range(3):
            struct_resp = self._generate_with_retry(contents=contents, config=struct_config)
            raw_json = (struct_resp.text or "").strip()
            try:
                plan = CampaignPlanOutput.model_validate_json(raw_json)
            except Exception as exc:
                logger.warning("Structured JSON validation failed for %s (attempt %d): %s", case_id, fix_attempt + 1, exc)
                trace_steps.append({
                    "turn": f"synthesis_{fix_attempt + 1}",
                    "type": "schema_validation_error",
                    "error": str(exc),
                })
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=f"Your output failed CampaignPlanOutput JSON validation ({exc}). Return valid JSON only."
                            )
                        ],
                    )
                )
                continue

            alloc_dicts = [a.model_dump() for a in plan.allocations_json]
            dm_dicts = [m.model_dump() for m in plan.decision_metrics_json]
            verification = self.toolkit.verify_plan_constraints(
                case_id=case_id,
                as_of=request_row["as_of"],
                budget_usd=budget_usd,
                objective=request_row["objective"],
                success_event=request_row["success_event"],
                secondary_metric=request_row["secondary_metric"],
                secondary_operator=request_row["secondary_operator"],
                secondary_limit_pct=sec_limit,
                allocations=alloc_dicts,
                unallocated_budget_usd=plan.unallocated_budget_usd,
                outcome_value_usd=outcome_val,
                incentive_cost_usd=incentive_cost,
                decision_metrics=dm_dicts,
            )
            trace_steps.append({
                "turn": f"synthesis_{fix_attempt + 1}",
                "type": "constraint_verification",
                "verification": verification,
            })
            if verification["valid"]:
                break
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                f"Your structured plan failed deterministic constraint verification for request budget_usd={budget_usd} "
                                "with these errors:\n"
                                f"{json.dumps(verification['errors'], indent=2)}\n"
                                f"Expected unallocated_budget_usd = {verification.get('expected_unallocated_budget_usd')}. "
                                "Fix these constraint violations strictly using the observed tool evidence and re-output the valid JSON."
                            )
                        )
                    ],
                )
            )

        if plan is None:
            logger.error("All structured synthesis attempts failed for %s; returning conservative zero-allocation fallback.", case_id)
            plan = CampaignPlanOutput(
                allocations_json=[],
                unallocated_budget_usd=budget_usd,
                decision_metrics_json=[],
                creative_recommendations_json=[],
                comparisons_json=[],
                evidence_refs_json=[{"source_id": case_id, "detail": "Fallback after structured synthesis failure."}],
                rationale="Unable to validate structured output; holding budget unallocated safely.",
            )
        elif not verification.get("valid"):
            # Deterministically reconcile decision_metrics_json against SQLite ground truth if LLM mis-transcribed a metric
            perf = self.toolkit.get_performance_by_scope(
                case_id=case_id,
                as_of=request_row["as_of"],
                objective=request_row["objective"],
                success_event=request_row["success_event"],
                secondary_metric=request_row["secondary_metric"],
                secondary_operator=request_row["secondary_operator"],
                secondary_limit_pct=sec_limit,
                outcome_value_usd=outcome_val,
                incentive_cost_usd=incentive_cost,
            )
            cand_map = {(c["scope_id"], c["ad_id"]): c for c in perf["candidates"]}
            for dm in plan.decision_metrics_json:
                cand = cand_map.get((dm.scope.scope_id, dm.ad_variant_id))
                if cand is None:
                    continue
                dm.spend_usd = cand["pooled_spend_usd"]
                dm.qualifying_outcomes = cand["qualifying_outcomes"]
                dm.primary.name = cand["primary"]["name"]
                dm.primary.value = cand["primary"]["value"]
                dm.primary.unit = cand["primary"]["unit"]
                dm.primary.status = cand["primary"]["status"]
                dm.secondary.name = cand["secondary"]["name"]
                dm.secondary.value = cand["secondary"]["value"]
                dm.secondary.unit = cand["secondary"]["unit"]
                dm.secondary.status = cand["secondary"]["status"]
                dm.secondary.operator = cand["secondary"]["operator"]
                dm.secondary.limit = cand["secondary"]["limit"]
                dm.secondary.meets_limit = cand["secondary"]["meets_limit"]
            verification = self.toolkit.verify_plan_constraints(
                case_id=case_id,
                as_of=request_row["as_of"],
                budget_usd=budget_usd,
                objective=request_row["objective"],
                success_event=request_row["success_event"],
                secondary_metric=request_row["secondary_metric"],
                secondary_operator=request_row["secondary_operator"],
                secondary_limit_pct=sec_limit,
                allocations=[a.model_dump() for a in plan.allocations_json],
                unallocated_budget_usd=plan.unallocated_budget_usd,
                outcome_value_usd=outcome_val,
                incentive_cost_usd=incentive_cost,
                decision_metrics=[m.model_dump() for m in plan.decision_metrics_json],
            )

        trace_payload = {
            "case_id": case_id,
            "campaign_id": request_row["campaign_id"],
            "as_of": request_row["as_of"],
            "model": self.model,
            "parsed_context": parsed_context,
            "tools_called": sorted(called_tools),
            "verification": verification,
            "steps": trace_steps,
            "final_plan": plan.model_dump(),
        }
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / f"{case_id}.json").write_text(
                json.dumps(trace_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return {"case_id": case_id, "plan": plan, "trace": trace_payload}
