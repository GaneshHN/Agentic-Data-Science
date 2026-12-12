"""Gemini multi-turn tool-calling agent for marketing campaign budget planning (Phase 8)."""

from __future__ import annotations

import json
import logging
import os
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
   - Always retrieve the client's brief (`get_campaign_brief`), scope performance (`get_performance_by_scope`), deterministic alternative comparison (`compare_alternatives`), and relevant A/B comparisons (`get_ab_tests`).
   - Whenever the request flags `requires_creative_inspection=true` or mentions creatives, copy, CTA, images, videos, opening shots, timestamps, visual differences, peer/competitor ads, or asks for a creative edit/new creative/follow-up test, ALSO call `get_ads_and_peer_benchmarks`, `get_video_segments` (for video ads), and `inspect_ad_media` (VLM inspection) so you inspect the actual visual/audio/copy details rather than guessing.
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


class CampaignPlannerAgent:
    """Multi-turn tool-calling Gemini agent that produces CampaignPlanOutput + trace."""

    def __init__(
        self,
        toolkit: MarketingDataToolkit,
        model: Optional[str] = None,
        client: Optional[genai.Client] = None,
        usage_tracker: Optional[UsageTracker] = None,
        max_tool_turns: int = 12,
    ) -> None:
        self.toolkit = toolkit
        self.model = model or os.getenv("GEMINI_AGENT_MODEL", "gemini-2.5-flash")
        self._client = client
        self.usage_tracker = usage_tracker
        self.max_tool_turns = max_tool_turns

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
        for attempt in range(5):
            try:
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
                logger.warning("Agent API call attempt %d failed: %s", attempt + 1, type(exc).__name__)
                if is_auth_or_bad_req:
                    raise RuntimeError(f"Non-retryable Gemini API error: {exc}") from exc
                time.sleep(min(20.0, 2.0 * (2 ** attempt)))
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
            "1. Call the tools you need to inspect the brief, case scopes, ad limits, performance reports, "
            "alternative rankings, A/B tests, creative copy/media, and video segments up to `as_of`.\n"
            "2. Call `verify_plan_constraints` on your proposed allocations before giving your final answer.\n"
            "3. When you have finished all tool checks and verification, output your concise analytical summary "
            "(we will immediately convert your verified findings into the exact structured JSON schema)."
        )

        tool_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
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
                trace_steps.append({
                    "turn": turn + 1,
                    "type": "tool_call",
                    "tool": call.name,
                    "args": args,
                    "result_preview": json.dumps(result, ensure_ascii=False)[:1500],
                })
                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": result},
                    )
                )
            contents.append(types.Content(role="user", parts=fn_response_parts))

        struct_prompt = (
            "Now synthesize everything you observed from the tool calls into the exact `CampaignPlanOutput` JSON schema. "
            "Use exact IDs, exact numbers from the tool outputs, compact `rationale`, and valid `evidence_refs_json`. "
            "Ensure `sum(allocation_usd) + unallocated_budget_usd == budget_usd`."
        )
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=struct_prompt)]))

        struct_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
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
                                "Your structured plan failed deterministic constraint verification with these errors:\n"
                                f"{json.dumps(verification['errors'], indent=2)}\n"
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
