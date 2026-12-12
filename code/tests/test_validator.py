"""Tests for Phases 10 & 11: Independent Constraint Validation & Output CSV Verification."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from validator import IndependentPlanValidator, REQUIRED_OUTPUT_COLUMNS, validate_output_csv


def test_validate_sample_output_csv_passes_completely() -> None:
    # Copy sample_output.csv with LF endings to verify validate_output_csv passes 37/37
    with tempfile.TemporaryDirectory() as tmp:
        tmp_csv = Path(tmp) / "sample_lf.csv"
        raw = (DATASET_DIR / "sample_output.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
        tmp_csv.write_bytes(raw.encode("utf-8"))

        res = validate_output_csv(
            input_csv=DATASET_DIR / "sample_marketing_requests.csv",
            output_csv=tmp_csv,
            dataset_dir=DATASET_DIR,
        )
        assert res["valid"], res["errors"]
        assert res["total_rows"] == 37
        assert res["invalid_rows"] == 0


def test_validator_catches_all_adversarial_violations() -> None:
    validator = IndependentPlanValidator(DATASET_DIR)
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
        req = next(csv.DictReader(fh))  # case_01
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as fh:
        gold = dict(next(csv.DictReader(fh)))

    # 1. Ineligible scope
    bad_scope = dict(gold)
    bad_scope["allocations_json"] = json.dumps([{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_01"}, "allocation_usd": 55}])
    bad_scope["unallocated_budget_usd"] = "125"
    r1 = validator.validate_row(req, bad_scope)
    assert not r1["valid"] and r1["decision_verdict"] == "FAIL"

    # 2. Temporal leakage (> as_of)
    bad_time = dict(gold)
    refs = json.loads(bad_time["evidence_refs_json"])
    refs.append({"source_id": "secondary-report_05", "detail": "Future report after 2026-06-05"})
    bad_time["evidence_refs_json"] = json.dumps(refs)
    r2 = validator.validate_row(req, bad_time)
    assert not r2["valid"] and r2["evidence_verdict"] == "FAIL"

    # 3. Budget mismatch & negative allocation
    bad_bud = dict(gold)
    bad_bud["unallocated_budget_usd"] = "0"
    r3 = validator.validate_row(req, bad_bud)
    assert not r3["valid"] and r3["decision_verdict"] == "FAIL"

    # 4. Pending secondary funded (ad_12 in scope_29 has pending secondary at 2026-06-05)
    bad_pend = dict(gold)
    bad_pend["allocations_json"] = json.dumps([{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_29"}, "allocation_usd": 50}])
    bad_pend["unallocated_budget_usd"] = "130"
    r4 = validator.validate_row(req, bad_pend)
    assert not r4["valid"] and r4["decision_verdict"] == "FAIL"


def test_csv_validator_catches_duplicates_missing_and_bad_headers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_csv = DATASET_DIR / "sample_marketing_requests.csv"
        lines = (DATASET_DIR / "sample_output.csv").read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()

        # Missing rows + duplicate row
        dup_csv = tmp_dir / "dup.csv"
        dup_csv.write_bytes("\n".join([lines[0], lines[1], lines[1]]).encode("utf-8"))
        res = validate_output_csv(in_csv, dup_csv, DATASET_DIR)
        assert not res["valid"]
        assert any("Duplicate" in e for e in res["errors"])
        assert any("Missing" in e for e in res["errors"])

        # Bad header
        bad_hdr = tmp_dir / "bad_hdr.csv"
        bad_hdr.write_bytes("case_id,wrong_col\ncase_01,1\n".encode("utf-8"))
        res2 = validate_output_csv(in_csv, bad_hdr, DATASET_DIR)
        assert not res2["valid"]
        assert any("Header mismatch" in e for e in res2["errors"])
