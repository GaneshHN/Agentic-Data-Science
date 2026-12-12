"""Stage and verify submission archives (code.zip and chat_transcript.zip) per SUBMISSION.md."""

from __future__ import annotations

import argparse
import fnmatch
import shutil
import zipfile
from pathlib import Path
from typing import Any


EXCLUDED_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    ".git",
    "logs",
    "cache",
    "sample_traces",
}

EXCLUDED_PATTERNS = ("*.pyc", "*.pyo", "*.zip", ".env", "*.key", "*.pem")


def _should_exclude(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDED_DIRS:
            return True
    name = rel_path.name
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDED_PATTERNS)


def build_code_zip(code_dir: Path, dest_zip: Path) -> dict[str, Any]:
    """Create a clean code.zip from code_dir, excluding caches, virtualenvs, secrets, and nested zips."""
    if not code_dir.exists():
        raise FileNotFoundError(f"code directory not found: {code_dir}")

    stage_dir = dest_zip.parent / ".submission_stage_code"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    try:
        for path in sorted(code_dir.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(code_dir)
            if _should_exclude(rel):
                continue
            target = stage_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied_files.append(rel.as_posix())

        if dest_zip.exists():
            dest_zip.unlink()

        with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel_str in copied_files:
                zf.write(stage_dir / rel_str, arcname=rel_str)

        with zipfile.ZipFile(dest_zip, "r") as zf:
            bad = zf.testzip()
            members = zf.namelist()
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    required_members = [
        "main.py",
        "README.md",
        "requirements.txt",
        "evaluation/main.py",
        "evaluation/evaluation.md",
        "evaluation/usage_report.md",
    ]
    missing_required = [m for m in required_members if m not in members]
    return {
        "zip_path": str(dest_zip),
        "integrity_ok": bad is None,
        "member_count": len(members),
        "missing_required": missing_required,
        "members": members,
    }


def build_chat_transcript_zip(
    log_txt: Path,
    agent_trace_zip: Optional_Path,
    dest_zip: Path,
) -> dict[str, Any]:
    """Package log.txt and agent-trace.zip into chat_transcript.zip at the archive root."""
    if not log_txt.exists():
        raise FileNotFoundError(f"log.txt not found: {log_txt}")
    if dest_zip.exists():
        dest_zip.unlink()
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(log_txt, arcname="log.txt")
        if agent_trace_zip is not None and agent_trace_zip.exists():
            zf.write(agent_trace_zip, arcname="agent-trace.zip")

    with zipfile.ZipFile(dest_zip, "r") as zf:
        bad = zf.testzip()
        members = zf.namelist()
    return {
        "zip_path": str(dest_zip),
        "integrity_ok": bad is None,
        "members": members,
    }


Optional_Path = Path | None


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build and verify December submission ZIP archives.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--agent-trace-zip", type=Path, default=None)
    args = parser.parse_args()

    code_res = build_code_zip(args.repo_root / "code", args.repo_root / "code.zip")
    print(f"code.zip: integrity_ok={code_res['integrity_ok']}, files={code_res['member_count']}, missing={code_res['missing_required']}")

    trace_zip = args.agent_trace_zip or (args.repo_root / "agent-trace.zip")
    chat_res = build_chat_transcript_zip(args.repo_root / "log.txt", trace_zip, args.repo_root / "chat_transcript.zip")
    print(f"chat_transcript.zip: integrity_ok={chat_res['integrity_ok']}, members={chat_res['members']}")


if __name__ == "__main__":
    main()
