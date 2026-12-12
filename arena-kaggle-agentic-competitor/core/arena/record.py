"""The run record: a git repository inside the competition folder that gets
one commit per job. No data goes in: text only, CSV and archives ignored.
Nothing here may ever stop the executor; every failure becomes a note."""
import shutil
import subprocess
from pathlib import Path

from . import config

IGNORE = "*.csv\n*.zip\n*.joblib\n*.pkl\n*.part\n__pycache__/\n.DS_Store\n"
TEXT = {".md", ".txt", ".json", ".yaml", ".yml", ".py", ".log"}


def _git(rec, *args, timeout=60):
    return subprocess.run(["git", *args], cwd=rec, capture_output=True, text=True, timeout=timeout)


def _copy_text(src: Path, dst: Path, max_bytes=1_000_000):
    if not src.exists():
        return
    if src.is_file():
        if src.suffix.lower() in TEXT and src.stat().st_size <= max_bytes:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        return
    for f in src.rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts and not any(p.startswith(".") for p in f.relative_to(src).parts):
            _copy_text(f, dst / f.relative_to(src), max_bytes)


def commit(comp: Path, message: str) -> str:
    try:
        if not shutil.which("git"):
            return "record not committed: git is not installed"
        comp = Path(comp)
        P = config.paths(comp)
        rec = comp / "record"
        rec.mkdir(exist_ok=True)
        if not (rec / ".git").exists():
            _git(rec, "init", "-q")
            _git(rec, "config", "user.name", "arena executor")
            _git(rec, "config", "user.email", "arena@localhost")
        (rec / ".gitignore").write_text(IGNORE)
        _copy_text(comp / config.SPEC_FILE, rec / config.SPEC_FILE)
        _copy_text(P["profile_dir"] / "profile.md", rec / "profile" / "profile.md")
        _copy_text(P["split_info"], rec / "split_info.json")
        _copy_text(P["leaderboard_dir"], rec / "leaderboard")
        _copy_text(P["stress_dir"], rec / "stress")
        for run in sorted(P["runs"].glob("*")) if P["runs"].exists() else []:
            _copy_text(run / "code", rec / "runs" / run.name / "code")
            for name in ("score_public.json", "stress_public.md", "run.log"):
                _copy_text(run / name, rec / "runs" / run.name / name)
        for f in sorted((P["shared"] / "reports").glob("*.md")) if (P["shared"] / "reports").exists() else []:
            _copy_text(f, rec / "reports" / f.name)
        _git(rec, "add", "-A")
        if not _git(rec, "status", "--porcelain").stdout.strip():
            return "record unchanged"
        r = _git(rec, "commit", "-q", "-m", message[:200])
        if r.returncode != 0:
            return f"record not committed: {r.stderr.strip()[:200]}"
        if _git(rec, "remote").stdout.strip():
            p = _git(rec, "push", "-q", "origin", "HEAD", timeout=90)
            return "record committed and pushed" if p.returncode == 0 else f"record committed; push failed: {p.stderr.strip()[:160]}"
        return "record committed"
    except Exception as e:
        return f"record not committed: {e}"
