"""Builds job files (used by the orchestrator and by the self-test)."""
import zipfile
from pathlib import Path

import yaml


def make_job(out_dir, job: dict, code_dir=None, stress_dir=None, slug="job") -> Path:
    """Writes <out_dir>/<id>_<slug>.zip holding job.yaml, code/ and stress/.
    The zip is written under a temporary name and renamed, so a reader never
    sees half a file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in slug)[:40]
    final = out_dir / f"{job['id']}_{safe}.zip"
    tmp = out_dir / f".{final.name}.part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("job.yaml", yaml.safe_dump(job, sort_keys=False))
        for folder, name in ((code_dir, "code"), (stress_dir, "stress")):
            if folder:
                for f in sorted(Path(folder).rglob("*")):
                    rel = f.relative_to(folder)
                    if f.is_file() and "__pycache__" not in rel.parts and not any(p.startswith(".") for p in rel.parts):
                        z.write(f, f"{name}/{rel}")
    tmp.replace(final)
    return final
