"""Make a safe course-submission ZIP from the local full package.

The local full package contains the teacher/owner API key for convenience.
This builder removes that key, the access token and any private runtime files,
then adds the submission README and regenerates manifests.
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_curated import write_manifest, zip_dir  # noqa: E402

FULL = ROOT / "dist" / "OpenIntent_full_demo_project.zip"
STAGE = ROOT / ".submission_staging"
OUT = ROOT / "dist" / "OpenIntent_course_submission_clean.zip"


def main() -> int:
    if not FULL.exists():
        print("missing full package")
        return 1
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    with zipfile.ZipFile(FULL) as z:
        z.extractall(STAGE)
    project = STAGE / "full"
    target = STAGE / "submission"
    if project.exists():
        project.rename(target)
    else:
        target = project
    for rel in ["configs/demo_api.env", "configs/demo_access_token.txt"]:
        p = target / rel
        if p.exists():
            p.unlink()
    venv = ROOT / ".venv"
    if venv.exists():
        shutil.copytree(venv, target / ".venv")
    for rel in ["README_FULL.md", "README_SUBMISSION.md"]:
        source = ROOT / rel
        if source.exists():
            (target / rel).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    write_manifest(target)
    result = zip_dir(target, OUT)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
