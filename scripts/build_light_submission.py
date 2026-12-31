"""Build the <=20 MB course submission: report, PPT and core source only."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ISSUE = "第25组-少样本开放意图识别与智能客服"
OUT = ROOT / "dist" / f"{ISSUE}.zip"
ROOT_FILES = [
    "app_gate8.py",
    "app_demo.py",
    "preflight_demo.py",
    "start_full_demo.ps1",
    "start_demo.ps1",
    "start_demo.cmd",
    "requirements.txt",
    "requirements_lock.txt",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "README_SUBMISSION.md",
    "README_FULL.md",
    "configs/demo_api.env.example",
    "configs/deepseek.env.example",
]
DIRS = ["src", "tests"]
DELIVERABLES = [
    ROOT / "exports" / f"{ISSUE}.pdf",
    ROOT / "exports" / f"{ISSUE}.docx",
    ROOT / "exports" / f"{ISSUE}.pptx",
]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    for p in DELIVERABLES:
        if not p.exists():
            print("missing", p)
            return 1
    files: list[tuple[str, bytes]] = []
    for rel in ROOT_FILES:
        p = ROOT / rel
        if p.is_file():
            files.append((rel, p.read_bytes()))
        else:
            print("WARN missing", rel)
    for dirname in DIRS:
        base = ROOT / dirname
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            files.append((str(p.relative_to(ROOT)).replace("\\", "/"), p.read_bytes()))
    for p in DELIVERABLES:
        files.append((p.name, p.read_bytes()))
    rows = [{"path": name, "bytes": len(data), "sha256": digest(data)} for name, data in files]
    rows.sort(key=lambda r: r["path"].lower())
    manifest = json.dumps({"files": rows, "count": len(rows)}, ensure_ascii=False, indent=2) + "\n"
    sums = "".join(f"{r['sha256']}  {r['path']}\n" for r in rows)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in files:
            z.writestr(f"{ISSUE}/{name}", data)
        z.writestr(f"{ISSUE}/RELEASE_MANIFEST.json", manifest)
        z.writestr(f"{ISSUE}/SHA256SUMS.txt", sums)
    with zipfile.ZipFile(OUT) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"zip integrity failure: {bad}")
        names = z.namelist()
        forbidden = [x for x in names if any(k in x for k in [".venv", "data/raw", "data/model_cache", "session", ".db", "13页"])]
        forbidden += [x for x in names if x.endswith("demo_api.env")]
        if forbidden:
            raise RuntimeError(f"forbidden entries: {forbidden[:5]}")
    result = {
        "path": str(OUT),
        "bytes": OUT.stat().st_size,
        "sha256": digest(OUT.read_bytes()),
        "testzip": "OK",
        "files": len(files) + 2,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (ROOT / "dist" / "group_release_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
