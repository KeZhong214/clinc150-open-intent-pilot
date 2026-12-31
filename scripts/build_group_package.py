"""Repack the safe course submission with the named report and 14-page PPT."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dist" / "OpenIntent_course_submission_clean.zip"
OUT = ROOT / "dist" / "第25组-少样本开放意图识别与智能客服.zip"
ROOT_NAME = "第25组-少样本开放意图识别与智能客服"
BASE = "第25组-少样本开放意图识别与智能客服"
REPORT_DOCX = ROOT / "exports" / f"{BASE}.docx"
REPORT_PDF = ROOT / "exports" / f"{BASE}.pdf"
PPTX = ROOT / "exports" / f"{BASE}.pptx"
OLD_PPT = "submission/deliverables/少样本开放意图识别与智能客服_13页.pptx"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    for p in [REPORT_DOCX, REPORT_PDF, PPTX]:
        if not p.exists():
            print("missing", p)
            return 1
    rows = []
    added = {
        f"{ROOT_NAME}/{REPORT_DOCX.name}": REPORT_DOCX.read_bytes(),
        f"{ROOT_NAME}/{REPORT_PDF.name}": REPORT_PDF.read_bytes(),
        f"{ROOT_NAME}/{PPTX.name}": PPTX.read_bytes(),
        f"{ROOT_NAME}/README_SUBMISSION.md": (ROOT / "README_SUBMISSION.md").read_bytes(),
        f"{ROOT_NAME}/README_FULL.md": (ROOT / "README_FULL.md").read_bytes(),
    }
    with zipfile.ZipFile(SOURCE, "r") as source, zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for info in source.infolist():
            if info.is_dir():
                continue
            if info.filename == OLD_PPT:
                continue
            if info.filename.endswith(("RELEASE_MANIFEST.json", "SHA256SUMS.txt")):
                continue
            if info.filename == "submission/README_SUBMISSION.md":
                continue
            if info.filename == "submission/README_FULL.md":
                continue
            rel = info.filename.removeprefix("submission/")
            new_name = f"{ROOT_NAME}/{rel}"
            data = source.read(info)
            target.writestr(new_name, data)
            rows.append({"path": rel, "bytes": len(data), "sha256": sha(data)})
        for name, data in added.items():
            target.writestr(name, data)
            rows.append({"path": name.split("/", 1)[1], "bytes": len(data), "sha256": sha(data)})
        rows.sort(key=lambda r: r["path"].lower())
        manifest = json.dumps({"files": rows, "count": len(rows)}, ensure_ascii=False, indent=2) + "\n"
        sums = "".join(f"{r['sha256']}  {r['path']}\n" for r in rows)
        target.writestr(f"{ROOT_NAME}/RELEASE_MANIFEST.json", manifest)
        target.writestr(f"{ROOT_NAME}/SHA256SUMS.txt", sums)
    with zipfile.ZipFile(OUT) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"zip integrity failure: {bad}")
        names = z.namelist()
        if any("13页" in x for x in names):
            raise RuntimeError("old 13-page PPT still present")
        if any("demo_api.env" in x and not x.endswith(".example") for x in names):
            raise RuntimeError("API env unexpectedly present")
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    result = {"path": str(OUT), "bytes": OUT.stat().st_size, "sha256": digest, "testzip": "OK", "files": len(rows)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (ROOT / "dist" / "group_release_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
