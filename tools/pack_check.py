#!/usr/bin/env python3
"""Validate that skill/ meets all Harbor packaging & safety constraints.

Checks:
1. Only UTF-8 text files under skill/ (no binaries, PNG/PDF/pyc/__pycache__/symlinks).
2. File count <= 50, each file <= 500 KB, total size <= 2 MB.
3. Required root files: SKILL.md (valid YAML frontmatter with name & description),
   SUBMISSION.md (contains 好任务 / 好作品 / 好效果 headings), GITHUB_URL.txt (non-empty URL).
4. Static scan of skill/scripts/*.py: no hard `import cv2` / `from cv2` dependency.
5. Secret/credential pattern scan across all files in skill/.
"""
import ast
import os
import re
import sys

SKILL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "skill"))
MAX_FILES = 50
MAX_FILE_BYTES = 500 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024
ALLOWED_EXTS = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".csv",
    ".tex", ".py", ".sh", ".js", ".html", ".css", ".svg",
}
FORBIDDEN_DIRS = {"__pycache__", ".pytest_cache", ".git", "node_modules"}
SECRET_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"(?i)(PLAYGROUND_TOKEN|API_KEY|SECRET_KEY|PASSWORD)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
]


def check_frontmatter(skill_md_text):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", skill_md_text, flags=re.S)
    if not m:
        return False, "SKILL.md missing YAML frontmatter (--- ... ---)"
    fm = m.group(1)
    has_name = bool(re.search(r"(?m)^name\s*:\s*\S+", fm))
    has_desc = bool(re.search(r"(?m)^description\s*:\s*\S+", fm))
    if not has_name or not has_desc:
        return False, "SKILL.md frontmatter must contain non-empty 'name' and 'description'"
    return True, "ok"


def check_no_cv2_import(py_path, src):
    tree = ast.parse(src, py_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name == "cv2" or al.name.startswith("cv2."):
                    return False, "forbidden import cv2 in %s" % py_path
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "cv2" or node.module.startswith("cv2.")):
                return False, "forbidden from cv2 import in %s" % py_path
    return True, "ok"


def main():
    errors = []
    if not os.path.isdir(SKILL_DIR):
        print("FAIL: skill/ directory not found at", SKILL_DIR)
        return 1

    files = []
    total_bytes = 0

    for root, dirs, fnames in os.walk(SKILL_DIR):
        for d in list(dirs):
            dp = os.path.join(root, d)
            if os.path.islink(dp):
                errors.append("symlink directory forbidden: %s" % dp)
            if d in FORBIDDEN_DIRS:
                errors.append("forbidden directory inside skill/: %s" % dp)
        for fn in sorted(fnames):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, SKILL_DIR).replace("\\", "/")
            if os.path.islink(fp):
                errors.append("symlink file forbidden: %s" % rel)
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in ALLOWED_EXTS and fn != "LICENSE":
                errors.append("disallowed file extension in skill/: %s" % rel)
            sz = os.path.getsize(fp)
            total_bytes += sz
            if sz > MAX_FILE_BYTES:
                errors.append("file exceeds 500KB (%d bytes): %s" % (sz, rel))
            raw = open(fp, "rb").read()
            if b"\x00" in raw:
                errors.append("binary NUL byte found in %s" % rel)
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as ex:
                errors.append("non-UTF-8 file %s: %s" % (rel, ex))
                continue
            for rx in SECRET_PATTERNS:
                if rx.search(text):
                    errors.append("possible secret/credential matched in %s" % rel)
            if ext == ".py":
                ok_cv2, msg = check_no_cv2_import(rel, text)
                if not ok_cv2:
                    errors.append(msg)
            files.append((rel, sz, text))

    if len(files) > MAX_FILES:
        errors.append("file count %d exceeds limit %d" % (len(files), MAX_FILES))
    if total_bytes > MAX_TOTAL_BYTES:
        errors.append("total size %d bytes exceeds 2MB limit" % total_bytes)

    by_rel = {rel: text for rel, _, text in files}

    # Required root files
    if "SKILL.md" not in by_rel:
        errors.append("missing skill/SKILL.md")
    else:
        ok_fm, msg = check_frontmatter(by_rel["SKILL.md"])
        if not ok_fm:
            errors.append(msg)
        line_count = len(by_rel["SKILL.md"].splitlines())
        if line_count > 250:
            errors.append("SKILL.md too long (%d lines > 250)" % line_count)

    if "SUBMISSION.md" not in by_rel:
        errors.append("missing skill/SUBMISSION.md")
    else:
        sub = by_rel["SUBMISSION.md"]
        for heading in ("好任务", "好作品", "好效果"):
            if heading not in sub:
                errors.append("SUBMISSION.md missing required section: %s" % heading)

    if "GITHUB_URL.txt" not in by_rel:
        errors.append("missing skill/GITHUB_URL.txt")
    else:
        first_line = by_rel["GITHUB_URL.txt"].strip().splitlines()[0].strip() if by_rel["GITHUB_URL.txt"].strip() else ""
        if not first_line.startswith("https://github.com/"):
            errors.append("GITHUB_URL.txt first line must be a https://github.com/... URL")

    print("PACK_CHECK skill/ files=%d total_bytes=%d (%.1f KB)" % (len(files), total_bytes, total_bytes / 1024.0))
    for rel, sz, _ in files:
        print("  - %-45s %6d B" % (rel, sz))
    if errors:
        print("PACK_CHECK FAIL (%d issue(s)):" % len(errors))
        for e in errors:
            print("  *", e)
        return 1
    print("PACK_CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
