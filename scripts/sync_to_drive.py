"""Copy the repository to a Google Drive folder, so Colab can run it without GitHub.

Copies the working tree (every file git tracks, plus new files that are not ignored)
into DRIVE_DIR/code, deletes files there that no longer exist here, and records the
commit in DRIVE_DIR/code/.drive-sync.json. Nothing outside DRIVE_DIR/code is
touched, so the results the notebooks write to DRIVE_DIR/outputs are safe.

    python scripts/sync_to_drive.py "G:/My Drive/geometry-of-safety"

DRIVE_DIR is the local folder that Google Drive for desktop syncs. In Colab it
appears under /content/drive/MyDrive/. The repository stays the source of truth:
edits made to the Drive copy are overwritten by the next sync.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import shutil
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKER = ".drive-sync.json"


def git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=True
    )
    return result.stdout


def project_files(repo_root: Path) -> list[str]:
    """Tracked and untracked-but-not-ignored files that exist, as POSIX paths."""
    listed = git(repo_root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return sorted({path for path in listed.split("\0") if path and (repo_root / path).is_file()})


def version_info(repo_root: Path) -> dict[str, object]:
    return {
        "commit": git(repo_root, "rev-parse", "HEAD").strip(),
        "uncommitted_changes": bool(git(repo_root, "status", "--porcelain").strip()),
        "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def sync(
    repo_root: Path, files: Iterable[str], dest: Path, info: dict[str, object]
) -> dict[str, int]:
    """Make ``dest`` hold exactly ``files`` from ``repo_root``, plus the marker.

    Only files that differ are rewritten, so Drive re-uploads only what changed.
    Refuses to touch a non-empty ``dest`` that an earlier sync did not create.
    """
    files = set(files)
    if dest.exists() and any(dest.iterdir()) and not (dest / MARKER).is_file():
        raise FileExistsError(f"{dest} is not empty and was not created by this script")
    dest.mkdir(parents=True, exist_ok=True)

    counts = {"copied": 0, "unchanged": 0, "removed": 0}
    for relative in sorted(files):
        source, target = repo_root / relative, dest / relative
        if target.is_file() and filecmp.cmp(source, target, shallow=False):
            counts["unchanged"] += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        counts["copied"] += 1

    for path in sorted(dest.rglob("*"), reverse=True):  # children before their folders
        relative = path.relative_to(dest).as_posix()
        if path.is_file() and relative != MARKER and relative not in files:
            path.unlink()
            counts["removed"] += 1
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()

    (dest / MARKER).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("drive_dir", type=Path, help="e.g. 'G:/My Drive/geometry-of-safety'")
    args = parser.parse_args(argv)

    info = version_info(REPO_ROOT)
    counts = sync(REPO_ROOT, project_files(REPO_ROOT), args.drive_dir / "code", info)
    note = " (with uncommitted changes)" if info["uncommitted_changes"] else ""
    print(
        f"Synced commit {str(info['commit'])[:7]}{note} to {args.drive_dir / 'code'}: "
        f"{counts['copied']} copied, {counts['unchanged']} unchanged, {counts['removed']} removed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
