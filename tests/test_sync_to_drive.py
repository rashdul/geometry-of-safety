"""scripts/sync_to_drive.py: mirrors the given files into DRIVE_DIR/code and nothing else."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sync_to_drive", REPO_ROOT / "scripts" / "sync_to_drive.py"
)
sync_to_drive = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync_to_drive)

INFO = {"commit": "abc1234", "uncommitted_changes": False, "synced_at": "2026-11-30T00:00:00+00:00"}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    write(root / "README.md", "readme")
    write(root / "src" / "pkg" / "a.py", "a = 1")
    write(root / "src" / "pkg" / "b.py", "b = 2")
    return root


def test_first_sync_copies_files_and_writes_marker(repo, tmp_path):
    dest = tmp_path / "drive" / "code"
    files = ["README.md", "src/pkg/a.py", "src/pkg/b.py"]

    counts = sync_to_drive.sync(repo, files, dest, INFO)

    assert counts == {"copied": 3, "unchanged": 0, "removed": 0}
    assert (dest / "src" / "pkg" / "a.py").read_text(encoding="utf-8") == "a = 1"
    assert json.loads((dest / sync_to_drive.MARKER).read_text(encoding="utf-8")) == INFO


def test_resync_copies_changes_and_removes_stale_files(repo, tmp_path):
    drive = tmp_path / "drive"
    dest = drive / "code"
    sync_to_drive.sync(repo, ["README.md", "src/pkg/a.py", "src/pkg/b.py"], dest, INFO)
    write(drive / "outputs" / "result.json", "{}")  # results live next to code/
    write(dest / "notebooks" / "edited_in_colab.ipynb", "{}")  # not in the repo

    write(repo / "src" / "pkg" / "a.py", "a = 10")
    (repo / "src" / "pkg" / "b.py").unlink()
    counts = sync_to_drive.sync(repo, ["README.md", "src/pkg/a.py"], dest, INFO)

    assert counts == {"copied": 1, "unchanged": 1, "removed": 2}
    assert (dest / "src" / "pkg" / "a.py").read_text(encoding="utf-8") == "a = 10"
    assert not (dest / "src" / "pkg" / "b.py").exists()
    assert not (dest / "notebooks").exists()  # emptied folders are removed too
    assert (drive / "outputs" / "result.json").is_file()  # untouched


def test_refuses_a_folder_it_did_not_create(repo, tmp_path):
    dest = tmp_path / "drive" / "code"
    write(dest / "precious.txt", "keep me")

    with pytest.raises(FileExistsError):
        sync_to_drive.sync(repo, ["README.md"], dest, INFO)
    assert (dest / "precious.txt").read_text(encoding="utf-8") == "keep me"


@pytest.mark.skipif(
    shutil.which("git") is None or not (REPO_ROOT / ".git").exists(), reason="needs a git checkout"
)
def test_project_files_lists_this_repository():
    files = sync_to_drive.project_files(REPO_ROOT)

    assert "pyproject.toml" in files
    assert "scripts/sync_to_drive.py" in files
    assert not any(path.startswith(("outputs/", ".git/")) for path in files)
