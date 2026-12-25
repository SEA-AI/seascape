"""The comment lint, run on a scratch git repository."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "comments.py"
type Run = Callable[..., str]


@pytest.fixture
def git(tmp_path, monkeypatch) -> Run:
    monkeypatch.chdir(tmp_path)
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)

    def run(*args: str) -> str:
        who = [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
        ]
        return subprocess.run(
            ["git", *who, *args], check=True, capture_output=True, text=True
        ).stdout

    run("init", "-q", "-b", "main")
    commit(run, {"a.py": "# Old.\nx = 1\n"})
    return run


def stage(git: Run, files: dict[str, str]) -> None:
    for name, source in files.items():
        Path(name).write_text(source, encoding="utf-8")
    git("add", "-A")


def commit(git: Run, files: dict[str, str]) -> None:
    stage(git, files)
    git("commit", "-q", "-m", "c")


def run_lint(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, SCRIPT, *args], check=False, capture_output=True, text=True
    )


def lint(*args: str) -> list[str]:
    """Where the lint finds a comment, as `path:line`."""
    done = run_lint(*args)
    found = [row.split(": ")[0] for row in done.stdout.splitlines() if row[0] != " "]
    assert done.returncode == bool(found), done.stderr
    return found


@pytest.mark.parametrize(
    "comment",
    [
        "# A judgement: wide enough.",
        "# Measured: Blender leaves None for what it cannot read.",
        "# Workaround: https://projects.blender.org/blender/blender/issues/142601.",
        "# Cox & Munk's slopes.",
        "# Hale (1973) at 550 nm.",
        "# Table A.1, plain steel.",
        "# IEC 61966-2-1.",
        "# Worked by hand.",
        "# https://example.com/a",
        "# The first line says nothing,\n# Judgement: the second does.",
    ],
)
def test_a_new_comment_with_a_reason_passes(git, comment):
    stage(git, {"b.py": f"{comment}\nx = 1\n"})
    assert lint() == []


@pytest.mark.parametrize(
    "comment",
    [
        "# Measured in metres.",
        "# Workaround: Blender leaves None.",
        "# Limitation: the true wind.",
        "# Render 1920 wide.",
        "# Since 2024 this loops.",
        "# Table rows, one per hull.",
        "# noqa: E501 - Judgement: long",
        "# Judgement: long  # type: ignore",
        "# ruff: NOQA: E501 - Judgement: long",
    ],
)
def test_a_new_comment_without_a_reason_fails(git, comment):
    stage(git, {"b.py": f"y = 2\nx = 1  {comment}\n"})
    assert lint() == ["b.py:2"]


@pytest.mark.parametrize(
    ("source", "steer"),
    [
        ("import os  # noqa: F401\n", "that tool's config"),
        ("# Workaround: a retry.\nx = 1\n", "Fix the cause"),
        ("# TODO: handle roll.\nx = 1\n", "Fix the cause"),
        ("# In a temporary folder.\nx = 1\n", "name of a function"),
        ("crown = 1.0  # the radius\n", "name on this line"),
        ("# Merges the corner.\nx = 1\n", "name of a function"),
    ],
)
def test_a_failure_says_what_to_do_instead(git, source, steer):
    stage(git, {"b.py": source})
    assert steer in run_lint().stdout


def test_a_reason_covers_only_its_own_comment(git):
    stage(git, {"b.py": "# Judgement: a.\nx = 1  # b\n# c\ny = 2\n"})
    assert lint() == ["b.py:2", "b.py:3"]


def test_a_comment_at_another_indent_is_its_own(git):
    stage(git, {"b.py": "if x:\n    y = 1\n    # Judgement: a.\n# b\n# c\nz = 1\n"})
    assert lint() == ["b.py:4"]


def test_a_label_covers_no_suppression_under_it(git):
    stage(git, {"b.py": "# Judgement: a.\n# ty: ignore[x]\ny = 1\n"})
    assert lint() == ["b.py:1"]


def test_a_trailing_label_does_not_cover_the_line_under_it(git):
    stage(git, {"b.py": "f(  # Judgement: a.\n    # b\n    1\n)\n"})
    assert lint() == ["b.py:2"]


def test_a_directive_passes_and_covers_nothing(git):
    stage(git, {"b.py": "#!/usr/bin/env python\n# fmt: off\n# a\nx = 1\n"})
    assert lint() == ["b.py:3"]


def test_a_file_that_stops_parsing_is_read_up_to_there(git):
    stage(git, {"b.py": "# a\nx = (\n"})
    assert lint() == ["b.py:1"]


def test_only_python_is_read(git):
    stage(git, {"README.md": "# Title\n"})
    assert lint() == []


def test_the_index_is_read_not_the_work_tree(git):
    stage(git, {"b.py": "# New.\n"})
    Path("b.py").unlink()
    assert lint() == ["b.py:1"]


def test_the_whole_repository_is_read_from_a_subfolder(git, monkeypatch):
    Path("sub").mkdir()
    stage(git, {"b.py": "# New.\n", "sub/c.py": "# New.\n"})
    monkeypatch.chdir("sub")
    assert lint() == ["b.py:1", "sub/c.py:1"]
    assert lint("--all") == ["a.py:1", "b.py:1", "sub/c.py:1"]


def test_a_hash_in_a_string_is_no_comment(git):
    stage(git, {"b.py": 'x = "# not one"\n'})
    assert lint() == []


def test_an_old_comment_passes_where_it_moves(git):
    stage(git, {"a.py": "x = 1\n", "b.py": "def f():\n    # Old.\n    return 1\n"})
    assert lint() == []


def test_an_old_comment_passes_where_its_file_is_split(git):
    Path("a.py").unlink()
    stage(git, {"b.py": "import os\n\n\ndef f():\n    # Old.\n    return os.name\n"})
    assert lint() == []


def test_a_new_comment_in_a_renamed_file_fails(git):
    body = "".join(f"x{n} = {n}\n" for n in range(30))
    commit(git, {"a.py": body})
    Path("a.py").unlink()
    stage(git, {"b.py": body + "# New.\n"})
    assert lint() == ["b.py:31"]


def test_a_second_copy_of_an_old_comment_fails(git):
    stage(git, {"a.py": "# Old.\nx = 1\n\n# Old.\ny = 1\n"})
    assert lint() == ["a.py:4"]


def test_a_base_covers_every_commit_since_it(git):
    git("checkout", "-q", "-b", "feat")
    commit(git, {"b.py": "# New.\nx = 1\n"})
    assert lint() == []
    assert lint("main") == ["b.py:1"]


def test_a_branch_behind_its_base_keeps_what_the_base_removed(git):
    git("checkout", "-q", "-b", "feat")
    commit(git, {"a.py": "# Old.\nx = 2\n"})
    git("checkout", "-q", "main")
    commit(git, {"a.py": "x = 1\n"})
    git("checkout", "-q", "feat")
    assert lint("main") == []


def test_a_merge_of_a_file_both_sides_changed_keeps_its_comments(git):
    commit(git, {"a.py": "# Old.\nx = 1\n\n\n\n\ny = 1\n"})
    git("checkout", "-q", "-b", "feat")
    commit(git, {"a.py": "# Old.\nx = 2\n\n\n\n\ny = 1\n"})
    git("checkout", "-q", "main")
    commit(git, {"a.py": "# Old.\nx = 1\n\n\n\n\n# Theirs.\ny = 1\n"})
    git("checkout", "-q", "feat")
    git("merge", "-q", "--no-commit", "--no-ff", "main")
    assert lint() == []
    merged = Path("a.py").read_text(encoding="utf-8")
    stage(git, {"a.py": merged + "# Old.\n"})
    assert lint() == ["a.py:9"]


def test_a_merge_brings_in_no_new_comment(git):
    git("checkout", "-q", "-b", "feat")
    commit(git, {"c.py": "x = 1\n"})
    git("checkout", "-q", "main")
    commit(git, {"b.py": "# Theirs.\nx = 1\n"})
    git("checkout", "-q", "feat")
    git("merge", "-q", "--no-commit", "--no-ff", "main")
    assert lint() == []
