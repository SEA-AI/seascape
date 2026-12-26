"""The comment lint."""

import pytest

from tools import comments


def flagged(source: str) -> list[int]:
    """The lines of the comments without a reason."""
    return [each.line for each in comments.comments(source) if comments.fix(each)]


@pytest.mark.parametrize(
    "comment",
    [
        "# A judgement: wide enough.",
        "# Workaround: https://projects.blender.org/blender/blender/issues/142601.",
        "# Cox & Munk's slopes.",
        "# Hale (1973) at 550 nm.",
        "# Table A.1, plain steel.",
        "# IEC 61966-2-1.",
        "# Worked by hand.",
        "# The first line says nothing,\n# Judgement: the second does.",
    ],
)
def test_a_comment_with_a_reason_passes(comment):
    assert flagged(f"{comment}\nx = 1\n") == []


@pytest.mark.parametrize(
    ("source", "steer"),
    [
        ("import os  # noqa: F401 - IEC 60945\n", "that tool's config"),
        ("x = 1  # Judgement: long  # type: ignore\n", "that tool's config"),
        ("# ruff: NOQA: E501\nx = 1\n", "that tool's config"),
        ("# Workaround: a retry.\nx = 1\n", "Fix the cause"),
        ("# TODO: handle roll.\nx = 1\n", "Fix the cause"),
        ("# In a temporary folder.\nx = 1\n", "name of a function"),
        ("# Measured: Blender leaves None.\nx = 1\n", "name of a function"),
        ("# Numerics: a finite ratio.\nx = 1\n", "name of a function"),
        ("x = 1  # Tolerance: one draw's scatter.\n", "name on this line"),
        ("x = 1  # Since 2024 this loops.\n", "name on this line"),
        ("x = 1  # Render 1920 wide.\n", "name on this line"),
        ("# Table rows, one per hull.\nx = 1\n", "name of a function"),
        ("# Judgement: birches.\nx = y\n", "or say it in a name or a test"),
        ("# Worked by hand.\nx = y\n", "or say it in a name or a test"),
    ],
)
def test_a_comment_without_a_reason_is_told_what_to_do_instead(source, steer):
    (comment,) = comments.comments(source)
    assert steer in (comments.fix(comment) or "")


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ("z = 2.0\nx = y  # Judgement: a.\nz = 2.0\n", [2]),
        ("x = f(\n    2.0, y\n)  # Judgement: a.\n", []),
        ("# Judgement: a.\nx = 'v2.0'\n", [1]),
        ("# Judgement: a.\nx = 1  # b\n# c\ny = 2\n", [2, 3]),
        ("if x:\n    y = 1\n    # IEC 60945.\n# b\n# c\nz = 1\n", [4]),
        ("f(  # IEC 60945.\n    # b\n    1\n)\n", [2]),
        ("#!/usr/bin/env python\n# fmt: off\n# a\nx = 1\n", [3]),
        ("# a\nx = (\n", [1]),
        ('x = "# not one"\n', []),
    ],
    ids=[
        "judgement without a number in its statement",
        "judgement after a wrapped call",
        "judgement on a string",
        "each comment on its own",
        "another indent",
        "trailing above a whole line",
        "directive",
        "broken source",
        "hash in a string",
    ],
)
def test_a_reason_covers_its_own_comment(source, lines):
    assert flagged(source) == lines


@pytest.mark.parametrize(
    ("named", "passes"),
    [
        ("tests/test_comments.py::test_a_comment_may_name_the_tests_that_pin_it", True),
        ("test_a_comment_may_name", False),
        ("test_a_comment_may_name_the_tests_that_pin_it, test_gone", False),
    ],
)
def test_a_comment_may_name_the_tests_that_pin_it(named, passes):
    assert (flagged(f"# {named}\nx = y\n") == []) == passes


@pytest.mark.parametrize(
    ("old", "says"),
    [(0, "a.py: 1 without a reason, 0"), (1, ""), (2, "a.py: set its number")],
)
def test_a_file_holds_as_many_old_comments_as_its_number(old, says):
    wrong = comments.check("a.py", "# Old.\nx = 1\n", old)
    assert "".join(wrong[-1:]).startswith(says)
    assert bool(wrong) == bool(says)
