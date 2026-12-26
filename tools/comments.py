"""Rejects a Python comment that gives no reason.

`python tools/comments.py FILE...` checks each file. `old-comments.toml` holds how many
such comments a file may still have; a number only goes down.
"""

import contextlib
import io
import re
import sys
import tokenize
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).parents[1]
OLD = ROOT / "tools" / "old-comments.toml"
CHOSEN = re.compile(r"\bJudgement:|\bby hand\b", re.IGNORECASE)
TEST = re.compile(r"\btest_\w+\b(?!\.py)")
SOURCE = re.compile(
    r"https?://|\b(et al|arXiv|[Dd]atasheet)\b"
    r"|\b(Table|Sect\.|Section|Eq\.) ?[A-Z]?\.?\d"
    r"|\b(ISO|IEC|IEEE|ITU|RFC|WMO|IALA|IAU|NMEA)(\b|\d)"
    r"|\b[A-Z][a-z]+ & [A-Z][a-z]+"
    r"|\b(?!In |Since |From )[A-Z][\w-]+,? \(?(?!1920)(1[89]\d\d|20[0-3]\d)[a-z]?\b"
)
DIRECTIVE = re.compile(r"# ?fmt: ")
SUPPRESSION = re.compile(
    r"#\s*((ruff|flake8):\s*)?"
    r"(noqa|(type|ty|pyright|ruff):\s*(file-)?ignore|disable\[|pylint:"
    r"|pragma: no cover)",
    re.IGNORECASE,
)
EXCUSE = re.compile(
    r"\b(work ?-?around|limitation|hack|to-?do|fixme|for now|temporarily)\b",
    re.IGNORECASE,
)
FIX_SUPPRESSION = """\
Fix what it hides, then delete it. If the rule is wrong for the whole file, ignore it in
  that tool's config and say why there."""
FIX_EXCUSE = """\
Fix the cause, then delete the comment. If the fix doesn't fit this change, open an
  issue and link it. If another tool forces the code, link that tool's issue or docs."""
FIX_TRAILING = """\
Put this in the name on this line, or in the docstring, then delete the comment. If it
  justifies the number on this line, cite its source, or say `Judgement:` if you chose
  it."""
FIX_WHOLE_LINE = """\
Delete it if the code already says it. Otherwise say it in the name of a function, a
  variable or a test. If it says what Blender or another tool does, link the docs, or
  name the test that pins it. If it justifies the number under it, cite its
  source, or say `Judgement:` if you chose it."""
FIX_CHOSEN = """\
`Judgement:` and "by hand" explain a number, and there is none in this statement. Move
  it to the number, or say it in a name or a test and delete it."""
FIX_TEST = """\
No test has this name. Name the one that pins this, or write it."""


class Comment(NamedTuple):
    """A trailing comment, or a run of whole-line ones, and its first line.

    `numbered` is whether the statement it is in, or under it, holds a number.
    """

    line: int
    text: str
    trailing: bool
    numbered: bool


def tokens(source: str) -> Iterator[tokenize.TokenInfo]:
    """The source's tokens, up to where it stops parsing, which ruff reports."""
    with contextlib.suppress(tokenize.TokenError, SyntaxError):
        yield from tokenize.generate_tokens(io.StringIO(source).readline)


def statements(source: str) -> Iterator[list[tokenize.TokenInfo]]:
    """The source's tokens by statement, each with the comments in it and above it."""
    statement = []
    for token in tokens(source):
        statement.append(token)
        if token.type == tokenize.NEWLINE:
            yield statement
            statement = []
    yield statement


def comments(source: str) -> Iterator[Comment]:
    """Each comment, a run of whole-line ones at one indent joined into one.

    Leaves out the shebang and the formatter's directives. Only a line that suppresses a
    check keeps its `#`.
    """
    for statement in statements(source):
        numbered = any(token.type == tokenize.NUMBER for token in statement)
        line, run, last, trailing = 0, [], (0, 0), False
        for token in statement:
            row, column = token.start
            if (
                token.type != tokenize.COMMENT
                or DIRECTIVE.match(token.string)
                or (row == 1 and token.string.startswith("#!"))
            ):
                continue
            whole_line = token.line.lstrip().startswith("#")
            if run and not (whole_line and last == (row - 1, column)):
                yield Comment(line, " ".join(run), trailing, numbered)
                run = []
            line = line if run else row
            suppresses = SUPPRESSION.search(token.string)
            run.append(token.string if suppresses else token.string[1:].strip())
            last = (row, column) if whole_line else (0, 0)
            trailing = not whole_line
        if run:
            yield Comment(line, " ".join(run), trailing, numbered)


def is_test(name: str) -> bool:
    """Whether `tests/` holds a test function of that name."""
    definition = re.compile(rf"^\s*def {name}\(", re.MULTILINE)
    files = (ROOT / "tests").glob("*.py")
    return any(definition.search(file.read_text(encoding="utf-8")) for file in files)


def fix(comment: Comment) -> str | None:
    """What to do instead of writing the comment; None if it gives a reason."""
    if SUPPRESSION.search(comment.text):
        return FIX_SUPPRESSION
    chosen = CHOSEN.search(comment.text)
    named = TEST.findall(comment.text)
    if (
        SOURCE.search(comment.text)
        or (chosen and comment.numbered)
        or (named and all(map(is_test, named)))
    ):
        return None
    if EXCUSE.search(comment.text):
        return FIX_EXCUSE
    if chosen:
        return FIX_CHOSEN
    if named:
        return FIX_TEST
    return FIX_TRAILING if comment.trailing else FIX_WHOLE_LINE


def check(path: str, source: str, old: int) -> list[str]:
    """What is wrong with a file that may hold a number of old comments."""
    found = [
        f"{path}:{comment.line}: {comment.text[:100]}\n  {advice}"
        for comment in comments(source)
        if (advice := fix(comment))
    ]
    if len(found) > old:
        count = f"{path}: {len(found)} without a reason, {old} allowed as old."
        return [*found, f"{count} AGENTS.md lists the reasons that count."]
    if len(found) < old:
        return [
            f"{path}: set its number in {OLD.name} to {len(found)}, or drop it at 0."
        ]
    return []


def main() -> int:
    """Prints what is wrong with the files named; 1 if anything is."""
    old = tomllib.loads(OLD.read_text(encoding="utf-8"))
    wrong = []
    for name in sys.argv[1:]:
        path = Path(name).resolve()
        listed = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        wrong += check(listed, source, old.get(listed, 0))
    print(*wrong, sep="\n", end="\n" if wrong else "")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
