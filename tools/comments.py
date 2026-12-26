"""Rejects a new Python comment that gives no reason.

`python tools/comments.py [BASE]` compares the index with BASE (default `HEAD`);
`--all` lists every such comment in the index.
"""

import argparse
import contextlib
import io
import os
import re
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

LABEL = re.compile(r"\b(Judgement|Measured|Numerics|Tolerance):", re.IGNORECASE)
SOURCE = re.compile(
    r"https?://|\b(et al|arXiv|[Dd]atasheet|[Bb]y hand)\b"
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
  justifies a number, cite the source instead, or say `Judgement:` or `Tolerance:`."""
FIX_WHOLE_LINE = """\
Delete it if the code already says it. Otherwise say it in the name of a function, a
  variable or a test. If it says what Blender or another tool does, link the docs,
  or write `Measured:` and pin it with a test. If it justifies a number, cite the
  source."""
ADVICE = """
{count} comment(s) to turn into code. Don't add a label only to pass. The accepted forms
are in AGENTS.md, "Writing comments, docs and commits".
"""


class Comment(NamedTuple):
    """A trailing comment, or a run of whole-line ones, and its first line."""

    line: int
    text: str
    trailing: bool


def git(*args: str) -> str:
    """What git prints; its errors go to stderr."""
    return subprocess.run(
        ["git", *args], stdout=subprocess.PIPE, encoding="utf-8", check=True
    ).stdout


def tokens(source: str) -> Iterator[tokenize.TokenInfo]:
    """The source's tokens, up to where it stops parsing, which ruff reports."""
    with contextlib.suppress(tokenize.TokenError, SyntaxError):
        yield from tokenize.generate_tokens(io.StringIO(source).readline)


def comments(source: str) -> Iterator[Comment]:
    """Each comment, a run of whole-line ones at one indent joined into one.

    Leaves out the shebang and the formatter's directives. Only a line that suppresses a
    check keeps its `#`.
    """
    line, run, last, trailing = 0, [], (0, 0), False
    for token in tokens(source):
        row, column = token.start
        if (
            token.type != tokenize.COMMENT
            or DIRECTIVE.match(token.string)
            or (row == 1 and token.string.startswith("#!"))
        ):
            continue
        whole_line = token.line.lstrip().startswith("#")
        if run and not (whole_line and last == (row - 1, column)):
            yield Comment(line, " ".join(run), trailing)
            run = []
        line = line if run else row
        suppresses = SUPPRESSION.search(token.string)
        run.append(token.string if suppresses else token.string[1:].strip())
        last = (row, column) if whole_line else (0, 0)
        trailing = not whole_line
    if run:
        yield Comment(line, " ".join(run), trailing)


def allowed(text: str) -> bool:
    """Whether a comment gives a reason and suppresses no check."""
    return not SUPPRESSION.search(text) and bool(
        LABEL.search(text) or SOURCE.search(text)
    )


def fix(comment: Comment) -> str:
    """What to do instead of writing the comment."""
    if SUPPRESSION.search(comment.text):
        return FIX_SUPPRESSION
    if EXCUSE.search(comment.text):
        return FIX_EXCUSE
    return FIX_TRAILING if comment.trailing else FIX_WHOLE_LINE


def unexplained(source: str, known: Counter[str]) -> Iterator[Comment]:
    """The comments without a reason, less those `known` holds, which it uses up."""
    for comment in comments(source):
        if known[comment.text]:
            known[comment.text] -= 1
        elif not allowed(comment.text):
            yield comment


def changed(base: str, kinds: str) -> set[str]:
    """The Python paths the index changes since a commit, by `--diff-filter` kinds."""
    listed = git(
        *("diff", "--cached", "--name-only", "--no-renames", "-z"),
        *(f"--diff-filter={kinds}", base, "--", "*.py"),
    )
    return {path for path in listed.split("\0") if path}


def known_since(base: str) -> Counter[str]:
    """The comments a commit held in the files the index has changed since."""
    return Counter(
        comment.text
        for path in changed(base, "MD")
        for comment in comments(git("show", f"{base}:{path}"))
    )


def merge_heads() -> list[str]:
    """The commits a merge in progress brings in, whose files are not new."""
    path = Path(git("rev-parse", "--git-path", "MERGE_HEAD").strip())
    return path.read_text(encoding="utf-8").split() if path.exists() else []


def main() -> int:
    """Prints each unexplained comment and its fix; 1 if there is one."""
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("base", nargs="?", default="HEAD")
    scope.add_argument("--all", action="store_true")
    args = parser.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel").removesuffix("\n"))
    known: Counter[str] = Counter()
    if args.all:
        paths = set(git("ls-files", "-z", "--", "*.py").split("\0")) - {""}
    else:
        parents = [git("merge-base", args.base, "HEAD").strip(), *merge_heads()]
        paths = set.intersection(*(changed(parent, "AM") for parent in parents))
        for parent in parents:
            known |= known_since(parent)
    found = [
        f"{path}:{comment.line}: {comment.text[:100]}\n  {fix(comment)}"
        for path in sorted(paths)
        for comment in unexplained(git("show", f":{path}"), known)
    ]
    if found:
        print(*found, sep="\n")
        print(ADVICE.format(count=len(found)), file=sys.stderr)
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
