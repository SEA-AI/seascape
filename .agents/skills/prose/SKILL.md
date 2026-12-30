---
name: prose
description: >-
  Writes and reviews the repo's prose: comments, docstrings, docs, `assets.toml` notes, commit messages and PR bodies. Use before writing or editing any of them, even mid-task, such as a comment added while fixing a bug; `review-pr` runs it as one reviewer. Code logic is out of scope.
---

# Prose

Delete first. A line stays only if the reader loses something without it.

## Keep

- What the code can't say: a non-obvious constraint, a workaround and the link to what removes it. A Python comment gives a reason in one of the forms `AGENTS.md` lists.
- A number's source beside it, as `AGENTS.md` asks. A number you chose says "Judgement:" and what a larger or smaller one would break; its name says what it is.
- The specific over the general: a number, a file name, a flag.
- A table, a before/after or a frame over a paragraph.

## Delete

- **Restating the code.** A comment or docstring that says what the next line does, or what its name already says. A better name beats the comment.
- **Restating the diff.** A PR body or commit that lists the files touched or walks through the change line by line.
- **Context spill.** The journey: debugging narration, what was tried, reviews, conversations, other PRs, "now" or "no longer" about an earlier state.
- **Redundancy.** The same fact in two places, a summary of what was just said, a closing recap, an intro that announces what follows.
- **Verbosity.** Hedges ("it's worth noting"), filler, "X, not just Y" emphasis, lists padded to three, tacked-on "-ing" clauses (", ensuring X" becomes its own sentence), em-dash habits ("A — B" becomes "A: B" or two sentences).
- **What goes stale.** Numbers derived from values elsewhere, lists copied from another file, hardware, specs or consumers the repo doesn't model. If a claim matters, a test asserts it.

A rephrase is never longer than what it replaces, unless it corrects a stale fact.

## Examples

| Before | After |
|---|---|
| `DICING_PX = 2.0  # Judgement: the dicing width.` | `DICING_PX = 2.0  # Judgement: at 1 a narrow lens runs past 13 GB.` |
| `fix: update foam` | `fix: write foam beside the saved .blend`, with the body `Blender's temp folder is deleted on exit, so a reopened file read every grid as magenta.` |

## Where it applies

- **Docstrings:** match the current signature; a backticked name that no longer exists is stale. Each `Args:` entry says what the name does not: the quantity, its unit, a typical range, its source. Single backticks; no Sphinx roles.
- **Docs:** how to use the thing as it is, not how it came to be.
- **Commits:** a Conventional Commit (`feat:`, `fix:`, `chore:`, `ci:`), imperative subject, a body that says why. Tidying and behaviour change are separate commits.
- **PR bodies:** the final state against the base. Sections: What, Why, How, Testing.

## Reviewing

Review the prose in the final diff, the commit messages and the PR body. Be picky: every line added or changed gets a verdict, and when in doubt the verdict is delete.

Report a table, one row per line or passage, deletes first:

| # | Where | Verdict | Finding | Fix |
|---|---|---|---|---|
| 1 | `file:line` | delete | `old`: restates the code | |
| 2 | `body:3` | rephrase | `old`: verbose | `new` |
| 3 | `abc1234` | keep | | the unit's only source |

- **Where:** `file:line`, a commit's hash, or `body:line`.
- **Verdict:** delete, rephrase or keep. A keep names in Fix what the reader would lose.
- **Finding:** the text, then the category from Delete or Keep above, in a few words.

End with what you did not read.

Sources are in [references/sources.md](references/sources.md).
