# Working on Argus

`main` stays clean and working. All work happens on branches and lands through a
reviewed PR.

## The loop

```bash
git switch main && git pull
git switch -c <type>/<short-description>

# ... work ...
pytest tests/ -q                      # must pass before you push

git push -u origin HEAD
gh pr create --fill
```

Then review before merging:

```
/agents pr-reviewer          # or ask Claude to run the pr-reviewer agent
```

The reviewer runs on Sonnet and checks this project's specific invariants, not
just generic style. Once it approves and tests are green:

```bash
gh pr merge --squash --delete-branch
```

Squash so `main`'s history is one commit per landed change.

## Branch naming

| prefix | for |
|---|---|
| `feat/` | new capability |
| `fix/` | a bug, with a regression test |
| `data/` | dataset pipelines, converters, acquisition |
| `eval/` | metrics, protocol, reporting |
| `exp/` | experiments not intended to merge as-is |
| `docs/` | documentation only |

## What a PR must contain

- **Tests that pass.** `pytest tests/ -q`, all 344+.
- **A regression test for any bug fixed.** Several bugs here were subtle enough
  that only a test would have caught them — direction inverting on punch
  retraction, a zero-init EMA never clearing its deadband, Blender returning a
  bind pose on the first frame.
- **A `docs/DECISIONS.md` entry** for anything that changes an approach, not just
  an implementation. Record the reasoning and what would reverse it. The log is
  append-only: supersede an entry, do not edit it.
- **Provenance for new constants.** Add them to `argus/core/params.py` tagged
  `MEASURED`, `PHYSICAL` or `ASSERTED`, with a rationale.

## Two rules that are easy to break by accident

**Never tune a constant to make a test pass.** Synthetic scenarios encode our own
beliefs about how fights look. A threshold fitted until a scripted scene passes
has been fitted to those beliefs and validates nothing. Constants move only
because of an experiment on real footage, recorded in the decision log.

**Never measure in pixels.** Torso-lengths, always. A pixel threshold makes the
model camera-specific and it will not survive the first lens it has not seen.

## Commit messages

Present tense, explain the *why*:

```
fix: accumulate aggressor direction instead of reading it per-frame

A punch retracts as fast as it extends, so the frame after impact the
wrist-closing rate inverts and the victim is labelled the aggressor.
Across an exchange this made in-degree — and therefore mob detection —
pure noise.
```
