# Rules for coding agents

These rules are for every AI agent that works on Tellurion, Claude and GitHub
Copilot included. Several work at once, and none can see another's session, so
GitHub issues and pull requests are the shared record.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before your first change. It covers
setup, checks, the changelog, and where examples and tutorials go, and it
applies to agents too. This file adds what is specific to agents. If the
maintainer's instructions differ from either file, follow the maintainer.

## Before you start

- **Work from one issue.** Each task has one issue, one agent and one branch.
  If the task has no issue, ask the maintainer whether to open one.
- **Check that nobody else has it.** Read the issue's assignees and comments,
  and look for an open pull request that refers to it. If there is one, stop
  and ask.
- **Claim it before you start.** Comment on the issue, before you write any
  code, to say which agent you are and which branch you will use. All agents
  post from the maintainer's account, so the name matters. Then read the
  comments again: if another agent claimed it first, stop and ask. If you stop
  work without finishing, comment to release it. An issue assigned to Copilot
  counts as claimed by Copilot.
- **Check for overlap.** Look at the files changed in the open pull requests.
  If you need to change the same files, ask the maintainer which work goes
  first. `CHANGELOG.md` is the exception: everyone adds to it, so if it
  conflicts, keep both sets of entries.

## While you work

- **Branch from an up-to-date `develop`.** Never push to `develop` or
  `production`, or to another agent's branch.
- **Open a draft pull request early,** against `develop`, once you have a first
  commit. It shows the other agents which issue and files you are working on.
- **Stay within the issue.** If you find another problem, report it in the pull
  request instead of fixing it there.
- **Where conventions differ, follow Orekit's and document the others.** See
  "Conventions that vary" in CONTRIBUTING.md.
- **Leave decisions about the public API to the maintainer.** Unless the issue
  already settles it, ask before you add, rename, deprecate or remove a public
  name, change a default, or add a dependency.

## Before you ask for review

- **Run the checks in CONTRIBUTING.md** that fit the change, at least Ruff and
  `pytest -m "not slow"` for a change to the package. Say in the pull request
  which you ran, their results, and which you couldn't run.
- **Add or update tests** for any change in behavior. A bug fix needs a test
  that fails without it.
- **Never skip, delete or loosen a test to make it pass.** If a test looks
  wrong, say why in the pull request and leave it to the maintainer.
- **Support numbers and claims.** Give the source, or the code that produces
  the result, for any physical value, accuracy or timing you state. Students
  rely on them.

## Review and merging

- Mark the pull request ready once its checks pass. Claude reviews Copilot's
  pull requests before the maintainer does.
- **Only the maintainer decides to merge.** Don't merge, turn on auto-merge,
  tag or release unless the maintainer tells you to.

## Easy to get wrong in this code

- **`import tellurion` must not start Java.** Orekit loads on first use. Outside
  `tellurion/ork/`, import Orekit's Java classes only inside the function that
  uses them, after `ensure_orekit_initialized()`. `tests/test_import.py` checks
  that the import stays clear of Java.
- **Leave `tellurion/astro/` alone** unless the issue is about it. It is to be
  reorganized for Astropy (#24), so it is not linted or formatted.
- **Don't edit `tellurion/ork/_orekit_data/` by hand.** It is a copy of Orekit's
  data, updated by `scripts/update_orekit_data.sh` at release time.
- **Ruff's version is set in three places:** `pyproject.toml`,
  `.pre-commit-config.yaml` and `.github/workflows/lint.yaml`. Change them
  together.
