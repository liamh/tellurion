# Release Checklist for Tellurion

## Pre-Release (on `develop`)

- [ ] All feature branches merged and tests passing
- [ ] Update `version` in `pyproject.toml` (e.g., `0.1.0` → `0.2.0`)
- [ ] Refresh the bundled Orekit data: run `scripts/update_orekit_data.sh` and commit `tellurion/ork/_orekit_data` (see its `README.md`). The Earth orientation predictions in the snapshot last about a year.
- [ ] Update `CHANGELOG.md` or release notes with new features, fixes, and breaking changes
- [ ] Add the total number of tests to the release's `CHANGELOG.md` section, counted on the release commit: `python -m pytest --collect-only -q` gives the total, and `-m "not slow"`, `-m "slow and not browser"` and `-m browser` the quick, slow and browser tests
- [ ] Commit these changes on a branch from `develop`, and squash-merge it into `develop` through a pull request titled `Bump version to X.Y.Z`. The "Squash only" ruleset rejects a direct push
- [ ] Create a pull request from `develop` to `production` for review

## Release (on `production`)

- [ ] Merge the PR to `production` with a **merge commit** ("Create a merge commit", or `gh pr merge N --merge`), not a squash or rebase. `production` must stay contained in `develop`: a squash leaves `production` with a commit `develop` lacks, and the next release PR then conflicts
- [ ] Verify the merge commit is on `production`: `git log origin/production --oneline -1`
- [ ] Create an annotated tag: `git tag -a vX.Y.Z -m "Release X.Y.Z"` (e.g., `v0.2.0`)
- [ ] Push the tag: `git push origin vX.Y.Z`
- [ ] Monitor the GitHub Actions tab: the `publish.yaml` workflow should trigger
- [ ] Verify the workflow completes successfully (check logs if it fails)
- [ ] Confirm the new version appears on [PyPI](https://pypi.org/project/tellurion/)

## Post-Release (on `develop`)

- [ ] Switch off the "Squash only" ruleset, which otherwise rejects the direct push to `develop` in the next step:

  ```bash
  ID=$(gh api repos/liamh/tellurion/rulesets --jq '.[] | select(.name=="Squash only") | .id')
  gh api -X PUT repos/liamh/tellurion/rulesets/$ID -f enforcement=disabled
  ```

- [ ] Fast-forward `develop` to the release tag, so the tag is in its history: `git checkout develop && git merge --ff-only vX.Y.Z && git push origin develop`. This adds no commit, since the merge commit has the same files as `develop`. If `develop` has moved on, merge `production` into `develop` instead

- [ ] Switch "Squash only" back on, in the same shell or after setting `ID` again:

  ```bash
  gh api -X PUT repos/liamh/tellurion/rulesets/$ID -f enforcement=active
  ```

- [ ] Verify PyPI installation works: `pip install --upgrade tellurion`
- [ ] Check the `ipynb-sync` workflow ("Convert and Sync Colab Notebooks"), which the merge to `production` starts: it builds and executes the tutorials and publishes them to `colab-notebooks`. It reads its link targets from the `production` docs, and usually runs before Read the Docs has rebuilt them, so links to anything new in the release come out as plain text: its log lists them under "Not found in objects.inv". Once the `production` docs show the new pages, re-run it: `gh workflow run ipynb-sync.yaml --ref production`. The names that stay plain text after that are expected ones, such as Astropy's
- [ ] Open a published tutorial in Colab, one changed in the release, from `https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/<name>.ipynb`; its setup cell installs the new version from PyPI. Run all, after Runtime → Disconnect and delete runtime, and check its output and links
- [ ] Create a GitHub Release from the tag on GitHub (optional but recommended for visibility)
- [ ] Announce the release if applicable

## Docs-Only Update (no release)

Documentation or metadata changes that don't affect code can be applied to `production` without tagging a release. The "Merge commits only" ruleset rejects a direct push to `production`, so use a pull request:

```bash
gh pr create --base production --head develop --title "Update the documentation"
gh pr merge N --merge    # N is the pull request's number
```

To bring only specific commits, cherry-pick them onto a branch from `production`, and give that branch as `--head`.

Afterwards, bring `develop` up to date with `production` as in the first three Post-Release steps, with `origin/production` in place of the tag.

**Important notes:**
- The workflow only runs on `v*` tags, so no PyPI publish occurs.
- If the change is in `README.md` (your PyPI package description), PyPI will not update until the next release.
- If you need PyPI to reflect a docs change, publish a post-release: bump `version` to `X.Y.Z.post1` in `pyproject.toml`, then tag and push as normal.
- If using cherry-pick to bring only specific commits, be careful not to accidentally mix in unreleased code changes.
- Check your Read the Docs configuration to see which branch it builds from (may be `production`, `develop`, or tags only).

## Troubleshooting

**Workflow did not trigger**
- Verify the tag was pushed: `git push origin vX.Y.Z`
- Check that the tag points to a commit on `production`: `git log vX.Y.Z --oneline -1` and verify ancestry with `git merge-base --is-ancestor vX.Y.Z origin/production`

**Workflow failed at "Require tagged commit to be on production"**
- The tag is not reachable from `production`. Ensure you tagged a commit that was merged to `production`.

**PyPI publish step failed**
- Verify the PyPI trusted publisher is configured with:
  - Owner: `liamh`
  - Repository: `tellurion`
  - Workflow: `publish.yaml`
  - Environment: `pypi`
- Check the workflow logs for the full error message.

**Need to re-release (e.g., tag was pushed to wrong commit)**
- Delete the tag locally and remotely: `git tag -d vX.Y.Z` and `git push origin --delete vX.Y.Z`
- Fix the issue (re-merge, update version, etc.) and try again
