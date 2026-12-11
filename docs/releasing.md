# Releasing

Releases reach PyPI through `.github/workflows/release.yml`, with Trusted
Publishing: PyPI and TestPyPI accept uploads from that workflow in this
repository, and no API token is stored anywhere.

## One-time setup

**PyPI** (pypi.org → *Your projects* → gaugelens → *Manage* → *Publishing*):
add a GitHub publisher with these values:

| Field | Value |
|---|---|
| Owner | `turhanGoksu` |
| Repository name | `gaugelens` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

**TestPyPI** (test.pypi.org, the same page): the same values, with the
environment name `testpypi`.

**GitHub** (repository → *Settings* → *Environments*):
- **`testpypi`:** create it. It needs no protection rules.
- **`pypi`:** create it, and set two rules:
  - *Required reviewers:* the maintainer. Leave *Prevent self-review* off,
    since the maintainer starts the release too.
  - *Deployment branches and tags:* choose *Selected branches and tags*, then
    add the tag pattern `v*`.

When this is done, the API tokens made for 0.1.0 are no longer needed.
Delete them on both sites.

## Each release

1. **Prepare the release commit:**
   - set the new version in `pyproject.toml`;
   - move the `Unreleased` part of `CHANGELOG.md` under the new version;
   - commit, push, and wait for CI to pass.
2. **Create the GitHub release** on that commit:

   ```bash
   gh release create vX.Y.Z --target <commit> --title "gaugelens X.Y.Z" --notes-file notes.md
   ```

3. **The workflow runs** (*Actions* → *Release*):
   1. It checks that the tag matches the version, then runs lint and tests.
   2. It builds the files once.
   3. It uploads them to TestPyPI.
   4. It installs them from there on a clean runner and reads an image.
4. **Approve the `pypi` job.** GitHub asks for this, and only then do the
   same files go to PyPI.

**If a step fails:**
- **Before PyPI:** nothing is published there yet. Fix the cause, delete the
  GitHub release and its tag, and start again.
- **On TestPyPI:** a version number can be uploaded only once. A new attempt
  after a TestPyPI upload needs a new version number, or a rerun of the
  failed jobs, which skips files that are already there.
- **On PyPI:** a published version can never be replaced. A fix ships as a
  new version.
