# Publishing a release

A maintainer authorizes publication of one reviewed commit and version. Every push and pull request can verify distributions. Only a manual run on `main` can publish them.

## Owner setup

1. Confirm authorship, redistribution rights, any required employer approval, and use of the project name. Check the normalized name on PyPI. A missing project page or a pending publisher does not reserve the name.
2. Under GitHub **Settings → Rules → Rulesets**, protect `main`, require pull requests and the `ci-required` check, and block force pushes. Protect tags matching `v*` against unauthorized creation, update and deletion.
3. Under **Settings → Environments**, create `pypi`, allow deployments only from `main`, and require an authorized reviewer. Confirm that this approval gate is active before dispatching. GitHub can create a missing environment without adding these restrictions.
4. In the [PyPI account publishing settings](https://pypi.org/manage/account/publishing/), register project `parion`, owner `Zack-Correa`, repository `parion`, workflow `publish.yml`, environment `pypi`. For an existing project you own, configure its Trusted Publisher under the project settings. Confirm both settings with the release owner.
5. Enable private vulnerability reporting under the GitHub security settings and check the link in the security policy.

## Verify and approve

After authorized merge, record the full `main` SHA and confirm the push CI passed on that SHA. Review the changed tree and the two distribution manifests. Start **Publish Parion to PyPI** on `main` only after obtaining publication approval. Enter the reviewed SHA and the exact stable version.

The workflow builds a source archive and a wheel from it. The build checks both with Twine, compares their source payloads to the checkout and records the SHA and SHA-256 checksums in the build summary. Eight Linux/macOS and Python combinations install both files from the same immutable Actions artifact ID. Each installation runs core tests without extras, optional integrations with extras, examples and CLI checks.

Before environment approval, download that run's distribution bundle, compare its `SOURCE` and `SHA256SUMS` to the summary, and confirm all installation jobs succeeded. From the extracted bundle run `shasum -a 256 -c SHA256SUMS`. The publishing job verifies the source is still the tip of `main` and uses the tested bundle with OIDC. A pre-existing distribution fails the upload. If an upload completes only partially, inspect the package index and reconcile it before any further action.

### Manual handoff for 0.2.0

1. When ready for external review, the owner can push just `release/v0.2.0` and open a PR against `main`. Review the release commit, the [scope and evidence](release-review.md), and the CI artifacts. If the branch changes, approve the new SHA and its test results.
2. After independent approval, manually merge the PR. Record the resulting full `main` SHA, verify its tree against the approved tree, and wait for the required CI on that exact commit. Resolve any tree differences before publishing.
3. From Actions, manually run **Publish Parion to PyPI** on `main`. Supply `0.2.0` and that exact post-merge SHA. Check the workflow bundle, source and hashes as described above. Approve the `pypi` environment only for the tested artifact ID. Local review hashes identify the local review files. The publishing run records the hashes for its own build.
4. After a successful upload, install `parion==0.2.0` in a fresh environment, confirm `python -c "from importlib.metadata import version; print(version('parion'))"`, and run `parion-profile --help` and `parion-replay`.
5. When the owner authorizes the final tag, create an annotated `v0.2.0` at the exact published SHA and push only that tag. The publication workflow is independent of tags. A GitHub release, if desired, is a separate manual action.
