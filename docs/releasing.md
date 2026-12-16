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

The workflow builds a source archive and a wheel from it. The build checks both with Twine, compares their source payloads to the checkout and records the SHA and SHA-256 checksums in the build summary. Eight Linux/macOS and Python combinations install both files from the same immutable Actions artifact ID. Each installation runs the test suite without extras, the offline examples, and the tests again with extras.

Before environment approval, download that run's distribution bundle, compare its `SOURCE` and `SHA256SUMS` to the summary, and confirm all installation jobs succeeded. From the extracted bundle run `shasum -a 256 -c SHA256SUMS`. The publishing job verifies the source is still the tip of `main` and uses the tested bundle with OIDC. A pre-existing distribution fails the upload. If an upload completes only partially, inspect the package index and reconcile it before any further action.

## Release candidates

A release candidate is reviewed on GitHub and is not uploaded to PyPI.

1. Push the `release/vX.Y.ZrcN` branch and open a draft pull request against `main`. Wait for `ci-required`.
2. Create an annotated tag `vX.Y.ZrcN` on the reviewed commit and a GitHub release marked as a pre-release,
   with the changelog section as notes. Users install it with
   `pip install "parion @ git+https://github.com/Zack-Correa/parion@vX.Y.ZrcN"`.
3. Fixes go into the same branch as `rcN+1`. When a candidate is approved, set the final version, merge the
   pull request, and publish from `main` as described above.
