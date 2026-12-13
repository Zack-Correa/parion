# Publishing a release

Parion uses PyPI Trusted Publishing. No permanent PyPI token is needed.

## One-time setup

1. Confirm that the distribution name is available to your PyPI account and that the exact release tree and distribution contents are cleared for redistribution.
2. In [PyPI publishing settings](https://pypi.org/manage/account/publishing/), register a pending publisher for project `parion`, owner `Zack-Correa`, repository `parion`, workflow `publish.yml`, and environment `pypi`. If the project already belongs to you, add a Trusted Publisher under that project's settings instead.
3. In GitHub, create the `pypi` environment. Restrict deployments to the `main` branch and require manual approval by an authorized maintainer. Do not enable prevention of self-review if the only maintainer needs to approve the release.
4. Protect `main` and require the `ci-required` check.

## Release procedure

Update the version and changelog in a pull request and merge only after CI succeeds. Confirm the release commit and review the distribution contents before approving publication.

Run **Publish Parion to PyPI** from the Actions tab on `main`. Enter the exact stable version, such as `0.1.0`. The workflow verifies the version, runs the existing distribution test matrix, builds wheel and source distributions, checks their package descriptions, and then publishes the artifacts using the protected environment.

After publication, confirm the PyPI version and install it into a clean virtual environment:

```sh
python -m pip install parion==0.1.0
python -c "from importlib.metadata import version; print(version('parion'))"
parion-profile --help
```

Tag the exact published source commit and create the corresponding GitHub release. Never reuse a published version number.
