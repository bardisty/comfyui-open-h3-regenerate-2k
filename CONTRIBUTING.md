# Contributing

Bug reports and pull requests are welcome. If you plan a larger change, open an issue first so we can agree on the approach. For security issues, see [SECURITY.md](SECURITY.md).

## Checks

The unit tests run on the CPU, without ComfyUI and without downloading models. From the repository root:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy safetensors "av>=17.1.0" ruff==0.17.3 pathspec

python -m unittest discover -s tests -v
python -m unittest discover -s .github/scripts -v
ruff check .
ruff format --check .
python .github/scripts/check_package.py
```

`check_package.py` needs Python 3.11 or newer. It compares the files that ship in the registry package with the list it expects, so a new file in the root folder has to go into `.comfyignore` or into that list.

CI also tests every pull request in real ComfyUI releases. The required `checks` job passes only when everything does. [Development](docs/REFERENCE.md#development) in the reference describes those tests, and how to run the render test yourself.

Pin GitHub Actions to full commit SHAs with the release tag in a comment. Dependabot keeps them up to date.

## Pull requests

- Keep each pull request to one change, and add a test for the logic you add or fix.
- Leave `version` in `pyproject.toml` alone. Releases are separate pull requests, because merging a new version publishes it. See [Releases](docs/REFERENCE.md#releases).
- By contributing, you agree that your changes are licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)).
