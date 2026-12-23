<!-- Title: say what the change does, e.g. "Read long clips in parts to save system RAM". -->

## What and why



## Checklist

- [ ] `python -m unittest discover -s tests -v` passes
- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `python .github/scripts/check_package.py` passes (if files or examples were added or changed)
- [ ] A real render looks right (if sampling, decoding or stitching changed)
- [ ] `pyproject.toml` `version` is unchanged (unless this PR is cutting a release)
