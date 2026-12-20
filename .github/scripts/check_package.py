"""Check the files selected by Comfy CLI and optionally install them for the compatibility job."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import tomllib
from pathspec import GitIgnoreSpec


def package_files():
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    ignore = GitIgnoreSpec.from_lines(Path(".comfyignore").read_text(encoding="utf-8").splitlines())
    shipped = {Path(name) for name in tracked if name and not ignore.match_file(name)}
    expected = {
        Path(p) for p in ("__init__.py", "LICENSE", "pyproject.toml", "docs/examples/hummingbird.mp4")
    }
    expected.update(Path("open_h3").rglob("*.py"))
    expected.update(Path("example_workflows").glob("*.json"))
    expected.update(Path("example_workflows").glob("*.jpg"))
    if expected != shipped:
        raise SystemExit(f"Missing from package: {expected - shipped}\nUnexpected: {shipped - expected}")
    return shipped


def check_workflows(name):
    folder = Path("example_workflows")
    workflows = sorted(folder.glob("*.json"))
    if not workflows or {p.with_suffix(".jpg") for p in workflows} != set(folder.glob("*.jpg")):
        raise SystemExit("Each example needs a JSON workflow and a matching JPEG thumbnail.")
    for path in workflows:
        graph = json.loads(path.read_text(encoding="utf-8"))
        for node in graph["nodes"]:
            kind = node["type"]
            if kind.startswith(("OpenH3", "MiniMaxH3Pro")):
                expected = name if kind.startswith("OpenH3") else "minimax-h3-pro"
                if node["properties"].get("cnr_id") != expected:
                    raise SystemExit(f"{path}: {kind} needs cnr_id {expected}")
            if kind == "MarkdownNote" and node["widgets_values"] != [node["widgets_values_named"]["text"]]:
                raise SystemExit(f"{path}: inconsistent workflow note")
    print(f"Checked {len(workflows)} examples.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--install", type=Path, help="ComfyUI custom_nodes directory for a clean test install"
    )
    args = parser.parse_args()
    meta = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    name = meta["project"]["name"]
    files = package_files()
    check_workflows(name)
    print(f"{name} contains {len(files)} files.")
    if args.install:
        target = args.install / name
        target.mkdir(parents=True, exist_ok=False)
        for path in sorted(files):
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)


if __name__ == "__main__":
    main()
