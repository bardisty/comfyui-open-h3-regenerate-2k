"""Validate release notes and detect the first push of a new changelog section."""

import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import tomllib


def notes(version, text):
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Use a three-part release version.")
    headings = list(re.finditer(r"^## (.+)$", text, re.MULTILINE))
    if not headings or headings[0][1] != version or sum(h[1] == version for h in headings) != 1:
        raise ValueError(f"Start CHANGELOG.md with one section headed '## {version}'.")
    end = headings[1].start() if len(headings) > 1 else len(text)
    body = text[headings[0].end() : end].strip()
    summary = " ".join(body.split("\n\n", 1)[0].split())
    if not summary or len(summary) > 500 or any(mark in summary for mark in "#*|[]<>`"):
        raise ValueError("Begin the section with a plain text summary of up to 500 characters.")
    return summary, body


def added_section(version, previous):
    return not any(line.strip() == f"## {version}" for line in previous.splitlines())


def read_previous(before):
    if not re.fullmatch(r"[0-9a-f]{40}", before) or before == "0" * 40:
        raise ValueError("Expected the commit preceding the push to main.")
    exists = subprocess.check_output(["git", "ls-tree", before, "--", "CHANGELOG.md"])
    if not exists:
        return ""  # The first release introduces CHANGELOG.md.
    return subprocess.check_output(["git", "show", f"{before}:CHANGELOG.md"]).decode("utf-8")


def published(name, version):
    url = f"https://api.comfy.org/nodes/{name}/versions/{version}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            if response.status != 200:
                raise RuntimeError(f"Unexpected registry status {response.status}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        return False
    return True


def main():
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    summary, body = notes(version, Path("CHANGELOG.md").read_text(encoding="utf-8"))
    print(f"Validated release notes for {version}.")
    Path(os.environ["RUNNER_TEMP"], "notes.md").write_text(body + "\n", encoding="utf-8")
    if not (before := os.getenv("BEFORE")):
        return
    if not added_section(version, read_previous(before)):
        print("No new changelog section.")
        return
    link = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/releases/tag/v{version}"
    exists = published(project["name"], version)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"tag=v{version}", file=out)
        print(f"summary={summary} Full notes at {link}", file=out)
        print(f"publish={str(not exists).lower()}", file=out)


if __name__ == "__main__":
    main()
