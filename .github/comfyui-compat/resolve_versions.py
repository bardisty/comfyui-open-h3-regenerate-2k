"""Test the minimum and current ComfyUI releases, plus the latest stable frontend and, daily, master."""

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import tomllib

REPO = "Comfy-Org/ComfyUI"
VERSION = r"\d+\.\d+\.\d+"


def fetch(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode()


def resolve(comfyui, frontend, include_master=False):
    refs = subprocess.check_output(
        ["git", "ls-remote", f"https://github.com/{REPO}.git", "refs/tags/v*", "refs/heads/master"], text=True
    )
    tags = {}
    for line in refs.splitlines():
        sha, ref = line.split()
        name = ref.removeprefix("refs/tags/").removeprefix("refs/heads/").removesuffix("^{}")
        if name == "master" or re.fullmatch("v" + VERSION, name):
            tags[name] = sha

    latest = max((tag for tag in tags if tag != "master"), key=lambda t: tuple(map(int, t[1:].split("."))))
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    minimum = "v" + project["tool"]["comfy"]["requires-comfyui"].removeprefix(">=")
    chosen = latest if comfyui in ("", "latest") else comfyui
    if chosen not in tags:
        raise ValueError(f"Unknown ComfyUI version {chosen!r}")
    lanes = []

    def add(tag, version):
        if not re.fullmatch(VERSION, version):
            raise ValueError(f"Expected a stable frontend version, got {version!r}")
        lane = {"version": tag, "sha": tags[tag], "frontend": version}
        if lane not in lanes:
            lanes.append(lane)

    def pinned(tag):
        requirements = fetch(f"https://raw.githubusercontent.com/{REPO}/{tags[tag]}/requirements.txt")
        match = re.search(r"^comfyui-frontend-package==(\S+)", requirements, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing frontend pin for {tag}")
        return match[1]

    if not comfyui and minimum != latest:
        add(minimum, pinned(minimum))
    if frontend in ("pinned", "both"):
        add(chosen, pinned(chosen))
    if frontend in ("latest", "both"):
        add(
            chosen,
            json.loads(fetch("https://pypi.org/pypi/comfyui-frontend-package/json"))["info"]["version"],
        )
    elif frontend != "pinned":
        add(chosen, frontend)
    if include_master:
        add("master", pinned("master"))
    return {"include": lanes}


if __name__ == "__main__":
    # GitHub or PyPI being down for a moment says nothing about compatibility.
    for wait in (10, 30, 60, None):
        try:
            matrix = resolve(
                os.getenv("COMFYUI", ""),
                os.getenv("FRONTEND") or "both",
                os.getenv("INCLUDE_MASTER") == "true",
            )
            break
        except (OSError, subprocess.CalledProcessError) as exc:
            if wait is None:
                raise
            print(f"Version lookup failed, trying again in {wait} seconds: {exc}", flush=True)
            time.sleep(wait)
    print(json.dumps(matrix, indent=2))
    if output := os.getenv("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as stream:
            print("matrix=" + json.dumps(matrix), file=stream)
            lanes = [
                f"ComfyUI {lane['version']} with frontend {lane['frontend']}" for lane in matrix["include"]
            ]
            print("summary=" + ", ".join(lanes), file=stream)
