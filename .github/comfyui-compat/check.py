"""Run model-free checks against an isolated ComfyUI installation on CPU."""

import argparse
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
EXAMPLES = Path(__file__).resolve().parents[2] / "example_workflows"
EXTERNAL = {"MiniMaxH3ProFastSampling", "MarkdownNote"}
NVFP4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
INT8 = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"


def request(path, body=None):
    payload = json.dumps(body).encode() if body else None
    req = urllib.request.Request(URL + path, payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc


def wait_for_server():
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            return request("/object_info")
        except urllib.error.URLError:
            time.sleep(2)
    raise TimeoutError("ComfyUI did not start. Check server.log.")


def check_schemas(info, graphs):
    expected = set()
    for name, graph in graphs.items():
        for node in graph["nodes"]:
            kind = node["type"]
            if kind in EXTERNAL:
                continue
            assert kind in info, (name, kind)
            if not kind.startswith("OpenH3"):
                continue
            expected.add(kind)
            schema = info[kind]["input"]
            known = set(schema.get("required", {})) | set(schema.get("optional", {}))
            supplied = set(node["widgets_values_named"]) | {i["name"] for i in node["inputs"]}
            assert not supplied - known - {"control_after_generate"}, (name, kind, supplied - known)
            assert not set(schema.get("required", {})) - supplied, (name, kind, "missing inputs")
    assert expected == {k for k in info if k.startswith("OpenH3")}, expected
    print(f"Registered all {len(expected)} nodes and checked {len(graphs)} example schemas.")


def check_early_errors():
    """A bad setting has to stop a render before the loader runs. Here the loader would fail."""
    refine = {"seed": 42, "resolution": "768p", "draft_size": "auto", "download_missing": False}
    for kind, base, settings, message in [
        ("OpenH3Regenerate", "fl2va", {"prompt": " ", "sampler": "3 steps"}, "Describe the scene"),
        ("OpenH3RegenerateIC", "ref2va", {"prompt": "", "sampler": "up3", "sharp": 1.0}, "needs these files"),
        (
            "OpenH3RefineLatent",
            "ref2va",
            {"prompt": "", "sampler": "up3", "sharp": 1.0, "save_checkpoint": False, "start_sigma": 0.8},
            "start_sigma",
        ),
    ]:
        models = {
            "base": f"minimax_h3_{base}_pruned_int8_convrot.safetensors",
            "text_encoder": NVFP4,
            "video_vae": "minimax_h3_video_vae_fp16.safetensors",
        }
        links = {"draft": ["1", 0], "model": ["2", 0], "clip": ["2", 1], "vae": ["2", 2]}
        prompt = {
            "1": {"class_type": "OpenH3ExampleVideo", "inputs": {}},
            "2": {"class_type": "OpenH3Loader", "inputs": models},
            "3": {"class_type": kind, "inputs": {**refine, **links, **settings}},
        }
        if kind == "OpenH3RefineLatent":
            decode = {"latent": ["3", 0], "vae": ["2", 2]}
            prompt["4"] = {"class_type": "OpenH3Decode", "inputs": decode}
        video = [max(prompt), 0]
        prompt["9"] = {
            "class_type": "SaveVideo",
            "inputs": {"video": video, "filename_prefix": "early", "format": "auto", "codec": "auto"},
        }
        status = run(prompt)["status"]
        errors = [data["exception_message"] for name, data in status["messages"] if name == "execution_error"]
        assert len(errors) == 1 and message in errors[0], (kind, status)
    print("Bad settings stop a render before any model loads.")


def run(prompt):
    queued = request("/prompt", {"prompt": prompt})
    assert not queued.get("node_errors"), queued
    pid = queued["prompt_id"]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if entry := request(f"/history/{pid}").get(pid):
            return entry
        time.sleep(1)
    raise TimeoutError(f"ComfyUI did not finish prompt {pid}")


def check_reports():
    # Only check local files. Neither prompt path downloads or loads a model.
    setup = {"variant": "both", "encoder": "nvfp4", "fast_decoder": False, "action": "check"}
    prompt = {
        "1": {"class_type": "OpenH3DownloadModels", "inputs": setup},
        "2": {"class_type": "OpenH3ExampleVideo", "inputs": {}},
    }
    for node, sampler in [("3", "3 steps"), ("4", "up4")]:
        prompt[node] = {
            "class_type": "OpenH3Preflight",
            "inputs": {
                "draft": ["2", 0],
                "sampler": sampler,
                "resolution": "768p",
                "encoder": "nvfp4",
                "framing": "preserve",
            },
        }
    entry = run(prompt)
    assert entry["status"]["status_str"] == "success", entry["status"]
    reports = {node: entry["outputs"][node]["text"][0] for node in ("1", "3", "4")}
    assert "files missing" in reports["1"], reports["1"]
    for node, model in [("3", "FL2VA"), ("4", "Ref2VA IC")]:
        report = reports[node]
        assert report.startswith(model) and "1344 x 756   120 frames at 24 fps" in report, report
        assert "Estimated passes   1 " in report, report
        assert "Source frames   0.85 GB in system RAM" in report, report
        print(report)


def check_downloads(page, name, graph, installed):
    expected = []
    for node in graph["nodes"]:
        for model in node["properties"].get("models", []):
            # Both encoder links travel with the loader. Only the selected one is needed.
            if model["name"] == INT8 or (installed and model["name"] == NVFP4):
                continue
            expected.append([model["name"], model["url"]])
    button = page.get_by_test_id("error-overlay-download-all-models")
    if expected:
        button.click(timeout=10000)
    else:
        assert not button.is_visible(), name
    requested = page.evaluate("() => window.requestedModels.splice(0)")
    assert sorted(requested) == sorted(expected), (name, requested, expected)


def check_canvas(browser, graphs, vue_nodes, installed=None):
    page = browser.new_page()

    def settings(route):
        if route.request.method != "GET":
            route.continue_()
            return
        response = route.fetch()
        values = response.json()
        values["Comfy.TutorialCompleted"] = True
        values["Comfy.VueNodes.Enabled"] = vue_nodes
        values["Comfy.Notification.ShowVersionUpdates"] = False
        route.fulfill(response=response, json=values)

    page.route("**/api/settings", settings)
    # Exercise ComfyUI's real Download All action without transferring any weights.
    page.context.route("https://huggingface.co/**", lambda route: route.abort())
    page.add_init_script("""
        window.requestedModels = [];
        const click = HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click = function () {
            if (this.download) {
                window.requestedModels.push([this.download, this.href]);
                return;
            }
            return click.call(this);
        };
    """)
    try:
        page.goto(URL)
        page.wait_for_function(
            "() => window.app?.rootGraph && window.LiteGraph?.registered_node_types?.OpenH3Loader",
            timeout=120000,
        )
        for name, graph in graphs.items():
            result = page.evaluate(
                """async ([data, name]) => {
                    const {app} = window;
                    await app.loadGraphData(data, true, true, name);
                    return app.rootGraph.nodes.filter(n => n.type.startsWith("OpenH3")).map(n => ({
                        type: n.type,
                        widgets: Object.fromEntries(n.widgets.map(w => [w.name, w.value])),
                        links: n.inputs.filter(i => i.link != null).map(i => i.name)
                    }));
                }""",
                [graph, name],
            )
            expected = {n["type"]: n for n in graph["nodes"] if n["type"].startswith("OpenH3")}
            assert {n["type"] for n in result} == set(expected), name
            for node in result:
                saved = expected[node["type"]]
                widgets = node["widgets"]
                if node["type"] == "OpenH3Loader":
                    assert widgets["text_encoder"] == (installed or NVFP4), (name, widgets)
                if node["type"] in {"OpenH3DownloadModels", "OpenH3Preflight"}:
                    assert widgets["encoder"] == ("int8" if installed else "nvfp4"), (name, widgets)
                assert node["links"] == [i["name"] for i in saved["inputs"] if i["link"] is not None], name
                for key, value in saved["widgets_values_named"].items():
                    actual = node["widgets"].get(key)
                    assert actual == value, (name, node["type"], key, value, actual)
            check_downloads(page, name, graph, installed)
            prefixes = page.evaluate("""async () => {
                const {output} = await window.app.graphToPrompt();
                return Object.values(output)
                    .filter(n => n.class_type === "SaveVideo").map(n => n.inputs.filename_prefix);
            }""")
            assert not any("%" in prefix for prefix in prefixes), (name, prefixes)
            print(f"Loaded {name}, Vue nodes = {vue_nodes}, INT8 installed = {bool(installed)}")
    except Exception:
        page.screenshot(path="canvas.png")
        raise
    finally:
        page.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, help="Isolated ComfyUI models folder for the INT8 fixture")
    args = parser.parse_args()
    graphs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXAMPLES.glob("*.json"))}
    info = wait_for_server()
    check_schemas(info, graphs)
    if "MiniMaxH3ProFastSampling" not in info:
        # A missing custom node takes precedence over the download prompt.
        graphs = {
            name: graph
            for name, graph in graphs.items()
            if all(n["type"] != "MiniMaxH3ProFastSampling" for n in graph["nodes"])
        }
    check_reports()
    check_early_errors()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.getenv("CHROME_CHANNEL"))
        try:
            for vue_nodes in (False, True):
                check_canvas(browser, graphs, vue_nodes)
            if args.models_dir:
                # Only the inventory is read. No prompt with this placeholder is ever queued.
                encoders = args.models_dir.resolve() / "text_encoders"
                encoders.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=encoders) as folder:
                    fixture = Path(folder, INT8)
                    fixture.touch()
                    for vue_nodes in (False, True):
                        check_canvas(browser, graphs, vue_nodes, str(fixture.relative_to(encoders)))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
