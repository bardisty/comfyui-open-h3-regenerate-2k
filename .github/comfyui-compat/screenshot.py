"""Retake docs/images/workflow.png from the Standard starter workflow in a running ComfyUI.

Nothing is queued, uploaded or saved. The page is told that the models and draft are installed.
"""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / "example_workflows" / "Open H3 Regenerate 2K.json"
DRAFT = ROOT / "docs" / "examples" / "hummingbird.mp4"
OUTPUT = ROOT / "docs" / "images" / "workflow.png"
PROMPT = "A hummingbird slowly lifts its bill. Sunlight catches its green and orange feathers."
# The example leaves room to work. Pull the nodes together so the text stays readable in the README.
LAYOUT = {
    "LoadVideo": ([0, 0], [474, 330]),
    "OpenH3Loader": ([0, 383], [474, 114]),
    "OpenH3Regenerate": ([538, 0], [380, 543]),
    "SaveVideo": ([982, 0], [245, 130]),
}
MARGIN = 28


def starter():
    graph = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    graph["nodes"] = [n for n in graph["nodes"] if n["type"] in LAYOUT]
    for node in graph["nodes"]:
        node["pos"], node["size"] = LAYOUT[node["type"]]
        named = node["widgets_values_named"]
        if node["type"] == "LoadVideo":
            named["file"] = node["widgets_values"][0] = DRAFT.name
        elif node["type"] == "OpenH3Regenerate":
            named["prompt"] = node["widgets_values"][0] = PROMPT
    # Clear the menus on the left and top at 100% zoom.
    graph["extra"]["ds"] = {"scale": 1, "offset": [160, 180]}
    return graph


def main():
    graph = starter()
    models = next(n["properties"]["models"] for n in graph["nodes"] if n["type"] == "OpenH3Loader")

    def settings(route):
        if route.request.method != "GET":
            route.abort()
            return
        response = route.fetch()
        values = response.json() | {
            "Comfy.TutorialCompleted": True,
            "Comfy.VueNodes.Enabled": True,
            "Comfy.Notification.ShowVersionUpdates": False,
            "Comfy.Minimap.Visible": False,
            "Comfy.Graph.LinkMarkers": 0,
            "Comfy.NodeBadge.NodeSourceBadgeMode": "None",
        }
        route.fulfill(response=response, json=values)

    def object_info(route):
        response = route.fetch()
        info = response.json()

        def offer(kind, widget, names):
            spec = info[kind]["input"]["required"][widget]
            if isinstance(spec[0], list):
                spec[0] = names
            else:
                spec[1]["options"] = names

        offer("LoadVideo", "file", [DRAFT.name])
        for widget, folder in [
            ("base", "diffusion_models"),
            ("text_encoder", "text_encoders"),
            ("video_vae", "vae"),
        ]:
            offer("OpenH3Loader", widget, [m["name"] for m in models if m["directory"] == folder])
        route.fulfill(response=response, json=info)

    with sync_playwright() as playwright:
        # Chromium has no H.264 decoder, so the draft's preview needs Chrome.
        browser = playwright.chromium.launch(channel=os.getenv("CHROME_CHANNEL", "chrome"))
        page = browser.new_page(viewport={"width": 1800, "height": 1200}, device_scale_factor=2)
        page.route("**/api/settings", settings)
        page.route("**/api/object_info", object_info)
        page.route("**/api/view?*", lambda route: route.fulfill(path=DRAFT, content_type="video/mp4"))
        page.goto(URL)
        page.wait_for_function(
            "() => window.app?.rootGraph && window.LiteGraph?.registered_node_types?.OpenH3Loader",
            timeout=120000,
        )
        page.evaluate("graph => window.app.loadGraphData(graph, true, true, 'Open H3')", graph)
        page.add_style_tag(content="video::-webkit-media-controls { display: none !important }")
        page.wait_for_function("() => document.querySelector('[data-node-id] video')?.readyState >= 2")
        page.wait_for_timeout(1000)  # Let the nodes settle and their links redraw.
        boxes = [node.bounding_box() for node in page.locator("[data-node-id]").all()]
        assert len(boxes) == len(LAYOUT), boxes
        left = min(b["x"] for b in boxes) - MARGIN
        top = min(b["y"] for b in boxes) - MARGIN
        right = max(b["x"] + b["width"] for b in boxes) + MARGIN
        bottom = max(b["y"] + b["height"] for b in boxes) + MARGIN
        page.screenshot(
            path=OUTPUT, clip={"x": left, "y": top, "width": right - left, "height": bottom - top}
        )
        browser.close()


if __name__ == "__main__":
    main()
