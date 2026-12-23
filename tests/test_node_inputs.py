"""Exercise the options given to ComfyUI without loading models or starting a server."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from open_h3 import weights

ROOT = Path(__file__).parents[1]


class WorkflowDownloads(unittest.TestCase):
    def test_examples_link_only_their_loader_models(self):
        for path in (ROOT / "example_workflows").glob("*.json"):
            graph = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(graph.get("models"), path.name)
            for node in graph["nodes"]:
                kind = node["type"]
                with self.subTest(workflow=path.name, node=kind):
                    saved = node["widgets_values_named"]
                    keys = []
                    if kind == "OpenH3Loader":
                        base = "ref2va" if "ref2va" in saved["base"] else "fl2va"
                        keys = [base, *weights.ENCODERS, "video_vae"]
                        self.assertEqual(
                            saved,
                            {
                                "base": weights.ASSETS[base].name,
                                "video_vae": weights.ASSETS["video_vae"].name,
                            },
                        )
                    elif kind == "OpenH3VideoPrompt":
                        keys = ["caption"]
                        self.assertEqual(saved["caption_model"], weights.ASSETS["caption"].name)
                    elif kind == "VAELoader":
                        keys = ["video_vae"]
                        self.assertEqual(saved["vae_name"], weights.ASSETS["video_vae"].name)
                    if kind in {"OpenH3Loader", "OpenH3DownloadModels", "OpenH3Preflight"}:
                        self.assertEqual(node["widgets_values"], saved)
                        self.assertNotIn("encoder", saved)
                    models = node["properties"].get("models", [])
                    self.assertCountEqual(
                        models,
                        [
                            {
                                "name": asset.name,
                                "directory": asset.category,
                                "url": asset.url,
                                "hash_type": "SHA256",
                                "hash": asset.sha256,
                            }
                            for asset in (weights.ASSETS[key] for key in keys)
                        ],
                    )


class NodeInputs(unittest.TestCase):
    def setUp(self):
        self.files = {}
        folders = SimpleNamespace(
            get_filename_list=lambda category: self.files.get(category, []),
            get_full_path=lambda category, name: name if name in self.files.get(category, []) else None,
        )
        io = Mock(ComfyNode=object, Schema=SimpleNamespace)
        io.Combo.Input.side_effect = lambda name, **kwargs: SimpleNamespace(name=name, **kwargs)
        api = SimpleNamespace(io=io, InputImpl=Mock(), ui=Mock())
        spec = importlib.util.spec_from_file_location("open_h3.nodes", ROOT / "open_h3" / "nodes.py")
        self.nodes = importlib.util.module_from_spec(spec)
        modules = patch.dict(sys.modules, {"comfy_api.latest": api, "folder_paths": folders})
        modules.start()
        self.addCleanup(modules.stop)
        spec.loader.exec_module(self.nodes)

    def test_clean_install_accepts_every_example_and_explains_missing_weights(self):
        loader = self.nodes.OpenH3Loader
        fields = loader.define_schema().inputs
        self.assertTrue(all(field.options == [] for field in fields))
        defaults = {field.name: field.default for field in fields}
        self.assertEqual(defaults["text_encoder"], weights.ASSETS["nvfp4"].name)
        self.assertEqual(self.nodes._encoder_input().default, "nvfp4")
        for path in (ROOT / "example_workflows").glob("*.json"):
            for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]:
                if node["type"] != "OpenH3Loader":
                    continue
                self.assertNotIn("text_encoder", node["widgets_values_named"])
                settings = defaults | node["widgets_values_named"]
                self.assertIs(loader.validate_inputs(**settings), True, path.name)
                with (
                    patch.dict(sys.modules, {"nodes": Mock()}),
                    self.assertRaisesRegex(FileNotFoundError, "Run Download Open H3 Models"),
                ):
                    loader.execute(**settings)

    def test_partial_installs_only_advertise_files_on_disk(self):
        loader = self.nodes.OpenH3Loader
        fl, ic, nv, int8, vae = (
            weights.ASSETS[key].name for key in ("fl2va", "ref2va", "nvfp4", "int8", "video_vae")
        )
        for bases, encoders, missing in (
            ([fl], [nv], (ic, nv)),
            ([ic], [nv], (fl, nv)),
            ([fl, ic], [int8], (fl, nv)),
        ):
            with self.subTest(missing=missing), patch.dict(sys.modules, {"nodes": Mock()}):
                self.files.update(diffusion_models=bases, text_encoders=encoders, vae=[vae])
                fields = {field.name: field for field in loader.define_schema().inputs}
                self.assertEqual(fields["base"].options, bases)
                self.assertEqual(fields["text_encoder"].options, encoders)
                self.assertEqual(fields["text_encoder"].default, encoders[0])
                self.assertIs(loader.validate_inputs(*missing, vae), True)
                with self.assertRaisesRegex(FileNotFoundError, "Run Download Open H3 Models") as error:
                    loader.execute(*missing, vae)
                if missing[0] in bases:
                    self.assertIn(f"Select the installed encoder {int8}", str(error.exception))
                else:
                    workflow = "Ref2VA IC" if ic in bases else "FL2VA"
                    self.assertIn(f"open a {workflow} workflow", str(error.exception))

    def test_templates_prefer_nvfp4_then_installed_int8_including_subfolders(self):
        nv = weights.ASSETS["nvfp4"].name
        int8 = str(Path("H3") / weights.ASSETS["int8"].name)
        for installed, file, key in (([int8], int8, "int8"), ([int8, nv], nv, "nvfp4")):
            with self.subTest(installed=installed):
                self.files["text_encoders"] = installed
                encoder = self.nodes.OpenH3Loader.define_schema().inputs[1]
                self.assertEqual(encoder.default, file)
                self.assertEqual(self.nodes._encoder_input().default, key)
                self.assertIs(self.nodes.OpenH3Loader.validate_inputs(text_encoder=int8), True)

    def test_validation_rejects_unknown_files_and_mismatched_model_types(self):
        loader = self.nodes.OpenH3Loader
        caption = self.nodes.OpenH3VideoPrompt
        self.files["text_encoders"] = [weights.ASSETS["caption"].name]
        self.assertIsInstance(loader.validate_inputs(text_encoder=weights.ASSETS["caption"].name), str)
        self.assertIsInstance(loader.validate_inputs(base="../other.safetensors"), str)
        self.assertIsInstance(loader.validate_inputs(video_vae=weights.ASSETS["fl2va"].name), str)
        self.assertIsInstance(caption.validate_inputs(weights.ASSETS["int8"].name), str)
        self.assertIs(caption.validate_inputs(weights.ASSETS["caption"].name), True)

    def test_nested_alternatives_do_not_suggest_an_incompatible_base_or_caption_encoder(self):
        base = str(Path("extra") / "minimax_h3_fl2va_pruned_fp16.safetensors")
        encoder = str(Path("h3") / weights.ASSETS["int8"].name)
        self.files.update(diffusion_models=[base], text_encoders=["qwen3vl_4b_bf16.safetensors", encoder])
        with patch.dict(sys.modules, {"nodes": Mock()}), self.assertRaises(FileNotFoundError) as error:
            self.nodes.OpenH3Loader.execute(
                *(weights.ASSETS[k].name for k in ("fl2va", "nvfp4", "video_vae"))
            )
        self.assertIn(f"Select the installed model {base}", str(error.exception))
        self.assertIn(f"Select the installed encoder {encoder}", str(error.exception))
        self.assertNotIn("qwen3vl_4b", str(error.exception))

    def test_missing_vae_suggests_an_installed_one(self):
        vae = str(Path("h3") / "minimax_h3_video_vae_int8_convrot.safetensors")
        self.files["vae"] = ["fast_h3_vae_noncausal_24l.safetensors", vae]
        with patch.dict(sys.modules, {"nodes": Mock()}), self.assertRaises(FileNotFoundError) as error:
            self.nodes.OpenH3Loader.execute(
                *(weights.ASSETS[k].name for k in ("fl2va", "nvfp4", "video_vae"))
            )
        self.assertIn(f"Select the installed VAE {vae}", str(error.exception))

    def test_latest_checkpoint_is_resolved_when_queued(self):
        node = self.nodes.OpenH3LoadCheckpoint
        latest = self.nodes.LATEST_CHECKPOINT
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(self.nodes.checkpoints, "directory", return_value=Path(folder)),
            patch.object(self.nodes.checkpoints, "load") as load,
        ):
            self.assertEqual(node.define_schema().inputs[0].default, latest)
            self.assertIsNone(node.fingerprint_inputs(latest))
            with self.assertRaisesRegex(FileNotFoundError, "No checkpoints"):
                node.execute(latest)
            seen = []
            # A second file, then the same name written again.
            for name, time in (("a", 1), ("b", 2), ("b", 3)):
                path = Path(folder, f"{name}.safetensors")
                path.touch()
                os.utime(path, (time, time))
                seen += [node.fingerprint_inputs(latest)] * 2
                self.assertEqual(seen[-1], node.fingerprint_inputs(latest))
            self.assertEqual(len(set(seen)), 3)
            self.assertEqual(node.fingerprint_inputs("c"), "c")
            node.execute(latest)
            load.assert_called_once_with("b.safetensors")

    def test_example_names_reuse_nested_files_and_respect_explicit_selection(self):
        loader = self.nodes.OpenH3Loader
        assets = [weights.ASSETS[key] for key in ("ref2va", "nvfp4", "video_vae")]
        names = [asset.name for asset in assets]
        paths = [str(Path("h3") / name) for name in names]
        self.files.update({asset.category: [path] for asset, path in zip(assets, paths, strict=True)})
        other = str(Path("other") / names[0])
        self.files["diffusion_models"].append(other)
        for field, name, path in zip(loader.define_schema().inputs, names, paths, strict=True):
            self.assertIn(name, field.options)
            self.assertIn(path, field.options)
        native = Mock()
        native.UNETLoader.return_value.load_unet.return_value = (Mock(),)
        native.CLIPLoader.return_value.load_clip.return_value = (Mock(),)
        native.VAELoader.return_value.load_vae.return_value = (Mock(),)
        with patch.dict(sys.modules, {"nodes": native}), patch.object(self.nodes, "stage"):
            loader.execute(*names)
            native.UNETLoader.return_value.load_unet.assert_called_once_with(paths[0], "default")
            native.CLIPLoader.return_value.load_clip.assert_called_once_with(paths[1], "minimax")
            native.VAELoader.return_value.load_vae.assert_called_once_with(paths[2])
            loader.execute(other, *names[1:])
            native.UNETLoader.return_value.load_unet.assert_called_with(other, "default")

    def test_caption_filters_ignore_folders_and_keep_relative_paths(self):
        names = [str(Path(folder) / "qwen3vl_4b_bf16.safetensors") for folder in ("open_h3", "h3")]
        self.files["text_encoders"] = [*names, weights.ASSETS["nvfp4"].name, "qwen3vl_32b.safetensors"]
        caption = self.nodes.OpenH3VideoPrompt.define_schema().inputs[1]
        self.assertCountEqual(caption.options, [*names, "qwen3vl_4b_bf16.safetensors"])
        encoder = self.nodes.OpenH3Loader.define_schema().inputs[1]
        self.assertEqual(encoder.options, [weights.ASSETS["nvfp4"].name])

    def test_local_prompt_example_resolves_its_saved_caption_model(self):
        example = ROOT / "example_workflows" / "Open H3 Regenerate 2K Local Prompt.json"
        nodes = json.loads(example.read_text(encoding="utf-8"))["nodes"]
        settings = next(n["widgets_values_named"] for n in nodes if n["type"] == "OpenH3VideoPrompt")
        name = settings["caption_model"]
        caption = self.nodes.OpenH3VideoPrompt
        native = Mock()
        load = native.CLIPLoader.return_value.load_clip
        load.return_value = (Mock(),)
        with (
            patch.dict(sys.modules, {"nodes": native}),
            patch.object(self.nodes.caption, "keyframes"),
            patch.object(self.nodes.caption, "describe"),
        ):
            for folder in ("h3", "open_h3"):
                nested = str(Path(folder) / name)
                self.files["text_encoders"] = [nested]
                self.assertEqual(caption.define_schema().inputs[1].options, [nested, name])
                caption.execute(draft=Mock(), **settings)
                load.assert_called_with(nested)
            load.reset_mock()
            other = "qwen3vl_8b_bf16.safetensors"
            self.files["text_encoders"] = [other]
            self.assertEqual(caption.define_schema().inputs[1].options, [other])
            with self.assertRaisesRegex(FileNotFoundError, f"Select {other}"):
                caption.execute(draft=Mock(), **settings)
            load.assert_not_called()
