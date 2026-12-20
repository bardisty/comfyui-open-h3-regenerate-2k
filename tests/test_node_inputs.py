"""Exercise the options given to ComfyUI without loading models or starting a server."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from open_h3 import weights

ROOT = Path(__file__).parents[1]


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
        options = {field.name: field.options for field in loader.define_schema().inputs}
        self.assertEqual(options["base"], [weights.ASSETS[key].name for key in ("fl2va", "ref2va")])
        self.assertEqual(options["text_encoder"], [weights.ASSETS[k].name for k in weights.ENCODERS])
        for path in (ROOT / "example_workflows").glob("*.json"):
            for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]:
                if node["type"] != "OpenH3Loader":
                    continue
                settings = node["widgets_values_named"]
                for key, name in settings.items():
                    self.assertIn(name, options[key], path.name)
                with (
                    patch.dict(sys.modules, {"nodes": Mock()}),
                    self.assertRaisesRegex(FileNotFoundError, "Run Download Open H3 Models"),
                ):
                    loader.execute(**settings)

    def test_partial_installs_keep_both_variants_and_encoders(self):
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
                options = {field.name: field.options for field in loader.define_schema().inputs}
                self.assertCountEqual(options["base"], [fl, ic])
                self.assertCountEqual(options["text_encoder"], [nv, int8])
                self.assertEqual(options["base"][0], bases[0])
                self.assertEqual(options["text_encoder"][0], encoders[0])
                with self.assertRaisesRegex(FileNotFoundError, "Run Download Open H3 Models") as error:
                    loader.execute(*missing, vae)
                if missing[0] in bases:
                    self.assertIn(f"Select the installed encoder {int8}", str(error.exception))
                else:
                    workflow = "Ref2VA IC" if ic in bases else "FL2VA"
                    self.assertIn(f"open a {workflow} workflow", str(error.exception))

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
        self.assertEqual(encoder.options, [weights.ASSETS[k].name for k in weights.ENCODERS])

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
            self.assertEqual(caption.define_schema().inputs[1].options, [other, name])
            with self.assertRaisesRegex(FileNotFoundError, f"Select {other}"):
                caption.execute(draft=Mock(), **settings)
            load.assert_not_called()
