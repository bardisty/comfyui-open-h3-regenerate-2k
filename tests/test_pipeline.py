import hashlib
import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from open_h3 import adapters, pipeline
from open_h3.video import Draft


class ReleaseRecipes(unittest.TestCase):
    def test_standard(self):
        self.assertEqual(pipeline.schedule("3 steps"), [0.909375, 6 / 7, 2 / 3, 0])
        self.assertAlmostEqual(pipeline.schedule("2 steps")[1], 0.49411764705882355)

    def test_hyperflow(self):
        grid = pipeline.schedule("hf8")
        self.assertEqual(len(grid), 9)
        self.assertEqual(grid[0], 1)
        self.assertEqual(pipeline.schedule("up4"), grid[-5:])
        self.assertEqual(pipeline.schedule("up3"), grid[-4:])
        for actual, expected in zip(grid[-5:], [0.923077, 0.834942, 0.696852, 0.468753, 0], strict=True):
            self.assertAlmostEqual(actual, expected, places=5)
        pairs = torch.tensor([[1, 1], [0.999, 0.999]] + [[1 - grid[i], 1 - grid[i + 1]] for i in range(8)])
        rows = adapters.pair_rows(pairs, pipeline.schedule("up3"))
        self.assertEqual(rows.tolist(), [7, 8, 9, 1, 0])
        with self.assertRaisesRegex(ValueError, "time pair"):
            adapters.pair_rows(pairs[1:], grid)

    def test_geometry(self):
        self.assertEqual(pipeline.plan("4K", "auto", True), ((1344, 768), [(2560, 1440), (3840, 2176)], 2160))
        self.assertEqual(pipeline.plan("1080p", "auto", False)[1:], ([(1920, 1088)], 1080))
        self.assertEqual(pipeline.plan("768p", "768p", False)[1], [])
        self.assertEqual(pipeline.plan("768p", "auto", True)[0], (672, 384))
        with self.assertRaises(ValueError):
            pipeline.plan("2K", "512p", True)

    def test_time_corrections(self):
        # Native H3 can include a spare audio timestep. It must not change the pinned rows.
        ref = object.__new__(adapters.Refinement)
        ref.ic, ref.step, ref.large = True, 0, False
        ref.rows = torch.tensor([3, 2, 1])
        ref.offsets = torch.arange(4).view(1, 4, 1)
        ref.head = torch.arange(4).view(4, 1)
        ref.original_embed = Mock(return_value="native")
        self.assertEqual(ref.embed([0.165, 0.4, 0.999, 1.0], "cpu", torch.float32), "native")
        self.assertEqual(ref.blocks.flatten().tolist(), [3, 3, 2, 1])
        self.assertEqual(ref.final.flatten().tolist(), [3, 3, 2, 1])

    def test_ic_sharp_projections_fold_into_embed(self):
        ref = object.__new__(adapters.Refinement)
        ref.ic, ref.step, ref.large = True, 0, False
        ref.rows = torch.tensor([2, 1, 0])
        ref.offsets = torch.ones(1, 3, 4, dtype=torch.float16) * 0.5
        ref.head = torch.zeros(3, 2, dtype=torch.float16)
        ref.projections = torch.arange(12, dtype=torch.float32).view(1, 4, 3)
        coords = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.0, -1.0]])
        ref.original_embed = Mock(return_value=coords)
        self.assertIs(ref.embed([0.2, 1.0], "cpu", torch.float32), coords)
        expected = coords @ ref.projections.transpose(1, 2) + 0.5
        torch.testing.assert_close(ref.blocks, expected)

    def test_fast_lora_and_swapped_lora_match_matrix_multiply(self):
        base_mod = SimpleNamespace(WeightAdapterBase=object)
        adapters._lora_classes.cache_clear()
        with patch.dict(sys.modules, {"comfy.weight_adapter.base": base_mod}):
            fast_cls, swapped_cls = adapters._lora_classes()
        adapters._lora_classes.cache_clear()
        w = torch.randn(8, 5)
        up = torch.randn(8, 3)
        down = torch.randn(3, 5)
        adapter = fast_cls(set(), (up, down))
        rebuilt = type(adapter)(adapter.loaded_keys, adapter.weights)
        got = rebuilt.calculate_weight(w.clone(), "k", 0.75, 1.0, None, lambda x: x)
        torch.testing.assert_close(got, w + 0.75 * (up @ down))
        torch.testing.assert_close(rebuilt.calculate_weight(w.clone(), "k", 0.0, 1.0, None, lambda x: x), w)
        swap = swapped_cls(set(), (up, down))
        rebuilt_swap = type(swap)(swap.loaded_keys, swap.weights)
        got_swap = rebuilt_swap.calculate_weight(w.clone(), "k", 1.25, 1.0, None, lambda x: x)
        expected_swap = w + 1.25 * (torch.cat([up[4:], up[:4]], dim=0) @ down)
        torch.testing.assert_close(got_swap, expected_swap)

    def test_curve_interpolation_including_upper_endpoint(self):
        table = torch.tensor([[1.0, 3.0], [5.0, 9.0]])
        result = adapters.curve_at(table, torch.tensor([0.0, 0.5, 1.0]))
        torch.testing.assert_close(result, torch.tensor([[1.0, 3.0], [3.0, 6.0], [5.0, 9.0]]))

    def test_projection_mapping(self):
        for prefix, expected in (
            ("transformer_blocks.49", "blocks.49"),
            ("token_refiner.refiner_blocks.1", "token_refiner.blocks.1"),
        ):
            root = "transformer." + prefix
            base = "diffusion_model." + expected
            for i, letter in enumerate("qkv"):
                ((name, _, offset),) = adapters.targets(root + ".attn.to_" + letter, 12)
                self.assertEqual(name, base + ".attn.qkv_proj")
                self.assertEqual(offset, (0, 12 * i, 12))
            b = torch.arange(24).reshape(8, 3)
            out = torch.zeros_like(b)
            for name, subset, offset in adapters.targets(root + ".ff.net.0.proj", 8):
                self.assertEqual(name, base + ".mlp.fc1")
                out.narrow(*offset).copy_(b[subset])
            torch.testing.assert_close(out, torch.cat([b[4:], b[:4]]))

    def test_chunked_input_projection_casts_after_fp32_linear(self):
        rows = torch.randn(17, 12)
        weight = torch.randn(16, 12)
        bias = torch.randn(16)
        sizes = []

        def linear(x):
            sizes.append(len(x))
            self.assertEqual(x.dtype, torch.float32)
            return torch.nn.functional.linear(x, weight, bias)

        result = adapters.project_video(linear, rows, 16, torch.bfloat16, chunk_size=8)
        self.assertEqual(sizes, [8, 8, 1])
        expected = torch.nn.functional.linear(rows, weight, bias).bfloat16()
        torch.testing.assert_close(result, expected)

    def test_silence_and_cleanup_on_failure(self):
        ref = object.__new__(adapters.Refinement)
        ref.sigmas = [1.0, 0.0]
        ref.silence = torch.ones(1, 32, 2, 207)
        ref.blocks, ref.final = 1, 2

        def fail(x, _t, _c, _opts, **kwargs):
            torch.testing.assert_close(x[1], ref.silence)
            self.assertEqual(kwargs["audio_denoise_mask"].sum().item(), 0)
            raise RuntimeError("cancel")

        with self.assertRaisesRegex(RuntimeError, "cancel"):
            ref.forward(
                fail,
                [torch.empty(1, 24, 2, 4, 4), torch.zeros_like(ref.silence)],
                torch.tensor([1000.0]),
                None,
                {},
            )
        self.assertIsNone(ref.blocks)
        self.assertIsNone(ref.final)

    def test_progress_and_cancellation_at_block_boundary(self):
        ref = object.__new__(adapters.Refinement)
        ref.blocks = torch.ones(adapters.BLOCKS, 1)
        ref.final = torch.zeros(1)
        ref.step = 2
        ref.on_block = Mock()
        linear = Mock(return_value=torch.zeros(1))
        x = torch.tensor([0.0])
        torch.testing.assert_close(ref.project(linear, 49, x), torch.ones(1))
        torch.testing.assert_close(ref.project(linear, adapters.BLOCKS, x), torch.zeros(1))
        ref.on_block.assert_called_once_with(2, 49)
        ref.on_block.side_effect = RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            ref.project(linear, 0, x)
        self.assertEqual(linear.call_count, 2)


class ModelInputs(unittest.TestCase):
    def test_wrong_base_names_the_refiner_that_uses_it(self):
        table = torch.rand(1025, 8)
        digest = hashlib.sha256(table.numpy().tobytes()).hexdigest()
        dit = SimpleNamespace(
            use_adaln_curves=True,
            blocks=range(adapters.BLOCKS),
            audio_latents_dim=32,
            final_layer=SimpleNamespace(pdd_steps=1),
            adaln_t_table=table,
        )
        model = Mock()
        model.get_model_object.return_value = dit
        for loaded, ic, message in (
            ("REF_HASH", False, "loaded base is REF2VA. Use it with Open H3 Regenerate 2K IC"),
            ("FL_HASH", True, r"loaded base is FL2VA. Use it with Open H3 Regenerate 2K \(2 or 3 steps"),
            ("other", False, "wrong H3 time curve"),
        ):
            hashes = {"REF_HASH": "", "FL_HASH": "", loaded: digest}
            hashes.pop("other", None)
            with self.subTest(loaded=loaded), patch.multiple(adapters, **hashes):
                with self.assertRaisesRegex(ValueError, message):
                    adapters.check_base(model, ic)
                if loaded != "other":
                    adapters.check_base(model, not ic)

    def test_wrong_text_encoder_is_rejected_by_name(self):
        for name in ("qwen3vl_4b", "clip_l"):
            with self.assertRaisesRegex(ValueError, f"not {name}"):
                pipeline.check_clip(SimpleNamespace(tokenizer=SimpleNamespace(clip=name)))
        pipeline.check_clip(SimpleNamespace(tokenizer=SimpleNamespace(clip="qwen3vl_32b")))
        pipeline.check_clip(SimpleNamespace())  # encode_prompt still checks a wrapped encoder.


class VideoInputs(unittest.TestCase):
    def test_partial_vae_is_rejected_before_sampling(self):
        network = SimpleNamespace(encoder=object(), decoder=object())
        vae = SimpleNamespace(latent_channels=24, first_stage_model=network)
        pipeline.check_vae(vae)
        for missing in ("encoder", "decoder"):
            with self.subTest(missing=missing):
                partial = SimpleNamespace(**{**vars(network), missing: None})
                vae.first_stage_model = partial
                with self.assertRaisesRegex(ValueError, "both encoder and decoder"):
                    pipeline.check_vae(vae)

    def test_single_pass_keeps_all_real_frames(self):
        frames = torch.arange(124).view(124, 1, 1, 1).expand(-1, 2, 4, 3) / 124
        with self.assertRaisesRegex(ValueError, "FL2VA"):
            Draft.read(frames[:90], True)
        for ic in (False, True):
            draft = Draft.read(frames, ic)
            self.assertEqual(draft.count, 124)
            torch.testing.assert_close(draft.window(0, (4, 2)), frames)

    def test_resampling_silence_and_audio_trim(self):
        source = Mock()
        source.get_duration.return_value = 5
        frames = torch.arange(150).view(150, 1, 1, 1).expand(-1, 4, 8, 3) / 150
        source.get_components.return_value = SimpleNamespace(
            frame_rate=Fraction(30),
            images=frames,
            audio={"sample_rate": 1000, "waveform": torch.ones(1, 2, 5100)},
        )
        api = SimpleNamespace(InputImpl=SimpleNamespace(VideoFromFile=str))
        modules = {"comfy": Mock(), "comfy.model_management": Mock(), "comfy_api.latest": api}
        with patch.dict(sys.modules, modules):
            draft = Draft.read(source, True)
        pixels = draft.window(0, (8, 4))
        self.assertEqual(draft.count, 120)
        self.assertEqual(tuple(pixels.shape), (124, 4, 8, 3))
        torch.testing.assert_close(pixels[4], frames[5])
        torch.testing.assert_close(pixels[-1], frames[148])
        self.assertEqual(draft.audio["waveform"].shape[-1], 5000)

    def test_rgb_crop_and_repeat(self):
        frames = torch.zeros(2, 2, 8, 4)
        frames[1, :, 2:6, :3] = 1
        draft = Draft.read(frames, False)
        pixels = draft.window(0, (4, 2))
        self.assertEqual(draft.count, 2)
        self.assertIsNone(draft.audio)
        self.assertEqual(pixels[-1].mean().item(), 1.0)
        self.assertEqual(pixels.shape[-1], 3)

    def test_duration_guard(self):
        for length, ic in ((112, True), (0, True), (0, False)):
            with self.assertRaises(ValueError):
                Draft.read(torch.zeros(length, 3, 4, 3), ic)

    def test_vision_conditioning(self):
        clip = Mock()
        clip.encode_from_tokens_scheduled.return_value = [
            [torch.zeros(1, 2, 5120), {"minimax_token_tags": torch.tensor([0, 1])}]
        ]
        pipeline.encode_prompt(clip, "A road", torch.zeros(124, 4, 4, 3), True)
        args, kwargs = clip.tokenize.call_args
        self.assertIn("<Video 1>", args[0])
        self.assertTrue(args[0].endswith("A road"))
        (item,) = kwargs["minimax_ref_items"]
        self.assertEqual(len(item["data"]), 11)
        self.assertEqual(item["timestamps"][-1], 5.0)

    def test_workflows(self):
        examples = list((Path(__file__).parents[1] / "example_workflows").glob("*.json"))
        self.assertGreaterEqual(len(examples), 2)
        for path in examples:
            graph = json.loads(path.read_text(encoding="utf-8"))
            nodes = {node["id"]: node for node in graph["nodes"]}
            for link, src, output, dst, slot, kind in graph["links"]:
                self.assertIn(link, nodes[src]["outputs"][output]["links"])
                self.assertEqual(nodes[dst]["inputs"][slot]["link"], link)
                types = nodes[dst]["inputs"][slot]["type"].split(",")
                self.assertTrue("*" in types or kind in types)
            if nodes[2]["type"] == "OpenH3Loader":
                ic = nodes[3]["type"] == "OpenH3RegenerateIC"
                self.assertIn("ref2va" if ic else "fl2va", nodes[2]["widgets_values_named"]["base"])
            for node in nodes.values():
                self.assertFalse(node["widgets_values_named"].get("download_missing", False))
                if node["type"] in {"OpenH3Regenerate", "OpenH3RegenerateIC", "OpenH3RefineLatent"}:
                    self.assertEqual(node["widgets_values_named"]["framing"], "preserve")
                    guided = "motion_guidance" in node["widgets_values_named"]
                    index = -2 if guided else -1
                    self.assertEqual(node["widgets_values"][index], "preserve")
                    self.assertEqual(node["inputs"][index]["name"], "framing")
                    if guided:
                        self.assertEqual(node["inputs"][-1]["name"], "motion_guidance")
                        self.assertEqual(node["widgets_values"][-1], 0.7)
