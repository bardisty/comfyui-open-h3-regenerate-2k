import gc
import math
import os
import random
import sys
import tempfile
import unittest
import weakref
from contextlib import ExitStack
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from open_h3 import decode, pipeline, video, weights
from open_h3.video import WINDOW, Draft, frame_buffer, stitch, window_count, window_range, window_starts


def comfyui(free=1 << 40, video=str):
    """Stand in for what reading a video needs from ComfyUI."""
    mm = Mock(get_free_memory=Mock(return_value=free))
    api = SimpleNamespace(InputImpl=SimpleNamespace(VideoFromFile=video))
    modules = {"comfy": SimpleNamespace(model_management=mm), "comfy.model_management": mm}
    return patch.dict(sys.modules, {**modules, "comfy_api.latest": api})


def thumbnails(damaged=()):
    """Decode a FakeFile like video._thumbnails. A seek to a damaged timestamp returns a wrong picture."""

    def decode(clip, first, last, keyframes=None):
        if keyframes is not None:
            keyframes.extend((pts - 512, pts) for pts in FakeFile.PTS[::50])
        end = 0 if last == math.inf else float((last - first) * FakeFile.TICK)
        start = float((first + Fraction(1, 2)) * FakeFile.TICK)
        found = FakeFile(start_time=start, duration=end).get_components().images
        shown = (found[:, 0, 0, 0] * 300).round().int().tolist()
        return [(FakeFile.PTS[i], np.full((2, 2), i % 200 + 50 * (first in damaged))) for i in shown]

    return patch.object(video, "_thumbnails", decode)


def container(name="matroska,webm"):
    av = MagicMock()
    opened = av.open.return_value.__enter__.return_value
    opened.format.name = name
    opened.streams.video = [SimpleNamespace(time_base=FakeFile.TICK)]
    return patch.dict(sys.modules, {"av": av})


class FakeFile:
    """A 30 fps file with a gap and an uneven frame rate, cut by timestamp like ComfyUI's VideoFromFile."""

    TICK = Fraction(1, 15360)
    PTS = [i * 512 + (i % 3) * 7 + (20_000 if i > 150 else 0) for i in range(300)]
    reads = []

    def __init__(self, source="clip", *, start_time=0, duration=0, crop=None):
        self.trim, self.crop = (start_time, duration), crop

    def get_components(self):
        start, duration = self.trim
        first = int(start / self.TICK)
        last = int((start + duration) / self.TICK) if duration else self.PTS[-1] + 1
        # Like MP4, seek to the last keyframe decoded by then, even if it's displayed later.
        seek = max((pts for pts in self.PTS[::50] if pts - 512 <= first), default=0) if first else 0
        shown = [i for i, pts in enumerate(self.PTS) if max(first, seek) <= pts < last]
        size = self.crop[:1:-1] if self.crop else (36, 64)
        self.reads.append((len(shown), size))
        frames = torch.tensor(shown, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, *size, 3) / 300
        audio = {"waveform": torch.ones(1, 1, 80_000), "sample_rate": 8000}
        return SimpleNamespace(images=frames, audio=audio, frame_rate=Fraction(30))

    def as_cropped(self, x, y, width, height):
        assert (x, y, width, height) == (0, 0, 2, 2)
        return FakeFile(start_time=self.trim[0], duration=self.trim[1], crop=(x, y, width, height))

    def get_stream_source(self):
        return "clip"

    def get_active_trim_window(self):
        return self.trim

    def get_active_crop_rect(self):
        return self.crop

    def get_dimensions(self):
        return 64, 36

    def get_frame_rate(self):
        return Fraction(30)

    def get_duration(self):
        start, duration = self.trim
        return duration or float(self.PTS[-1] * self.TICK) - start


class LongVideos(unittest.TestCase):
    def test_pass_layout(self):
        self.assertEqual(window_starts(124), [0])
        self.assertEqual(window_starts(125), [0, 17])
        self.assertEqual(window_starts(240), [0, 119])
        self.assertEqual(window_starts(253), [0, 68, 136])
        self.assertEqual(window_starts(360), [0, 119, 238])
        for count in range(125, 2000):
            starts = window_starts(count)
            self.assertEqual(len(starts), window_count(count))
            self.assertEqual(starts[0], 0)
            self.assertIn(starts[-1] + WINDOW - count, range(17))
            for start, following in pairwise(starts):
                # Both windows have to split the frames they share into the same latent frames.
                self.assertEqual((following - start) % 17, 0)
                shared = video.shared_latents(start, following)
                self.assertGreaterEqual(shared, 2)
                self.assertEqual(video.video_length(shared), start + WINDOW - following)

    def test_pass_count_needs_no_list(self):
        self.assertEqual([window_count(n) for n in (1, 124, 125, 243, 244)], [1, 1, 2, 2, 3])
        self.assertEqual(window_count(124 + 119 * 10**12), 10**12 + 1)

    def test_global_frame_clock_and_audio(self):
        for rate, n in [(Fraction(30), 316), (Fraction(30000, 1001), 1179), (Fraction(15), 160)]:
            frames = torch.arange(n).view(-1, 1, 1, 1).expand(-1, 4, 2, 3) / n
            waveform = torch.arange(44100 * 40).view(1, 1, -1)
            source = Mock()
            source.get_components.return_value = SimpleNamespace(
                frame_rate=rate, images=frames, audio={"waveform": waveform, "sample_rate": 44100}
            )
            with comfyui():
                draft = Draft.read(source, True)
            source.get_components.assert_called_once()
            self.assertTrue(draft.portrait)
            count = round(n * 24 / rate)
            result = torch.full((count, 4, 2, 3), torch.nan)
            end = 0
            for start in window_starts(count):
                end = stitch(result, draft.window(start, (2, 4)), start, end)
            self.assertEqual(end, count)
            expected = frames[[int(i * rate / 24) for i in range(count)]]
            torch.testing.assert_close(result, expected)
            expected_audio = waveform[..., : round(count * 44100 / 24)]
            torch.testing.assert_close(draft.audio["waveform"], expected_audio)

    def test_part_count_depends_on_free_memory(self):
        self.assertEqual(video.source_bytes(1800, (1920, 1080)), 44_789_760_000)
        gb = 1 << 30
        for size, free, parts in ((10, 20, 1), (10, 19, 3), (45, 28, 12), (10, 4, 10)):
            with self.subTest(size=size, free=free), comfyui(video=FakeFile):
                for name in ("mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"):
                    with container(name):
                        self.assertEqual(video.part_count(FakeFile(), size * gb, free * gb), parts)
                with container("mpegts"):
                    self.assertEqual(video.part_count(FakeFile(), size * gb, free * gb), 1)
                    self.assertEqual(video.part_count(object(), size * gb, free * gb), 1)

    def test_long_files_read_in_parts_match_a_full_read(self):
        for trim in ((0, 0), (1.7, 0), (1.7, 6.1)):
            source = FakeFile(start_time=trim[0], duration=trim[1])
            with self.subTest(trim=trim), container(), thumbnails():
                with comfyui(video=FakeFile):
                    full = Draft.read(source, True)
                self.assertIsInstance(full.frames, torch.Tensor)
                size = video.source_bytes(len(full.frames), (64, 36))
                with comfyui(free=size, video=FakeFile):
                    edges = video.split_times(source, len(full.frames) // 5)
                    self.assertGreaterEqual(len(edges), 5)
                    FakeFile.reads.clear()
                    with patch.object(video, "split_times", return_value=edges):
                        parts = Draft.read(source, True)
                    self.assertEqual(parts.count, full.count)
                    self.assertEqual(parts.frames.shape, tuple(full.frames.shape))
                    torch.testing.assert_close(parts.audio, full.audio)
                    for start in window_starts(full.count):
                        for target in ((64, 36), (32, 16)):
                            expected = full.window(start, target, preserve=True)
                            got = parts.window(start, target, preserve=True)
                            self.assertTrue(torch.equal(got, expected))
                    rows = torch.tensor([0, 90, len(full.frames) - 1])
                    self.assertTrue(torch.equal(parts.frames[rows, ..., :3], full.frames[rows, ..., :3]))
                probe, *loaded = FakeFile.reads
                self.assertEqual(probe, (len(full.frames), (2, 2)))
                self.assertLess(max(count for count, _ in loaded), len(full.frames) // 2)

    def in_parts(self, length):
        with thumbnails():
            return video.FileFrames(FakeFile(), 300, video.split_times(FakeFile(), length))

    def test_cuts_avoid_the_gap_before_a_keyframe(self):
        # Decoded at 90 and 95 but displayed at 100 and 110. The frames shown in between belong to earlier parts.
        keyframes = [(0, 0), (90, 100), (95, 110), (200, 200)]
        for cut, expected in ((50, 50), (89, 89), (90, 110), (99, 110), (110, 110), (200, 200)):
            self.assertEqual(video.safe_cut(cut, keyframes), expected)
        with container(), comfyui(video=FakeFile):
            for length in (1, 7, 60, 299):
                frames = self.in_parts(length)
                self.assertEqual(sorted(set(frames.edges[:-1])), frames.edges[:-1])
                rows = [round(float(frames[[i], ..., :1].mean()) * 300) for i in range(0, 300, 7)]
                self.assertEqual(rows, list(range(0, 300, 7)))

    def test_only_cuts_that_decode_cleanly_are_used(self):
        cuts = [FakeFile.PTS[i] for i in (60, 120, 180, 240)]

        def edges(damaged):
            with container(), thumbnails(damaged):
                return [int(t / FakeFile.TICK) for t in video.split_times(FakeFile(), 60)[1:-1]]

        with self.assertNoLogs(level="WARNING"):
            self.assertEqual(edges(()), cuts)
            self.assertEqual(edges(cuts[1:2]), [cuts[0], *cuts[2:]])
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(edges(cuts[1:3]), [cuts[0], cuts[3]])
        self.assertIn("few large parts", logs.output[0])
        every = FakeFile.PTS[1:]
        with (
            container(),
            thumbnails(every),
            comfyui(free=1000, video=FakeFile),
            self.assertLogs(level="WARNING"),
        ):
            self.assertIsInstance(Draft.read(FakeFile(), True).frames, torch.Tensor)

    def test_parts_always_add_up_to_a_full_read(self):
        # Joined clips show frames out of order or repeat a timestamp. Some seeks lose frames or damage them.
        for seed in range(1000):
            rng = random.Random(seed)
            n = rng.randint(1, 30)
            order = sorted(rng.choices(range(2 * n), k=n))
            for _ in range(rng.choice((0, 1, 4))):
                order.insert(rng.randrange(n), order.pop(rng.randrange(n)))
            begin, length = rng.choice((0, order[0])), rng.choice((0, n))
            end = begin + length if length else math.inf

            def decode(clip, first, last, keyframes=None, *, seed=seed, begin=begin, order=order):
                seek = random.Random(seed * 1000 + first).random() if first != begin else 0
                position = next((i for i, pts in enumerate(order) if pts >= first), 0) + 2 * (seek > 0.8)
                frames = []
                for i in range(position, len(order)):
                    if order[i] >= last:
                        break
                    if order[i] >= first:
                        damage = 50 * (0.6 < seek < 0.8 and i % 3 == 0)
                        frames.append((order[i], np.full((1, 1), i * 5 + damage)))
                return frames

            clip = SimpleNamespace(
                get_stream_source=lambda: "clip", get_active_trim_window=lambda window=(begin, length): window
            )
            with (
                container() as modules,
                patch.object(video, "_thumbnails", decode),
                patch.object(video, "stage"),
            ):
                opened = modules["av"].open.return_value.__enter__.return_value
                opened.streams.video = [SimpleNamespace(time_base=1)]
                cuts = [int(time) for time in video.split_times(clip, rng.randint(1, n))[1:-1]]
            parts = [frame for part in pairwise([begin, *cuts, end]) for frame in decode(clip, *part)]
            self.assertEqual(parts, decode(clip, begin, end), seed)

    def test_unreadable_metadata_never_blocks_a_clip(self):
        for error in (ValueError("no duration"), OSError("bad header")):
            source = FakeFile()
            source.get_duration = Mock(side_effect=error)
            with comfyui(free=1, video=FakeFile):
                self.assertEqual(len(Draft.read(source, True).frames), 300)

    def test_release_keeps_only_what_a_retry_can_read_again(self):
        def draft(frames):
            return Draft(frames, Fraction(24), 1, None)

        frames = torch.zeros(1, 2, 2, 3)
        for retry in (True, False):
            whole = draft(frames)
            whole.release(retry=retry)
            self.assertEqual(whole.frames is None, not retry)
            with container(), comfyui(video=FakeFile):
                parts = draft(self.in_parts(50))
                parts.release(retry=retry)
                self.assertIsNone(parts.frames.part)
                self.assertEqual(len(parts.frames[[0, 299], ..., :3]), 2)

    def test_parts_that_lose_frames_are_rejected(self):
        cut = float((FakeFile.PTS[100] + Fraction(1, 2)) * FakeFile.TICK)
        with comfyui(video=FakeFile):
            frames = video.FileFrames(FakeFile(), 301, [0, cut, None])
            with self.assertRaisesRegex(ValueError, "Can't read this long video in parts"):
                frames[[200], ..., :3]

    def test_blend_only_in_middle_of_overlap(self):
        for count in (125, 192, 240, 244):
            out = torch.empty(count)
            end = stitch(out, torch.zeros(WINDOW), 0, 0)
            start = count - WINDOW
            self.assertEqual(stitch(out, torch.ones(WINDOW), start, end), count)
            self.assertTrue((out[:start] == 0).all())
            self.assertTrue((out[WINDOW:] == 1).all())
            self.assertTrue((out.diff() >= 0).all())
            self.assertEqual(int(((out > 0) & (out < 1)).sum()), min(12 - count % 2, WINDOW - start))
            torch.testing.assert_close(out, 1 - out.flip(0))

    def test_disk_buffer_keeps_views_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as root, patch.object(video, "MEMORY_LIMIT", 1):
            frames = frame_buffer(3, 5, 4, root)
            frames.fill_(0.5)
            view = frames[1:]
            del frames
            gc.collect()
            torch.testing.assert_close(view, torch.full((2, 4, 5, 3), 0.5))
            del view
            gc.collect()
            self.assertEqual(list(Path(root).iterdir()), [])
            with patch("open_h3.video.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(OSError, "GB free"):
                    frame_buffer(3, 5, 4, root)

    def test_buffer_claims_space_where_truncate_does_not(self):
        with tempfile.TemporaryDirectory() as root, patch.object(video, "MEMORY_LIMIT", 1):
            # Linux has posix_fallocate. The stand-in still has to size the file for the mapping.
            claim = Mock(side_effect=lambda file, _, size: os.ftruncate(file, size))
            with patch.object(video.os, "posix_fallocate", claim, create=True):
                self.assertEqual(frame_buffer(2, 4, 4, root).shape, (2, 4, 4, 3))
            self.assertEqual(claim.call_args.args[1:], (0, 2 * 4 * 4 * 3 * 4))
            full = Mock(side_effect=OSError(28, "No space left on device"))
            with patch.object(video.os, "posix_fallocate", full, create=True), self.assertRaises(OSError):
                frame_buffer(2, 4, 4, root)
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_space_for_a_large_result_is_claimed_once_before_sampling(self):
        real = decode.frame_buffer
        for limit, first in ((1, "claim"), (1 << 40, "sample")):
            events = []

            def claim(*args, events=events):
                events.append("claim")
                return real(*args)

            with (
                self.subTest(limit=limit),
                patch.object(video, "MEMORY_LIMIT", limit),
                patch.object(decode, "frame_buffer", claim),
            ):
                self.run_pipeline(False, False, on_sample=lambda events=events: events.append("sample"))
            self.assertEqual(events[0], first)
            self.assertEqual((events.count("claim"), events.count("sample")), (1, 3))

        with (
            patch.object(video, "MEMORY_LIMIT", 1),
            patch.object(decode, "frame_buffer", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "^disk full$"),
        ):
            self.run_pipeline(
                False, False, on_sample=lambda: self.fail("Sampled without space for the result")
            )

    def test_an_error_while_sampling_releases_the_source_and_the_claimed_space(self):
        held = []
        read, claim = Draft.read, decode.frame_buffer

        def keep(create):
            def wrapper(*args):
                result = create(*args)
                held.append(weakref.ref(result))
                return result

            return wrapper

        def fail():
            raise RuntimeError("sampling broke")

        with (
            patch.object(video, "MEMORY_LIMIT", 1),
            patch.object(pipeline.Draft, "read", keep(read)),
            patch.object(decode, "frame_buffer", keep(claim)),
        ):
            try:
                self.run_pipeline(False, False, on_sample=fail)
            except RuntimeError as exc:
                kept = exc
        self.assertEqual(str(kept), "sampling broke")
        self.assertEqual([ref() for ref in held], [None, None])

    def test_pipeline_joins_and_reuses_weights(self):
        for ic in (False, True):
            for crop in (False, True):
                with self.subTest(ic=ic, crop=crop):
                    self.run_pipeline(ic, crop)

    def run_pipeline(self, ic, crop, on_sample=lambda: None):
        with ExitStack() as stack:
            root = stack.enter_context(tempfile.TemporaryDirectory())
            mm = Mock()
            updates = []
            modules = {
                "comfy": SimpleNamespace(model_management=mm),
                "comfy.model_management": mm,
                "comfy.utils": SimpleNamespace(
                    ProgressBar=lambda total: SimpleNamespace(total=total, update_absolute=updates.append)
                ),
                "folder_paths": SimpleNamespace(
                    get_temp_directory=lambda: root,
                    get_folder_paths=lambda _: [],
                    get_filename_list=lambda _: [],
                    get_output_directory=lambda: root,
                ),
                "comfy_api.latest": SimpleNamespace(
                    InputImpl=SimpleNamespace(VideoFromComponents=lambda x: x),
                    Types=SimpleNamespace(VideoComponents=SimpleNamespace),
                ),
            }
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.dict(pipeline.TARGETS, {"test": (64, 32, 30)}))
            stack.enter_context(patch.object(pipeline, "plan", return_value=((64, 32), [], 30)))
            stack.enter_context(patch.object(weights, "plan_install", return_value=({}, {})))
            for name in ("check_base", "check_vae", "encode_prompt", "Refinement", "sample"):
                stack.enter_context(patch.object(pipeline, name))
            model, vae = Mock(), Mock()
            count = 253
            shape = (count, 64, 32, 3) if ic else (count, 32, 64, 3)
            source = torch.arange(count).reshape(-1, 1, 1, 1).expand(shape) / count
            windows = []

            def encode(pixels):
                windows.append(pixels)
                h, w = pixels.shape[1:3]
                return torch.zeros(1, 24, 37, h // 16, w // 16)

            vae.encode.side_effect = encode
            vae.decode.side_effect = lambda _: windows.pop(0).unsqueeze(0)
            pipeline.sample.side_effect = lambda model, ref, cond, initial, *_: (on_sample(), initial)[1]
            result, images, latent = pipeline.run(
                source,
                model,
                Mock(),
                vae,
                "street",
                "test",
                "auto",
                "up3" if ic else "3 steps",
                7,
                False,
                long_video="windows",
                **({"framing": "center crop"} if crop else {}),
            )
            self.assertIs(result.images, images)
            self.assertEqual(result.frame_rate, 24)
            if crop:
                torch.testing.assert_close(images, source[:, :, 1:-1] if ic else source[:, 1:-1])
            else:
                # No API framing argument must preserve the input's 2:1 aspect ratio.
                shape = (count, 60, 30, 3) if ic else (count, 30, 60, 3)
                torch.testing.assert_close(images, source[:, :1, :1].expand(shape))
            self.assertEqual(latent["open_h3_window_starts"], [0, 68, 136])
            self.assertEqual(latent["open_h3_frame_count"], len(images))
            self.assertEqual(latent["samples"].shape[:3], (3, 24, 37))
            self.assertEqual(pipeline.encode_prompt.call_count, 3 if ic else 1)
            self.assertEqual(pipeline.sample.call_count, 3)
            pipeline.Refinement.assert_called_once()
            model.clone.assert_called_once()
            self.assertEqual(sorted(updates), updates)
            self.assertEqual(updates[-1], 3 * 5 * pipeline.BLOCKS)

    def test_window_range_and_trimmed_stitch_match_full_stitch(self):
        for count in (125, 150, 192, 240, 244, 245, 253, 360):
            starts = window_starts(count)
            passes = [torch.rand(WINDOW, 2, 2, 3) for _ in starts]
            full = torch.full((count, 2, 2, 3), torch.nan)
            end = 0
            for start, frames in zip(starts, passes, strict=True):
                end = stitch(full, frames, start, end)
            trimmed = torch.full((count, 2, 2, 3), torch.nan)
            end = 0
            for i, (start, frames) in enumerate(zip(starts, passes, strict=True)):
                lo, hi = window_range(starts, i, WINDOW, count)
                end = stitch(
                    trimmed, frames[lo:hi], start, end, frame_offset=lo, window_end=min(start + WINDOW, count)
                )
            self.assertEqual(end, count)
            self.assertTrue(torch.equal(trimmed, full), count)

    def test_standard_vae_encode_and_decode_slicing_exactness(self):
        # Model ComfyUI's exact 17-frame causal chunking math on CPU.
        class FakeStandardVAE:
            def __init__(self):
                self.first_stage_model = SimpleNamespace(
                    noncausal=False,
                    clip_length=17,
                    token_drop=3,
                    vae_ratio_t=4,
                    tokens_chunk_size=5,
                    token_overlap=2,
                    frame_overlap=5,
                )
                self.encode_lengths = []
                self.decode_tokens = []

            def encode(self, pixels):
                self.encode_lengths.append(len(pixels))
                chunks = []
                for i in range(-(-len(pixels) // 17)):
                    part = pixels[i * 17 : (i + 1) * 17]
                    if len(part) < 17:
                        part = torch.cat([part, part[-1:].repeat(17 - len(part), 1, 1, 1)], dim=0)
                    # Deterministic per-chunk 5-token summary.
                    base = part.mean(dim=(1, 2, 3))
                    toks = torch.stack([base[k * 3 : k * 3 + 5].mean() for k in range(5)])
                    chunks.append(toks.view(1, 1, 5, 1, 1).expand(1, 24, 5, 2, 2).clone())
                return torch.cat(chunks, dim=2)[:, :, :-3]

            def decode(self, z):
                self.decode_tokens.append(z.shape[2])
                t = z.shape[2]
                num_chunks = (t - 2) // 5
                out = torch.empty((17 * num_chunks + 5, 32, 32, 3), dtype=torch.float32)
                dec_overlap = None
                pos = 0
                for i in range(num_chunks):
                    chunk_z = z[0, 0, i * 5 : i * 5 + 7, 0, 0]
                    # 28 decoded frames from 7 tokens -> split into [3:20] (17f) and [23:28] (5f).
                    raw = torch.linspace(0, 1, 28)[:, None, None, None] + chunk_z.mean()
                    first = raw[3:20].expand(17, 32, 32, 3).clone()
                    second = raw[23:28].expand(5, 32, 32, 3).clone()
                    if dec_overlap is not None:
                        w = torch.arange(5, dtype=torch.float32).view(5, 1, 1, 1) / 5
                        first[:5] = dec_overlap * (1 - w) + first[:5] * w
                    out[pos : pos + 17].copy_(first)
                    pos += 17
                    dec_overlap = second
                out[pos : pos + 5].copy_(dec_overlap)
                return out.unsqueeze(0)

        vae = FakeStandardVAE()
        for n_real in (1, 17, 24, 50, 68, 86, 90, 124):
            frames = torch.linspace(0, 1, 124).view(124, 1, 1, 1).expand(124, 32, 32, 3).clone()
            frames[n_real:] = frames[n_real - 1 : n_real]
            expected = vae.encode(frames)
            vae.encode_lengths.clear()
            got = video.encode_video(vae, frames, n_real)
            self.assertTrue(torch.equal(got, expected), n_real)
            if n_real <= 86:
                self.assertLess(vae.encode_lengths[0], 124, n_real)

        with ExitStack() as stack:
            root = stack.enter_context(tempfile.TemporaryDirectory())
            mm = Mock()
            modules = {
                "comfy": SimpleNamespace(model_management=mm),
                "comfy.model_management": mm,
                "folder_paths": SimpleNamespace(get_temp_directory=lambda: root),
                "comfy_api.latest": SimpleNamespace(
                    InputImpl=SimpleNamespace(VideoFromComponents=lambda x: x),
                    Types=SimpleNamespace(VideoComponents=SimpleNamespace),
                ),
            }
            stack.enter_context(patch.dict(sys.modules, modules))
            for count in (50, 90, 150, 253):
                starts = window_starts(count)
                z = torch.randn(len(starts), 24, 37, 2, 2)
                latent = {
                    "samples": z,
                    "open_h3_window_starts": starts,
                    "open_h3_frame_count": count,
                    "open_h3_crop": [32, 32],
                }
                vae.decode_tokens.clear()
                _, got = decode.decode(latent, vae)
                self.assertTrue(any(tok < 37 for tok in vae.decode_tokens), count)
                with patch.object(decode, "is_standard_h3_vae", return_value=False):
                    _, expected = decode.decode(latent, vae)
                self.assertTrue(torch.equal(got, expected), count)

    def test_stage_batched_multi_window_order(self):
        events = []
        with ExitStack() as stack:
            root = stack.enter_context(tempfile.TemporaryDirectory())
            mm = Mock()
            modules = {
                "comfy": SimpleNamespace(model_management=mm),
                "comfy.model_management": mm,
                "comfy.utils": SimpleNamespace(ProgressBar=lambda total: Mock(total=total)),
                "folder_paths": SimpleNamespace(
                    get_temp_directory=lambda: root,
                    get_folder_paths=lambda _: [],
                    get_filename_list=lambda _: [],
                ),
            }
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.dict(pipeline.TARGETS, {"test": (64, 32, 32)}))
            stack.enter_context(patch.object(pipeline, "plan", return_value=((32, 32), [(64, 32)], 32)))
            stack.enter_context(
                patch.object(weights, "plan_install", return_value=({"upscaler": "test"}, {}))
            )
            for name in ("check_base", "check_vae", "load_upscaler", "Refinement"):
                stack.enter_context(patch.object(pipeline, name))
            vae = Mock()
            vae.encode.side_effect = lambda x: (events.append("encode"), torch.zeros(1, 24, 37, 2, 2))[1]
            stack.enter_context(
                patch.object(pipeline, "encode_prompt", side_effect=lambda *a, **kw: events.append("prompt"))
            )
            stack.enter_context(
                patch.object(
                    pipeline,
                    "upscale",
                    side_effect=lambda *a: (events.append("upscale"), torch.zeros(1, 24, 37, 2, 4))[1],
                )
            )
            stack.enter_context(
                patch.object(
                    pipeline,
                    "sample",
                    side_effect=lambda *a: (events.append("sample"), torch.zeros(1, 24, 37, 2, 4))[1],
                )
            )
            source = torch.zeros(240, 32, 64, 3)
            pipeline.refine(
                source, Mock(), Mock(), vae, "road", "test", "auto", "up3", 1, False, long_video="windows"
            )
        self.assertEqual(
            events, ["encode", "encode", "prompt", "prompt", "upscale", "upscale", "sample", "sample"]
        )

    def test_draft_window_low_fps_dedup_matches_naive(self):
        frames = torch.rand(10, 12, 16, 3) * 1.2 - 0.1
        src = SimpleNamespace(
            get_components=lambda: SimpleNamespace(images=frames, audio=None, frame_rate=Fraction(12))
        )
        with comfyui():
            draft = Draft.read(src, False)
        got = draft.window(0, (8, 6), 20, preserve=True)
        expected = (
            torch.nn.functional.interpolate(
                frames[[i // 2 for i in range(20)]].movedim(-1, 1),
                (6, 8),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            .movedim(1, -1)
            .clamp(0, 1)
        )
        torch.testing.assert_close(got, expected)
