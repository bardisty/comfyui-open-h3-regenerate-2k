import errno
import hashlib
import io
import ssl
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from open_h3 import pipeline, weights


class Weights(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.roots = {"loras": [Path(temp.name)]}
        self.path = self.roots["loras"][0] / "open_h3" / "test.safetensors"
        asset = weights.Asset("test.safetensors", 6, hashlib.sha256(b"abc123").hexdigest())
        mock = patch.dict(weights.ASSETS, {"test": asset})
        mock.start()
        self.addCleanup(mock.stop)

    def test_sizes_never_use_scientific_notation(self):
        for size, expected in (
            (4_150_873_216, "4.15 GB"),
            (1_239_664_536, "1.24 GB"),
            (999_600_000, "999.6 MB"),
            (690_592_992, "690.6 MB"),
            (26_800, "26.8 KB"),
            (0, "0.0 KB"),
        ):
            with self.subTest(size=size):
                self.assertEqual(weights.format_size(size), expected)

    def test_optional_files(self):
        keys = weights.required(True, upscale=False, sharp=0.0)
        self.assertEqual(set(keys), {"ic", "hyperflow", "silence"})
        self.assertNotIn("hyperflow", weights.required(False))
        self.assertIn("curve", weights.required(False))

    @patch.object(weights, "urlopen")
    def test_offline(self, network):
        with self.assertRaisesRegex(FileNotFoundError, "download_missing"):
            weights.resolve(["test"], self.roots)
        self.path.parent.mkdir()
        self.path.write_bytes(b"abc123")
        self.assertEqual(weights.resolve(["test"], self.roots, True)["test"], self.path)
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_bad_hash_never_publishes(self, network):
        response = io.BytesIO(b"abcXYZ")
        response.status = 200
        network.return_value = response
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            weights.resolve(["test"], self.roots, True)
        self.assertFalse(self.path.exists())

    @patch.object(weights, "urlopen")
    def test_interrupted_download_resumes(self, network):
        first = io.BytesIO(b"abc")
        first.status = 200
        rest = io.BytesIO(b"123")
        rest.headers = {"Content-Range": "bytes 3-5/6"}
        rest.status = 206
        network.side_effect = [first, OSError("disk"), rest]
        with patch.object(weights, "RETRY_DELAYS", (0,)), self.assertRaisesRegex(OSError, "disk"):
            weights.resolve(["test"], self.roots, True)
        self.assertFalse(self.path.exists())
        weights.resolve(["test"], self.roots, True)
        self.assertEqual(network.call_args.args[0].headers["Range"], "bytes=3-")
        self.assertEqual(self.path.read_bytes(), b"abc123")

    @patch.object(weights, "urlopen")
    def test_dropped_connections_resume_and_give_up_only_without_new_bytes(self, network):
        def response(data, start):
            body = io.BytesIO(data)
            body.status = 206 if start else 200
            body.headers = {"Content-Range": f"bytes {start}-5/6"}
            return body

        lost = URLError("offline")
        # Two failures in a row are allowed here. New bytes in between start the count again.
        network.side_effect = [lost, lost, response(b"abc", 0), lost, response(b"123", 3)]
        messages = []
        with patch.object(weights, "RETRY_DELAYS", (0, 0)):
            weights.resolve(["test"], self.roots, True, notify=messages.append)
            self.assertEqual(self.path.read_bytes(), b"abc123")
            # Every attempt puts the download text back on the node.
            self.assertTrue(all(m.startswith("Downloading 1/1") for m in messages[::2]))
            retries = [m.split("Retry ")[1][:3] for m in messages[1::2]]
            self.assertEqual(retries, ["1/2", "2/2", "1/2", "2/2"])
            self.path.unlink()
            for error, calls in (
                (lost, 3),
                (HTTPError("", 503, "busy", {}, None), 3),
                (HTTPError("", 404, "gone", {}, None), 1),
                (URLError(ssl.SSLCertVerificationError("clock")), 1),
                (PermissionError("denied"), 1),
            ):
                network.reset_mock()
                network.side_effect = error
                with self.subTest(error=error), self.assertRaises(type(error)):
                    weights.resolve(["test"], self.roots, True, notify=messages.append)
                self.assertEqual(network.call_count, calls)

    @patch.object(weights, "urlopen")
    def test_partial_file_is_hashed_before_connecting(self, network):
        # Servers drop a response that isn't read while a slow disk hashes gigabytes.
        events = []
        real = weights._hash_file

        def respond(request, timeout):
            events.append("connect")
            resumed = "Range" in request.headers and not restart
            body = io.BytesIO(b"123" if resumed else b"abc123")
            body.status = 206 if resumed else 200
            body.headers = {"Content-Range": "bytes 3-5/6"}
            return body

        network.side_effect = respond
        self.path.parent.mkdir()
        for restart in (False, True):
            events.clear()
            self.path.with_suffix(".safetensors.part").write_bytes(b"abc")
            with (
                self.subTest(restart=restart),
                patch.object(weights, "_hash_file", lambda *args: (events.append("hash"), real(*args))),
            ):
                weights.resolve(["test"], self.roots, True)
                self.assertEqual(events, ["hash", "connect"])
                self.assertEqual(self.path.read_bytes(), b"abc123")
            self.path.unlink()

    @patch.object(weights, "urlopen")
    def test_retries_hash_an_existing_partial_file_once(self, network):
        def drop_after_one_byte(request, timeout):
            start = int(request.headers["Range"][6:-1])
            body = io.BytesIO(b"abc123"[start : start + 1])
            body.status = 206
            body.headers = {"Content-Range": f"bytes {start}-5/6"}
            return body

        calls = []

        def respond(request, timeout):
            calls.append(request.headers["Range"])
            if len(calls) == 1:
                raise URLError("offline")
            return drop_after_one_byte(request, timeout)

        network.side_effect = respond
        self.path.parent.mkdir()
        self.path.with_suffix(".safetensors.part").write_bytes(b"abc")
        with (
            patch.object(weights, "RETRY_DELAYS", (0, 0)),
            patch.object(weights, "_hash_file", wraps=weights._hash_file) as read,
        ):
            weights.resolve(["test"], self.roots, True)
        self.assertEqual(calls, ["bytes=3-", "bytes=3-", "bytes=4-", "bytes=5-"])
        read.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"abc123")

    def test_cut_off_curve_table_is_retried(self):
        with (
            patch.object(weights, "urlopen") as network,
            patch.object(weights, "RETRY_DELAYS", (0, 0)),
            self.assertRaises(weights.IncompleteDownload),
        ):
            network.return_value.__enter__.return_value = SimpleNamespace(status=206, read=lambda _: b"ab")
            weights.resolve(["curve"], self.roots, True)
        self.assertEqual(network.call_count, 3)

    @patch.object(weights, "urlopen", side_effect=URLError("offline"))
    def test_cancel_during_a_retry_pause(self, network):
        class Cancel(BaseException):
            pass

        with self.assertRaises(Cancel):
            weights.resolve(["test"], self.roots, True, Mock(side_effect=Cancel), Mock())
        network.assert_called_once()

    @patch.object(weights, "urlopen")
    def test_progress_covers_every_file_and_never_goes_back(self, network):
        response = Mock(status=200)
        response.__enter__ = lambda r: r
        response.__exit__ = lambda *_: None
        response.read = Mock(side_effect=[b"abc", b"123", b""] * 2)
        network.return_value = response
        second = replace(weights.ASSETS["test"], path="second.safetensors")
        with patch.dict(weights.ASSETS, second=second):
            for action, expected in (("download missing", [3, 6, 9, 12]), ("verify", [6, 12])):
                seen = []
                weights.setup(["test", "second"], self.roots, action, progress=lambda *v, s=seen: s.append(v))
                self.assertEqual(seen, [(n, 12) for n in expected])

    @patch.object(weights, "urlopen")
    def test_oversized_download_stops_and_is_removed(self, network):
        partial = self.path.with_suffix(".safetensors.part")
        self.path.parent.mkdir()
        for start in (b"", b"abc"):
            with self.subTest(resumed=bool(start)):
                partial.write_bytes(start)
                response = Mock(status=206 if start else 200, headers={"Content-Range": "bytes 3-5/6"})
                response.__enter__ = lambda r: r
                response.__exit__ = lambda *_: None
                response.read = Mock(side_effect=[b"xxxx"] * 20 + [b""])
                network.return_value = response
                with self.assertRaisesRegex(ValueError, "larger than expected"):
                    weights.resolve(["test"], self.roots, True)
                self.assertLessEqual(response.read.call_count, 2)
                self.assertFalse(partial.exists())
                self.assertFalse(self.path.exists())

    def test_full_install_shares_files(self):
        both = weights.model_keys("both", "nvfp4")
        self.assertEqual(len(both), len(set(both)))
        self.assertEqual(
            set(both), set(weights.model_keys("standard", "nvfp4") + weights.model_keys("ic", "nvfp4"))
        )
        self.assertEqual(len(both), 11)
        self.assertEqual(round(sum(weights.ASSETS[k].size for k in both) / 1e9, 2), 78.09)
        ic = weights.model_keys("ic", "int8", True, upscale=False, sharp=0)
        self.assertEqual(set(ic), {"ref2va", "int8", "ic", "hyperflow", "silence", "video_vae", "fast_vae"})

    @patch.object(weights, "urlopen")
    def test_setup_checks_without_writes_and_downloads_only_when_requested(self, network):
        report = weights.setup(["test"], self.roots)
        self.assertIn("1 file missing", report)
        self.assertFalse(self.path.parent.exists())
        network.assert_not_called()
        response = io.BytesIO(b"abc123")
        response.status = 200
        network.return_value = response
        events = []
        report = weights.setup(["test"], self.roots, "download missing", notify=events.append)
        self.assertIn("Downloaded and verified", report)
        self.assertIn("1/1", events[0])
        self.assertIn("Verified", weights.setup(["test"], self.roots, "verify"))
        self.assertIn("All required", weights.setup(["test"], self.roots, "download missing"))
        network.assert_called_once()

    @patch.object(weights, "urlopen")
    def test_verification_never_replaces_bad_files(self, network):
        self.path.parent.mkdir()
        self.path.write_bytes(b"broken")
        self.assertIn("SHA-256 mismatch", weights.setup(["test"], self.roots, "verify"))
        self.path.write_bytes(b"abc")
        self.assertIn("Unexpected size", weights.setup(["test"], self.roots, "download missing"))
        self.assertEqual(self.path.read_bytes(), b"abc")
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_completed_partial_needs_no_network_or_extra_space(self, network):
        self.path.parent.mkdir()
        partial = self.path.with_suffix(".safetensors.part")
        partial.write_bytes(b"abc123")
        with patch.object(weights, "disk_space", return_value=(1, 0)):
            weights.setup(["test"], self.roots, "download missing")
        self.assertEqual(self.path.read_bytes(), b"abc123")
        self.assertFalse(partial.exists())
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_space_is_checked_per_drive_before_download(self, network):
        roots = {"diffusion_models": [self.path.parent / "bases"], "vae": [self.path.parent / "vae"]}
        keys = ["fl2va", "video_vae"]
        with patch.object(weights, "disk_space", return_value=(1, 22_000_000_000)):
            self.assertIn("Need 26.18 GB", weights.setup(keys, roots))
            with self.assertRaisesRegex(OSError, "Need 26.18 GB"):
                weights.setup(keys, roots, "download missing")
        with patch.object(weights, "disk_space", side_effect=[(1, 22_000_000_000), (2, 6_000_000_000)]):
            self.assertNotIn("Check failed", weights.setup(keys, roots))
        network.assert_not_called()

    def test_download_budget_reserves_temporary_space_only_on_the_same_drive(self):
        missing = {"test": self.path}
        self.path.parent.mkdir()
        self.path.with_suffix(".safetensors.part").write_bytes(b"abc")
        reserve = (self.path.parent / "tmp", 8)
        with patch.object(weights, "disk_space", return_value=(1, 10)):
            self.assertTrue(weights.space_errors(missing, reserve))
        with patch.object(weights, "disk_space", return_value=(1, 11)):
            self.assertFalse(weights.space_errors(missing, reserve))
        with patch.object(weights, "disk_space", side_effect=[(1, 8), (2, 3)]):
            self.assertFalse(weights.space_errors(missing, reserve))

    def test_nested_model_in_shared_root(self):
        root = self.roots["loras"][0]
        path = root / "shared" / "h3" / weights.ASSETS["ref2va"].name
        path.parent.mkdir(parents=True)
        path.touch()
        roots = {"diffusion_models": [root / "local", root / "shared"]}
        found, missing = weights.locate(["ref2va"], roots, lambda _: [str(path.relative_to(root / "shared"))])
        self.assertEqual(found, {"ref2va": path})
        self.assertFalse(missing)

    def test_upscaler_preserves_subfolder_when_loading(self):
        root = self.roots["loras"][0]
        path = root / "shared" / "H3" / weights.ASSETS["upscaler"].name
        folders = SimpleNamespace(get_folder_paths=lambda _: [str(root / "local"), str(root / "shared")])
        loader = Mock()
        loader.execute.return_value = ("model",)
        nodes = SimpleNamespace(LatentUpscaleModelLoader=loader)
        with patch.dict(sys.modules, {"folder_paths": folders, "comfy_extras.nodes_hunyuan": nodes}):
            self.assertEqual(pipeline.load_upscaler(path), "model")
        loader.execute.assert_called_once_with(str(Path("H3") / path.name))

    @patch.object(weights, "urlopen")
    def test_truncated_alternate_is_rejected_before_downloading(self, network):
        path = self.roots["loras"][0] / "open_h3_regenerate_2k_ic_lora.safetensors"
        path.write_bytes(b"partial")
        report = weights.setup(["ic", "silence"], self.roots, "download missing")
        self.assertIn("incomplete alternate file", report)
        self.assertEqual(path.read_bytes(), b"partial")
        network.assert_not_called()

    def test_alternate_length_check_preserves_complete_safetensors(self):
        import torch
        from safetensors.torch import save_file

        path = self.roots["loras"][0] / "open_h3_regenerate_2k_ic_lora.safetensors"
        save_file({"layer": torch.ones(4)}, path, metadata={"variant": "FP32"})
        self.assertIn("Alternate file, unverified", weights.setup(["ic"], self.roots, "verify"))
        self.assertEqual(weights.resolve(["ic"], self.roots)["ic"], path)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete alternate file"):
            weights.resolve(["ic"], self.roots)


class OfflineInstaller(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        data = b"abc123"
        assets = {}
        self.paths = {}
        for key in weights.model_keys("standard", "nvfp4"):
            asset = replace(weights.ASSETS[key], size=len(data), sha256=hashlib.sha256(data).hexdigest())
            assets[key] = asset
            path = self.root / asset.category / "shared" / "H3" / asset.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.paths[key] = path
        mock = patch.dict(weights.ASSETS, assets)
        mock.start()
        self.addCleanup(mock.stop)

    def cli(self, *flags):
        output = io.StringIO()
        with redirect_stdout(output):
            status = weights.main(["standard", "--include-base", "--models", str(self.root), *flags])
        return status, output.getvalue()

    @patch.object(weights, "urlopen")
    def test_node_download_and_cli_agree_on_comfyui_folders(self, network):
        self.paths["fl2va"].unlink()
        response = io.BytesIO(b"abc123")
        response.status = 200
        network.return_value = response
        roots = {"diffusion_models": [self.root / "unet", self.root / "diffusion_models"]}
        weights.setup(["fl2va"], roots, "download missing")
        preferred = self.root / "diffusion_models" / weights.ASSETS["fl2va"].name
        self.assertTrue(preferred.is_file())
        self.assertEqual(self.cli("--verify")[0], 0)
        for source, alias in [(preferred, "unet"), (self.paths["nvfp4"], "clip")]:
            target = self.root / alias / "shared" / source.name
            target.parent.mkdir(parents=True)
            source.rename(target)
        self.assertEqual(self.cli("--verify")[0], 0)
        self.assertEqual(self.cli()[0], 0)
        network.assert_called_once()

    def test_custom_download_root_has_priority(self):
        dirs = [self.root / "custom", self.root / "unet", self.root / "diffusion_models"]
        _, missing = weights.locate(["ref2va"], {"diffusion_models": dirs})
        self.assertEqual(missing["ref2va"].parent, dirs[0])

    def test_link_loops_and_long_paths_in_comfyui_listing_fall_back_to_local_scan(self):
        root = self.root / "diffusion_models"
        (root / "partial.part").touch()
        folders = SimpleNamespace(
            get_filename_list=Mock(),
            folder_names_and_paths={"diffusion_models": ([str(root)], {".safetensors"})},
            filter_files_extensions=lambda files, allowed: [f for f in files if Path(f).suffix in allowed],
        )
        with patch.dict(sys.modules, {"folder_paths": folders}):
            for code, windows in ((errno.ELOOP, None), (errno.ENAMETOOLONG, None), (22, 1921), (2, 206)):
                with self.subTest(errno=code, winerror=windows):
                    error = OSError(code, "model path error")
                    error.winerror = windows
                    folders.get_filename_list.side_effect = error
                    self.assertEqual(
                        weights.model_filenames("diffusion_models"),
                        [str(self.paths["fl2va"].relative_to(root))],
                    )
            folders.get_filename_list.side_effect = PermissionError("denied")
            with self.assertRaises(PermissionError):
                weights.model_filenames("diffusion_models")

    @patch.object(weights, "urlopen")
    def test_shared_library_and_link_cycle(self, network):
        library = self.root / "library"
        root = self.root / "loras"
        (root / "shared").rename(library)
        try:
            (root / "shared").symlink_to(library, target_is_directory=True)
            (library / "again").symlink_to(root, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory symlinks unavailable: {exc}")
        keys = [k for k in self.paths if weights.ASSETS[k].category == "loras"]
        filenames = [self.paths[k].relative_to(root) for k in keys]
        self.assertCountEqual(weights._local_files(root), filenames)
        roots = {"loras": [root]}
        expected = {k: self.paths[k] for k in keys}
        # ComfyUI's recursive listing can include a lexically earlier loop.
        repeated = [Path("shared/again") / name for name in filenames]
        listed = [*repeated, *filenames]
        self.assertEqual(weights.resolve(keys, roots, True, filenames=lambda _: listed), expected)
        self.assertEqual(weights.resolve(keys, roots, True), expected)
        self.assertEqual(self.cli("--verify")[0], 0)
        self.assertEqual(self.cli()[0], 0)
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_installed_subfolders_are_reused_in_all_modes(self, network):
        for flags in [("--check",), ("--verify",), ()]:
            status, report = self.cli(*flags)
            self.assertEqual(status, 0, report)
            for path in self.paths.values():
                self.assertIn(str(path), report)
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_truncated_file_blocks_other_downloads_and_returns_failure(self, network):
        self.paths["fl2va"].write_bytes(b"abc")
        self.paths["video_vae"].unlink()
        for flags in [("--check",), ("--verify",), ()]:
            status, report = self.cli(*flags)
            self.assertEqual(status, 1)
            self.assertIn("Unexpected size", report)
        self.assertEqual(self.paths["fl2va"].read_bytes(), b"abc")
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_missing_and_corrupt_files_return_failure_offline(self, network):
        self.paths["fl2va"].write_bytes(b"broken")
        status, report = self.cli("--verify")
        self.assertEqual(status, 1)
        self.assertIn("SHA-256 mismatch", report)
        self.paths["fl2va"].unlink()
        self.assertEqual(self.cli("--check")[0], 1)
        network.assert_not_called()

    @patch.object(weights, "urlopen")
    def test_only_missing_file_is_downloaded(self, network):
        self.paths["fl2va"].unlink()
        response = io.BytesIO(b"abc123")
        response.status = 200
        network.return_value = response
        status, report = self.cli()
        self.assertEqual(status, 0, report)
        self.assertEqual(self.cli("--verify")[0], 0)
        network.assert_called_once()
