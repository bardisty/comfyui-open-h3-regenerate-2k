"""Exercise the release decision without publishing or contacting the registry."""

import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name, "outputs")
        env = {
            "BEFORE": "",
            "RUNNER_TEMP": temp.name,
            "GITHUB_REPOSITORY": "bardisty/comfyui-open-h3-regenerate-2k",
            "GITHUB_OUTPUT": str(self.output),
        }
        context = patch.dict(os.environ, env)
        context.start()
        self.addCleanup(context.stop)

    def test_only_current_section_goes_to_github(self):
        text = "# Changes\n\n## 0.2.0\n\nShort\nsummary.\n\n### New\n\n- Feature\n\n## 0.1.0\n\nOlder."
        summary, body = release.notes("0.2.0", text)
        self.assertEqual(summary, "Short summary.")
        self.assertIn("- Feature", body)
        self.assertNotIn("Older", body)

    def test_invalid_notes_fail_before_upload(self):
        for text in (
            "## 0.2.0\n\nOther",
            "## 0.1.0\n\n",
            "## 0.1.0\n\n### Notes",
            "## 0.1.0\n\n" + "a" * 501,
            "## 0.1.0\n\nFirst\n\n## 0.1.0\n\nDuplicate",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                release.notes("0.1.0", text)

    @patch("release.published")
    def test_pull_requests_and_manual_runs_cannot_publish(self, published):
        release.main()
        published.assert_not_called()
        self.assertFalse(self.output.exists())

    @patch("release.published")
    def test_existing_section_cannot_publish_again(self, published):
        os.environ["BEFORE"] = "a" * 40
        previous = Path("CHANGELOG.md").read_text(encoding="utf-8") + "\nOld wording."
        with patch("release.read_previous", return_value=previous):
            release.main()
        published.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_first_release_and_retry(self):
        os.environ["BEFORE"] = "a" * 40
        for exists in (False, True):
            with (
                patch("release.read_previous", return_value=""),
                patch("release.published", return_value=exists),
            ):
                release.main()
            lines = self.output.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("tag=v"))
            self.assertIn("releases/tag/v", lines[1])
            self.assertIn("publish=false" if exists else "publish=true", lines)
            self.output.unlink()

    def test_only_a_registry_404_means_missing(self):
        for code in (403, 404, 429, 500):
            error = urllib.error.HTTPError("https://api.comfy.org", code, "error", {}, None)
            with patch("urllib.request.urlopen", side_effect=error):
                if code == 404:
                    self.assertFalse(release.published("example", "0.1.0"))
                else:
                    with self.assertRaises(urllib.error.HTTPError):
                        release.published("example", "0.1.0")
