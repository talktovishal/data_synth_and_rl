from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


class TutorialLinkTests(unittest.TestCase):
    def test_local_markdown_links_exist(self):
        missing = []
        markdown_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "repro" / "README.md",
            *sorted((REPO_ROOT / "tutorial").rglob("*.md")),
        ]
        for markdown in markdown_files:
            text = markdown.read_text(encoding="utf-8")
            for raw_target in LINK_RE.findall(text):
                target = raw_target.strip().strip("<>")
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue
                resolved = (markdown.parent / path_part).resolve()
                if not resolved.exists():
                    missing.append(f"{markdown.relative_to(REPO_ROOT)} -> {target}")
        self.assertEqual(missing, [], "Missing local links:\n" + "\n".join(missing))


if __name__ == "__main__":
    unittest.main()
