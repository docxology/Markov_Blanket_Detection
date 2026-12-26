"""Repository-standard sanity tests for Markov_Blanket_Detection."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RepositoryStandardTests(unittest.TestCase):
    def test_required_docs_exist(self) -> None:
        for rel in (
            "docs/README.md",
            "docs/repository-standard.md",
            "docs/documentation-index.md",
            "docs/verification.md",
            "docs/manuscript/config.yaml",
            "docs/manuscript/references.bib",
            "docs/api/README.md",
            "LICENSE",
            "pyproject.toml",
        ):
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_manuscript_sections_exist(self) -> None:
        self.assertIn("files:", (ROOT / "docs" / "manuscript" / "config.yaml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
