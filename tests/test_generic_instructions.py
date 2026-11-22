"""AGENT.md, the skills and the critic must stay generic: no dataset names,
data file names, source column names, encoder names, label values or gene
names (P2 lesson: dataset details leaked into the agent's instructions).

Run from the repo root:  venv/bin/python -m unittest discover -s tests -v
"""
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from tools.cell_cycle import G2M_GENES, S_GENES  # noqa: E402

INSTRUCTION_FILES = [REPO / "AGENT.md", *sorted((REPO / ".claude" / "skills").glob("*/SKILL.md")),
                     *sorted((REPO / ".claude" / "agents").glob("*.md"))]


# column names that are also ordinary vocabulary for any dataset
GENERIC_WORDS = {"image", "caption", "text", "perturbation", "label", "condition", "batch", "split"}


def forbidden_terms():
    terms = set()
    for d in (REPO / "data").iterdir():
        if not d.is_dir():
            continue
        terms.add(d.name)
        desc = d / "DATA_DESCRIPTION.md"
        if desc.exists():
            text = desc.read_text()
            terms |= set(re.findall(r"^- file:\s*([^\s|]+)", text, flags=re.M))
            terms |= set(re.findall(r"column=([A-Za-z0-9_.]+)", text)) - GENERIC_WORDS
    terms |= {"ROCO", "Papalexi", "ECCITE", "THP-1", "Multiome", "BiomedCLIP", "biomedclip", "dinov2", "PubMed",
              "PDL1", "PD-L1", "IFNG", "radiograph", "X-ray", "CT", "MRI", "ultrasound", "chest", "monocyte"}
    terms |= set(S_GENES) | set(G2M_GENES)
    return {t for t in terms if len(t) >= 2}


class TestGenericInstructions(unittest.TestCase):
    def test_instruction_files_exist(self):
        self.assertTrue((REPO / "AGENT.md").exists())
        self.assertGreaterEqual(len(INSTRUCTION_FILES), 6)

    def test_no_dataset_specific_terms(self):
        terms = forbidden_terms()
        hits = []
        for f in INSTRUCTION_FILES:
            text = f.read_text()
            for t in terms:
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", text):
                    hits.append(f"{f.relative_to(REPO)}: {t}")
        self.assertEqual(hits, [], "dataset-specific terms in agent instructions")


if __name__ == "__main__":
    unittest.main()
