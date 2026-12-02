import ast
import json
import re
import unittest
from pathlib import Path


class DataProfilingNotebookTests(unittest.TestCase):
    def test_colab_notebook_has_expected_reuters_profiling_steps(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "01_data_profiling.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        source = "\n".join("".join(cell["source"]) for cell in code_cells)
        for required in (
            'nltk.download("reuters", quiet=False)',
            "reuters.fileids()",
            "sorted(set(reuters.categories(file_id)))",
            "7_769",
            "3_019",
            "label_support",
            "parent_labels",
        ):
            with self.subTest(required=required):
                self.assertIn(required, source)
        for index, cell in enumerate(code_cells):
            code = "\n".join(
                line for line in "".join(cell["source"]).splitlines()
                if not line.lstrip().startswith(("%", "!"))
            )
            if code.strip():
                compile(code, f"notebook-code-cell-{index}", "exec")

    def test_embedded_taxonomy_matches_repository_config(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks" / "01_data_profiling.ipynb").read_text(encoding="utf-8"))
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        prefix = "taxonomy_config = json.loads(r'''"
        suffix = "''')"
        match = re.search(re.escape(prefix) + r"(.*?)" + re.escape(suffix), source, re.DOTALL)
        self.assertIsNotNone(match)
        embedded = json.loads(match.group(1))
        configured = json.loads((root / "config" / "taxonomy.json").read_text(encoding="utf-8"))
        self.assertEqual(embedded, configured)
        baseline = json.loads((root / "notebooks" / "02_baseline_training.ipynb").read_text(encoding="utf-8"))
        baseline_source = "\n".join("".join(cell["source"]) for cell in baseline["cells"])
        baseline_match = re.search(r"taxonomy_config = json.loads\((.*?)\)", baseline_source, re.DOTALL)
        self.assertIsNotNone(baseline_match)
        baseline_embedded = json.loads(ast.literal_eval(baseline_match.group(1)))
        self.assertEqual(baseline_embedded, configured)

    def test_colab_baseline_notebook_has_leakage_safe_multilabel_training(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_baseline_training.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        source = "\n".join("".join(cell["source"]) for cell in code_cells)
        for required in (
            "OneVsRestClassifier",
            "LogisticRegression",
            "split_training_groups",
            "validation",
            "support_aware_thresholds",
            "official_test",
            "macro_f1",
            "parent_f1",
        ):
            with self.subTest(required=required):
                self.assertIn(required, source)
        for index, cell in enumerate(code_cells):
            code = "\n".join(
                line for line in "".join(cell["source"]).splitlines()
                if not line.lstrip().startswith(("%", "!"))
            )
            if code.strip():
                compile(code, f"notebook-code-cell-{index}", "exec")

    def test_colab_transformer_notebook_runs_project_training_pipeline(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "03_bert_colab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        source = "\n".join("".join(cell["source"]) for cell in code_cells)
        for required in (
            'nltk.download("reuters", quiet=False)',
            "ZipFile",
            "torch.cuda.is_available()",
            "train-bert",
            "google-bert/bert-base-uncased",
            "--split",
            "test",
            "ood-evaluate",
        ):
            with self.subTest(required=required):
                self.assertIn(required, source)
        for index, cell in enumerate(code_cells):
            code = "\n".join(
                line for line in "".join(cell["source"]).splitlines()
                if not line.lstrip().startswith(("%", "!"))
            )
            if code.strip():
                compile(code, f"notebook-code-cell-{index}", "exec")


if __name__ == "__main__":
    unittest.main()
