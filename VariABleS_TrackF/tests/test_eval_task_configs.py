import unittest
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "src" / "eval_tasks"


def load_yaml_with_function_tags(path: Path):
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("!function", lambda loader, node: loader.construct_scalar(node))
    return yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)


class TestLocalTaskConfigs(unittest.TestCase):
    def test_selected_italian_itabench_tasks_have_relative_includes_and_functions(self):
        paths = [
            TASKS / "ita_bench/hellaswag/it-x/hellaswag_it-it.yaml",
            TASKS / "ita_bench/piqa/it-x/piqa_it-it.yaml",
        ]
        for path in paths:
            with self.subTest(path=path):
                config = load_yaml_with_function_tags(path)
                self.assertTrue((path.parent / config["include"]).is_file())
                self.assertIn("process_docs", config)
                self.assertIn("utils.process_docs_", config["process_docs"])

    def test_ita_bench_license_notice_is_present(self):
        self.assertTrue((TASKS / "ita_bench/LICENSE").is_file())
        self.assertTrue((TASKS / "ita_bench/NOTICE.md").is_file())


if __name__ == "__main__":
    unittest.main()
