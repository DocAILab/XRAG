from unittest import TestCase
from unittest.mock import patch

from xrag.data import qa_loader


def split(prefix, answers):
    titles = [f"{prefix}-{n}" for n in range(len(answers))]
    return {
        "id": titles,
        "question": [f"Q {t}" for t in titles],
        "answer": answers,
        "pre_text": [[t] for t in titles],
        "post_text": [[] for _ in titles],
        "table": [[] for _ in titles],
    }


class FinQATest(TestCase):
    def load(self, experiment, limit=2, answers=("", "e", "f", "g")):
        data = {
            "train": split("train", ["a", "b", "c"]),
            "validation": split("dev", ["", "d"]),
            "test": split("test", list(answers)),
        }
        with (
            patch.object(qa_loader, "load_dataset", return_value=data),
            patch.object(qa_loader, "experiment_1", experiment),
            patch.object(qa_loader, "test_all_number_documents", limit),
            patch.object(qa_loader.cfg, "experiment_1", experiment),
            patch.object(qa_loader.cfg, "test_all_number_documents", limit),
        ):
            return qa_loader.get_qa_dataset("finqa")

    def test_experiment_limits_each_split_after_filtering(self):
        result = self.load(True)
        self.assertEqual(result["train_data"]["expected_answer"], ("a", "b"))
        self.assertEqual(result["valid_data"]["expected_answer"], ("d",))
        test = result["test_data"]
        self.assertEqual(test["question"], ("Q test-1", "Q test-2"))
        self.assertEqual(test["expected_answer"], ("e", "f"))
        self.assertEqual(test["golden_context_ids"], ([6], [7]))
        self.assertEqual(test["golden_context"], (["test-1"], ["test-2"]))

    def test_limited_index_contains_test_evidence(self):
        result = self.load(True)
        indexed = {doc.metadata["id"]: doc.text for doc in result["documents"]}
        self.assertEqual(indexed, {6: "test-1", 7: "test-2"})

    def test_remaining_slots_retain_original_order(self):
        result = self.load(True, answers=("", "e"))
        self.assertEqual([doc.metadata["id"] for doc in result["documents"]], [6, 0])

    def test_no_answered_test_questions(self):
        result = self.load(True, answers=("",))
        self.assertEqual(result["test_data"]["question"], ())
        self.assertEqual([doc.metadata["id"] for doc in result["documents"]], [0, 1])

    def test_full_dataset_retains_document_order(self):
        result = self.load(False)
        self.assertEqual(result["test_data"]["expected_answer"], ("e", "f", "g"))
        self.assertEqual(
            [doc.metadata["title"] for doc in result["documents"]], result["titles"]
        )
