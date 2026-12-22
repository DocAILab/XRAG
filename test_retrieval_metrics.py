import unittest

from xrag.eval.evaluate_TRT import MAP, evaluating_TRT


class RetrievalMetricsTest(unittest.TestCase):
    def test_gold_order_does_not_affect_average_precision(self):
        self.assertEqual(MAP([2, 1], [1, 2]), 1.0)
        self.assertEqual(MAP([2, 1], [2, 1]), 1.0)
        self.assertEqual(MAP([3, 2], [1, 2]), 0.25)

    def test_each_document_earns_credit_once(self):
        self.assertAlmostEqual(MAP([2, 2, 1], [2, 1, 1]), (1 + 2 / 3) / 2)

    def test_no_relevant_documents(self):
        self.assertEqual(MAP([], [1]), 0.0)
        self.assertEqual(MAP([1], []), 0.0)

    def test_exact_match_preserves_retrieval_order(self):
        retrieved = [3, 1]
        expected = [2, 1]
        scores = evaluating_TRT(retrieved, expected).results
        self.assertEqual(retrieved, [3, 1])
        self.assertEqual(expected, [2, 1])
        self.assertEqual(scores["mrr"], 0.5)
        self.assertEqual(scores["MAP"], 0.25)

    def test_hit_cutoffs_apply_to_retrieved_documents(self):
        self.assertEqual(evaluating_TRT([2, 1], [1]).results["hit1"], 0.0)
        self.assertEqual(evaluating_TRT([2], [1, 2]).results["hit1"], 1.0)
        scores = evaluating_TRT(list(range(11)), [10]).results
        self.assertEqual(scores["hit10"], 0.0)
