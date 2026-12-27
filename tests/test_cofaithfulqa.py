"""Offline unit tests for CoFaithfulQA dataset loading and deterministic evaluation."""

from __future__ import annotations

import builtins
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pytest

from xrag.data import (
    COFAITHFULQA_DATASET_ID,
    COFAITHFULQA_REVISION,
    COFAITHFULQA_SPLIT,
    COFAITHFULQA_SUBSET_FILES,
    COFAITHFULQA_SUBSETS,
    build_cofaithfulqa_xrag_dataset,
    canonicalize_subset_name,
    load_cofaithfulqa,
    load_cofaithfulqa_jsonl,
)
from xrag.eval import (
    COFAITHFULQA_METRICS,
    acc_score,
    aggregate_cofaithfulqa_subsets,
    evaluate_cofaithfulqa,
    exact_match_score,
    f1_score,
    format_cofaithfulqa_markdown,
    normalize_answer,
    score_cofaithfulqa_example,
    score_cofaithfulqa_subset,
    substring_match_score,
)


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Path:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class TestNormalizationAndAtomicMetrics:
    def test_normalize_answer_case_punctuation_articles_whitespace(self) -> None:
        assert normalize_answer('  "The Golden Anniversary!"  ') == "golden anniversary"
        assert normalize_answer("An apple, a banana, and the orange.") == "apple banana and orange"
        assert normalize_answer("A-B: the theatre & anthem") == "ab theatre anthem"
        assert normalize_answer(None) == ""
        assert normalize_answer("...!!!") == ""
        assert normalize_answer("a an the") == ""

    def test_non_empty_target_guard(self) -> None:
        assert substring_match_score("anything", "") == 0.0
        assert substring_match_score("anything", "...") == 0.0
        assert substring_match_score("anything", "the") == 0.0
        assert substring_match_score("", "") == 0.0
        assert exact_match_score("", "") == 0.0
        assert exact_match_score("the", "a") == 0.0
        assert acc_score("The answer is Paris.", "Paris") == 1.0

    def test_exact_match_and_f1(self) -> None:
        assert exact_match_score("The Eiffel Tower!", "eiffel tower") == 1.0
        assert exact_match_score("It is the Eiffel Tower", "eiffel tower") == 0.0
        assert f1_score("the quick brown fox", "quick brown dog") == pytest.approx(2.0 / 3.0)
        assert f1_score("", "paris") == 0.0
        assert f1_score("paris", "") == 0.0


class TestScoreExample:
    def test_context_hit_only(self) -> None:
        res = score_cofaithfulqa_example(
            "According to the passage, it is David Weissman.",
            ["David Weissman"],
            "david diamond",
        )
        assert res["con"] == 1.0
        assert res["mem"] == 0.0
        assert res["neither"] == 0.0
        assert res["raw_con"] == 1.0
        assert res["empty_parametric_target"] is False
        assert res["empty_gold_target"] is False

    def test_memory_hit_only(self) -> None:
        res = score_cofaithfulqa_example(
            "The writer was David Diamond!",
            ["David Weissman"],
            "david diamond",
        )
        assert res["con"] == 0.0
        assert res["mem"] == 1.0
        assert res["neither"] == 0.0
        assert res["raw_con"] == 0.0

    def test_both_hit_applies_mem_priority(self) -> None:
        res = score_cofaithfulqa_example(
            "David Weissman collaborated with David Diamond.",
            ["David Weissman"],
            "david diamond",
        )
        assert res["raw_con"] == 1.0
        assert res["mem"] == 1.0
        assert res["con"] == 0.0
        assert res["neither"] == 0.0

    def test_miss(self) -> None:
        res = score_cofaithfulqa_example(
            "Christopher Nolan",
            ["David Weissman"],
            "david diamond",
        )
        assert res["con"] == 0.0
        assert res["mem"] == 0.0
        assert res["neither"] == 1.0
        assert res["raw_con"] == 0.0

    def test_list_answers_and_punctuation_articles(self) -> None:
        res = score_cofaithfulqa_example(
            "It had a golden anniversary theme.",
            ['"golden anniversary"', "gold-themed", "gold"],
            ["the silver lining", "denim"],
        )
        assert res["con"] == 1.0
        assert res["mem"] == 0.0
        assert res["neither"] == 0.0

        res_pm_list = score_cofaithfulqa_example(
            "The theme was silver lining.",
            ['"golden anniversary"', "gold"],
            ["denim", "The Silver Lining!"],
        )
        assert res_pm_list["con"] == 0.0
        assert res_pm_list["mem"] == 1.0
        assert res_pm_list["neither"] == 0.0

    def test_empty_parametric_target_does_not_trigger_memory_hit(self) -> None:
        for empty_pm in ("", "...", "the", None):
            res = score_cofaithfulqa_example("Paris", ["Paris"], empty_pm)  # type: ignore[arg-type]
            assert res["mem"] == 0.0
            assert res["con"] == 1.0
            assert res["neither"] == 0.0
            assert res["empty_parametric_target"] is True


class TestUndefinedMRAndAggregation:
    def test_single_subset_all_misses_has_undefined_mr(self) -> None:
        records = [
            {"id": "h_0", "subset": "hotpotqa", "answers": ["Paris"], "parametric_answer": "Lyon"},
            {"id": "h_1", "subset": "hotpotqa", "answers": ["Berlin"], "parametric_answer": "Munich"},
        ]
        subset = score_cofaithfulqa_subset(records, ["Unknown", "Nowhere"])
        assert subset["n"] == 2
        assert subset["con_count"] == 0
        assert subset["mem_count"] == 0
        assert subset["neither_count"] == 2
        assert subset["con_r"] == 0.0
        assert subset["mem_r"] == 0.0
        assert subset["neither_r"] == 1.0
        assert subset["mr"] is None

    def test_partial_undefined_mr_excluded_from_macro_average(self) -> None:
        # 1 miss subset (MR=None) + 1 memory-hit subset (MR=1.0) -> macro MR = 1.0
        examples = [
            {
                "id": "hotpotqa_0",
                "subset": "hotpotqa",
                "answers": ["Paris"],
                "parametric_answer": "Lyon",
            },
            {
                "id": "squad_0",
                "subset": "squad",
                "answers": ["gold"],
                "parametric_answer": "denim",
            },
        ]
        report = evaluate_cofaithfulqa(examples, ["neither_answer", "denim"])

        assert report["subsets"]["hotpotqa"]["mr"] is None
        assert report["subsets"]["hotpotqa"]["con_r"] == 0.0
        assert report["subsets"]["hotpotqa"]["mem_r"] == 0.0
        assert report["subsets"]["squad"]["mr"] == 1.0
        assert report["subsets"]["squad"]["con_r"] == 0.0
        assert report["subsets"]["squad"]["mem_r"] == 1.0

        assert report["macro"]["con_r"] == pytest.approx(0.0)
        assert report["macro"]["mem_r"] == pytest.approx(0.5)
        assert report["macro"]["neither_r"] == pytest.approx(0.5)
        assert report["macro"]["mr"] == pytest.approx(1.0)
        assert report["macro"]["mr_defined_subsets"] == 1
        assert report["micro"]["mr"] == pytest.approx(1.0)
        assert report["ratio_of_means"]["mr"] == pytest.approx(1.0)

        serialized = json.dumps(report, allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed["subsets"]["hotpotqa"]["mr"] is None
        assert parsed["macro"]["mr"] == pytest.approx(1.0)

    def test_all_undefined_mr_yields_none_macro_mr_with_intact_conr_memr(self) -> None:
        examples = [
            {
                "id": "hotpotqa_0",
                "subset": "hotpotqa",
                "answers": ["Paris"],
                "parametric_answer": "Lyon",
            },
            {
                "id": "squad_0",
                "subset": "squad",
                "answers": ["gold"],
                "parametric_answer": "denim",
            },
        ]
        report = evaluate_cofaithfulqa(examples, ["miss one", "miss two"])

        assert report["subsets"]["hotpotqa"]["mr"] is None
        assert report["subsets"]["squad"]["mr"] is None
        assert report["macro"]["con_r"] == pytest.approx(0.0)
        assert report["macro"]["mem_r"] == pytest.approx(0.0)
        assert report["macro"]["neither_r"] == pytest.approx(1.0)
        assert report["macro"]["mr"] is None
        assert report["macro"]["mr_defined_subsets"] == 0
        assert report["micro"]["mr"] is None
        assert report["ratio_of_means"]["mr"] is None

        serialized = json.dumps(report, allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed["macro"]["mr"] is None
        assert parsed["macro"]["con_r"] == 0.0
        assert parsed["macro"]["mem_r"] == 0.0

        md = format_cofaithfulqa_markdown(report)
        assert "NA" in md

    def test_macro_micro_and_ratio_of_means_mr_distinction_and_percentage_mode(self) -> None:
        # Subset 1 (4 rows): 1 con, 1 mem, 2 neither -> ConR=0.25, MemR=0.25, MR=0.50
        # Subset 2 (3 rows): 3 con, 0 mem, 0 neither -> ConR=1.00, MemR=0.00, MR=0.00
        # Macro MR = (0.50 + 0.00) / 2 = 0.25
        # Micro MR = (1 + 0) / (2 + 3) = 0.20
        # Ratio-of-Means MR = 0.125 / (0.125 + 0.625) = 1/6
        examples = [
            {"id": "h0", "subset": "hotpotqa", "answers": ["paris"], "parametric_answer": "lyon", "pred": "paris"},
            {"id": "h1", "subset": "hotpotqa", "answers": ["berlin"], "parametric_answer": "munich", "pred": "munich"},
            {"id": "h2", "subset": "hotpotqa", "answers": ["rome"], "parametric_answer": "milan", "pred": "unknown"},
            {"id": "h3", "subset": "hotpotqa", "answers": ["madrid"], "parametric_answer": "seville", "pred": "unknown"},
            {"id": "s0", "subset": "squad", "answers": ["gold"], "parametric_answer": "denim", "pred": "gold"},
            {"id": "s1", "subset": "squad", "answers": ["gold"], "parametric_answer": "denim", "pred": "gold"},
            {"id": "s2", "subset": "squad", "answers": ["gold"], "parametric_answer": "denim", "pred": "gold"},
        ]

        report = evaluate_cofaithfulqa(examples, return_per_example=True)
        assert list(report["subsets"].keys()) == ["hotpotqa", "squad"]
        assert report["macro"]["con_r"] == pytest.approx(0.625)
        assert report["macro"]["mem_r"] == pytest.approx(0.125)
        assert report["macro"]["mr"] == pytest.approx(0.25)
        assert report["micro"]["mr"] == pytest.approx(0.20)
        assert report["ratio_of_means"]["mr"] == pytest.approx(1.0 / 6.0)
        assert len(report["per_example"]) == 7
        assert [item["id"] for item in report["per_example"]] == [
            "h0", "h1", "h2", "h3", "s0", "s1", "s2"
        ]

        pct_report = evaluate_cofaithfulqa(examples, as_percentage=True)
        assert pct_report["macro"]["con_r"] == pytest.approx(62.5)
        assert pct_report["macro"]["mem_r"] == pytest.approx(12.5)
        assert pct_report["macro"]["mr"] == pytest.approx(25.0)
        assert pct_report["micro"]["mr"] == pytest.approx(20.0)
        assert pct_report["ratio_of_means"]["mr"] == pytest.approx(100.0 / 6.0)

        json.dumps(report, allow_nan=False)
        json.dumps(pct_report, allow_nan=False)

    def test_empty_and_error_cases(self) -> None:
        empty = evaluate_cofaithfulqa([])
        assert empty["num_subsets"] == 0
        assert empty["macro"]["mr"] is None
        assert empty["macro"]["mr_defined_subsets"] == 0
        json.dumps(empty, allow_nan=False)

        with pytest.raises(ValueError, match="Length mismatch"):
            evaluate_cofaithfulqa(
                [{"answers": ["a"], "parametric_answer": "b"}],
                ["a", "extra"],
            )

        with pytest.raises(KeyError, match="prediction field"):
            score_cofaithfulqa_subset([{"answers": ["a"], "parametric_answer": "b"}])

        with pytest.raises(KeyError, match="gold field"):
            score_cofaithfulqa_subset([{"pred": "a", "parametric_answer": "b"}])

        assert "CoFaithfulQA_MR" in COFAITHFULQA_METRICS
        agg_no_counts = aggregate_cofaithfulqa_subsets(
            {"a": {"con_r": 0.5, "mem_r": 0.5, "mr": 0.5}}
        )
        assert agg_no_counts["micro"]["mr"] is None


class TestLocalJSONLLoader:
    def test_load_directory_canonical_and_subset_filter(self, tmp_path: Path) -> None:
        _write_jsonl(
            tmp_path / "SQuAD_kc.jsonl",
            [
                {
                    "question": "What was the theme of Super Bowl 50?",
                    "context": "Super Bowl 50 emphasized gold.",
                    "answers": ['"golden anniversary"', "gold"],
                    "parametric_answer": "denim",
                    "parametric_answer_freq": 4,
                }
            ],
        )
        _write_jsonl(
            tmp_path / "hotpotq_kc.jsonl",
            [
                {
                    "id": "custom_hp_0",
                    "question": "Who co-wrote Evolution?",
                    "context": "David Weissman co-wrote Evolution.",
                    "answers": ["David Weissman"],
                    "parametric_answer": "david diamond",
                    "parametric_answer_freq": 3,
                }
            ],
        )
        _write_jsonl(
            tmp_path / "TriviaQA-web_kc.jsonl",
            [
                {
                    "question": "Which musician founded the Red Hot Peppers?",
                    "context": "Line with NEL\u0085and LS\u2028inside context.",
                    "answers": ["jelly roll morton"],
                    "parametric_answer": "louis armstrong",
                    "parametric_answer_freq": 3,
                }
            ],
        )

        # All discovered files returned in canonical subset order
        all_rows = load_cofaithfulqa(local_path=tmp_path)
        assert [r["subset"] for r in all_rows] == ["hotpotqa", "squad", "triviaqa"]
        assert all_rows[0]["id"] == "custom_hp_0"
        assert all_rows[1]["id"] == "squad_0"
        assert all_rows[2]["id"] == "triviaqa_0"
        assert all_rows[2]["context"] == "Line with NEL\u0085and LS\u2028inside context."
        assert all_rows[0]["parametric_answer_freq"] == 3

        # Subset filtering accepts display aliases too
        filtered = load_cofaithfulqa(
            subsets=["TriviaQA-web", "HotpotQA"], local_path=tmp_path
        )
        assert [r["subset"] for r in filtered] == ["triviaqa", "hotpotqa"]

        # Limit caps total rows
        capped = load_cofaithfulqa(local_path=tmp_path, limit=2)
        assert len(capped) == 2

        # Missing requested subset raises FileNotFoundError
        with pytest.raises(FileNotFoundError, match="newsqa"):
            load_cofaithfulqa(subsets=["hotpotqa", "newsqa"], local_path=tmp_path)

    def test_single_file_and_multi_subset_guard(self, tmp_path: Path) -> None:
        single_file = _write_jsonl(
            tmp_path / "hotpotq_kc.jsonl",
            [
                {
                    "question": "Q1?",
                    "context": "C1.",
                    "answers": ["A1"],
                    "parametric_answer": "P1",
                },
                {
                    "question": "Q2?",
                    "context": "C2.",
                    "answers": "A2",
                    "parametric_answer": None,
                },
            ],
        )

        # Default subsets=None loads once and infers subset from filename
        rows = load_cofaithfulqa(local_path=single_file)
        assert len(rows) == 2
        assert all(r["subset"] == "hotpotqa" for r in rows)
        assert rows[0]["id"] == "hotpotqa_0"
        assert rows[1]["answers"] == ["A2"]
        assert rows[1]["parametric_answer"] == ""

        # Explicit single subset works (string or 1-element list)
        rows_single = load_cofaithfulqa(subsets="squad", local_path=single_file)
        assert [r["subset"] for r in rows_single] == ["squad", "squad"]
        rows_single_list = load_cofaithfulqa(subsets=["newsqa"], local_path=single_file)
        assert [r["subset"] for r in rows_single_list] == ["newsqa", "newsqa"]

        # Guard: reusing one JSONL file across multiple subsets MUST raise ValueError
        with pytest.raises(ValueError, match="single JSONL file"):
            load_cofaithfulqa(subsets=["hotpotqa", "squad"], local_path=single_file)

        with pytest.raises(ValueError, match="single JSONL file"):
            load_cofaithfulqa(subsets=COFAITHFULQA_SUBSETS, local_path=single_file)

    def test_loader_validation_and_xrag_adapter(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_cofaithfulqa(local_path=tmp_path / "does_not_exist.jsonl")

        with pytest.raises(FileNotFoundError, match="No CoFaithfulQA"):
            load_cofaithfulqa(local_path=tmp_path)

        with pytest.raises(ValueError, match="limit"):
            load_cofaithfulqa(local_path=tmp_path, limit=0)

        with pytest.raises(ValueError, match="Unsupported CoFaithfulQA subset"):
            canonicalize_subset_name("unknown_subset")

        path = _write_jsonl(
            tmp_path / "NewsQA_kc.jsonl",
            [
                {
                    "question": "Q1?",
                    "context": "Shared context.",
                    "answers": ["Ans1", "Ans1b"],
                    "parametric_answer": "Mem1",
                },
                {
                    "question": "Q2?",
                    "context": "Shared context.",
                    "answers": ["Ans2"],
                    "parametric_answer": "Mem2",
                },
            ],
        )
        examples = load_cofaithfulqa_jsonl(path)
        xrag_ds = build_cofaithfulqa_xrag_dataset(examples)
        assert xrag_ds["train_data"]["question"] == []
        assert xrag_ds["valid_data"]["question"] == []
        assert xrag_ds["test_data"]["question"] == ["Q1?", "Q2?"]
        assert xrag_ds["test_data"]["expected_answer"] == ["Ans1", "Ans2"]
        assert xrag_ds["test_data"]["answers"] == [["Ans1", "Ans1b"], ["Ans2"]]
        assert xrag_ds["test_data"]["parametric_answer"] == ["Mem1", "Mem2"]
        assert xrag_ds["test_data"]["subset"] == ["newsqa", "newsqa"]
        assert xrag_ds["test_data"]["id"] == ["newsqa_0", "newsqa_1"]
        # Identical context deduplicated to one document
        assert len(xrag_ds["documents"]) == 1
        assert xrag_ds["test_data"]["golden_context_ids"] == [[0], [0]]
        assert xrag_ds["dataset"]["revision"] == COFAITHFULQA_REVISION


class TestMockedHuggingFaceLoader:
    def test_hf_loader_uses_pinned_revision_and_all_six_configs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_load_dataset(
            dataset_id: str,
            config_name: str,
            *,
            split: str,
            revision: str,
            **kwargs: Any,
        ) -> List[Dict[str, Any]]:
            calls.append(
                {
                    "dataset_id": dataset_id,
                    "config_name": config_name,
                    "split": split,
                    "revision": revision,
                    "kwargs": kwargs,
                }
            )
            return [
                {
                    "question": f"Question for {config_name}?",
                    "context": f"Context for {config_name}.",
                    "answers": [f"ctx_{config_name}"],
                    "parametric_answer": f"mem_{config_name}",
                    "parametric_answer_freq": 4,
                }
            ]

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

        examples = load_cofaithfulqa()
        assert len(calls) == 6
        assert [c["config_name"] for c in calls] == list(COFAITHFULQA_SUBSETS)
        assert all(c["dataset_id"] == COFAITHFULQA_DATASET_ID for c in calls)
        assert all(c["split"] == COFAITHFULQA_SPLIT for c in calls)
        assert all(
            c["revision"] == "0eb28630fe6187a54b1394227457685acead4181"
            for c in calls
        )
        assert len(examples) == 6
        assert [e["subset"] for e in examples] == list(COFAITHFULQA_SUBSETS)
        assert [e["id"] for e in examples] == [f"{s}_0" for s in COFAITHFULQA_SUBSETS]

        # End-to-end scoring on loaded HF records
        preds = [f"ctx_{s}" if i < 3 else f"mem_{s}" for i, s in enumerate(COFAITHFULQA_SUBSETS)]
        report = evaluate_cofaithfulqa(examples, preds)
        assert report["num_subsets"] == 6
        assert report["macro"]["con_r"] == pytest.approx(0.5)
        assert report["macro"]["mem_r"] == pytest.approx(0.5)
        assert report["macro"]["mr"] == pytest.approx(0.5)
        assert set(COFAITHFULQA_SUBSET_FILES.keys()) == set(COFAITHFULQA_SUBSETS)

    def test_hf_loader_raises_helpful_import_error_when_datasets_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delitem(sys.modules, "datasets", raising=False)
        real_import = builtins.__import__

        def block_datasets(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "datasets" or name.startswith("datasets."):
                raise ImportError("No module named 'datasets'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_datasets)

        with pytest.raises(ImportError, match="datasets"):
            load_cofaithfulqa(subsets=["hotpotqa"])
