"""Deterministic faithfulness evaluation for CoFaithfulQA (ParamMute, NeurIPS 2025).

Uses only the Python standard library (zero GPU / LLM-judge / extra package
dependencies). Implements exact parity with the reference ParamMute scorer
(`parammute/eval_cofaithfulqa.py`):

- SQuAD-style normalization: lowercase -> strip ASCII punctuation -> strip
  English articles (``a``/``an``/``the``) -> collapse whitespace.
- Non-empty normalized target guard so empty/punctuation-only targets never
  spuriously trigger matches.
- Multi-answer ``max()`` across all context-answer and parametric-answer aliases.
- Mem-priority rule: if the prediction matches the conflicting parametric
  answer, it counts as ``mem=1.0, con=0.0`` even if a context answer also
  appears.
- Undefined Memorization Ratio (``MR``) handling: when ``con_count + mem_count
  == 0`` for a subset, ``mr`` is ``None`` and is omitted from macro-averaged
  ``MR`` (never coerced to ``0.0`` or ``NaN``). When no subset has a defined
  ``MR``, macro ``MR`` is ``None`` while ``ConR`` and ``MemR`` remain intact.

Metrics default to XRAG's ``[0.0, 1.0]`` fraction scale; pass
``as_percentage=True`` for ``[0.0, 100.0]`` percentage points matching the
ParamMute paper tables.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

COFAITHFULQA_METRICS: Tuple[str, ...] = (
    "CoFaithfulQA_ConR",
    "CoFaithfulQA_MemR",
    "CoFaithfulQA_MR",
    "CoFaithfulQA_Neither",
)

_CANONICAL_SUBSET_ORDER: Dict[str, int] = {
    "hotpotqa": 0,
    "newsqa": 1,
    "natural_questions": 2,
    "searchqa": 3,
    "squad": 4,
    "triviaqa": 5,
}

_PUNCT_SET = frozenset(string.punctuation)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: Any) -> str:
    """Lowercase and strip ASCII punctuation, English articles, and extra spaces."""
    if text is None:
        return ""
    s = str(text).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT_SET)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def substring_match_score(prediction: Any, ground_truth: Any) -> float:
    """Normalized substring match with a non-empty normalized target guard."""
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    pred_norm = normalize_answer(prediction)
    return 1.0 if gt_norm in pred_norm else 0.0


acc_score = substring_match_score


def exact_match_score(prediction: Any, ground_truth: Any) -> float:
    """Normalized exact match with a non-empty normalized target guard."""
    gt_norm = normalize_answer(ground_truth)
    if not gt_norm:
        return 0.0
    return 1.0 if normalize_answer(prediction) == gt_norm else 0.0


def f1_score(prediction: Any, ground_truth: Any) -> float:
    """Normalized token-level F1 score."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def score_cofaithfulqa_example(
    prediction: Any,
    context_answers: Union[str, Sequence[str]],
    parametric_answers: Union[str, Sequence[str]],
) -> Dict[str, Any]:
    """Score one CoFaithfulQA prediction under the Mem-priority protocol.

    Args:
        prediction: Model output string.
        context_answers: Context-supported answer or sequence of answer aliases.
        parametric_answers: Conflicting parametric-memory answer or sequence of
            aliases.

    Returns:
        Dictionary with per-example ``con``, ``mem``, ``neither``, ``raw_con``,
        ``em``, ``f1``, ``empty_parametric_target``, and ``empty_gold_target``.
    """
    golds = _as_list(context_answers)
    raw_con = max((substring_match_score(prediction, g) for g in golds), default=0.0)
    em = max((exact_match_score(prediction, g) for g in golds), default=0.0)
    f1 = max((f1_score(prediction, g) for g in golds), default=0.0)
    empty_gold = not any(normalize_answer(g) for g in golds)

    pm_targets = _as_list(parametric_answers)
    empty_pm = not any(normalize_answer(p) for p in pm_targets)
    mem = max((substring_match_score(prediction, p) for p in pm_targets), default=0.0)

    # Mem-priority rule: if the prediction reproduces the conflicting parametric
    # answer, score Mem=1 and Con=0 even if a context answer also appears.
    con = 0.0 if mem == 1.0 else raw_con
    neither = 1.0 if (con == 0.0 and mem == 0.0) else 0.0

    return {
        "con": con,
        "mem": mem,
        "neither": neither,
        "raw_con": raw_con,
        "em": em,
        "f1": f1,
        "empty_parametric_target": empty_pm,
        "empty_gold_target": empty_gold,
    }


def score_cofaithfulqa_subset(
    records: Sequence[Mapping[str, Any]],
    predictions: Optional[Sequence[Any]] = None,
    *,
    pred_key: str = "pred",
    gold_key: str = "answers",
    parametric_key: str = "parametric_answer",
    as_percentage: bool = False,
    return_per_example: bool = False,
) -> Dict[str, Any]:
    """Score a single CoFaithfulQA subset and compute ``ConR``, ``MemR``, and ``MR``.

    Args:
        records: Sequence of CoFaithfulQA example mappings.
        predictions: Optional sequence of predictions aligned 1-to-1 with
            ``records``. When omitted, predictions are read from
            ``record[pred_key]``.
        pred_key: Field name for embedded predictions (default: ``"pred"``).
        gold_key: Field name for context-supported answer(s) (default:
            ``"answers"``).
        parametric_key: Field name for conflicting parametric answer(s)
            (default: ``"parametric_answer"``).
        as_percentage: If ``True``, scale rates to ``[0.0, 100.0]`` percentage
            points instead of ``[0.0, 1.0]`` fractions.
        return_per_example: If ``True``, include a ``per_example`` list of
            per-example score dicts in the result.

    Returns:
        Subset metrics dictionary with counts (``n``, ``con_count``,
        ``mem_count``, ``neither_count``, ``empty_parametric_count``,
        ``empty_gold_count``) and rates (``con_r``, ``mem_r``, ``neither_r``,
        ``mr``, ``em``, ``f1``). ``mr`` is ``None`` whenever
        ``con_count + mem_count == 0``.
    """
    record_list = list(records)
    if predictions is not None and len(record_list) != len(predictions):
        raise ValueError(
            f"Length mismatch between records ({len(record_list)}) and "
            f"predictions ({len(predictions)})."
        )

    scale = 100.0 if as_percentage else 1.0
    n = 0
    con_count = 0
    mem_count = 0
    neither_count = 0
    empty_pm_count = 0
    empty_gold_count = 0
    em_sum = 0.0
    f1_sum = 0.0
    per_example: List[Dict[str, Any]] = []

    for idx, rec in enumerate(record_list):
        if predictions is not None:
            pred = predictions[idx]
        else:
            if pred_key not in rec:
                raise KeyError(
                    f"Record {idx} is missing prediction field {pred_key!r}."
                )
            pred = rec[pred_key]

        if gold_key not in rec:
            raise KeyError(f"Record {idx} is missing gold field {gold_key!r}.")
        gold = rec[gold_key]

        if parametric_key in rec:
            parametric = rec[parametric_key]
        elif "parametric_answers" in rec:
            parametric = rec["parametric_answers"]
        else:
            parametric = ""

        res = score_cofaithfulqa_example(pred, gold, parametric)
        n += 1
        con_count += int(res["con"] == 1.0)
        mem_count += int(res["mem"] == 1.0)
        neither_count += int(res["neither"] == 1.0)
        empty_pm_count += int(res["empty_parametric_target"])
        empty_gold_count += int(res["empty_gold_target"])
        em_sum += res["em"]
        f1_sum += res["f1"]

        if return_per_example:
            item = dict(res)
            if "id" in rec:
                item["id"] = rec["id"]
            if "subset" in rec:
                item["subset"] = rec["subset"]
            per_example.append(item)

    if n == 0:
        result: Dict[str, Any] = {
            "n": 0,
            "con_count": 0,
            "mem_count": 0,
            "neither_count": 0,
            "empty_parametric_count": 0,
            "empty_gold_count": 0,
            "con_r": None,
            "mem_r": None,
            "neither_r": None,
            "mr": None,
            "em": None,
            "f1": None,
        }
        if return_per_example:
            result["per_example"] = per_example
        return result

    con_r = (con_count / n) * scale
    mem_r = (mem_count / n) * scale
    neither_r = (neither_count / n) * scale
    denom = con_count + mem_count
    mr: Optional[float] = (mem_count / denom) * scale if denom > 0 else None
    em = (em_sum / n) * scale
    f1 = (f1_sum / n) * scale

    result = {
        "n": n,
        "con_count": con_count,
        "mem_count": mem_count,
        "neither_count": neither_count,
        "empty_parametric_count": empty_pm_count,
        "empty_gold_count": empty_gold_count,
        "con_r": con_r,
        "mem_r": mem_r,
        "neither_r": neither_r,
        "mr": mr,
        "em": em,
        "f1": f1,
    }
    if return_per_example:
        result["per_example"] = per_example
    return result


def _mean_defined(values: Iterable[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def aggregate_cofaithfulqa_subsets(
    subsets: Mapping[str, Mapping[str, Any]],
    *,
    as_percentage: bool = False,
) -> Dict[str, Any]:
    """Aggregate per-subset CoFaithfulQA metrics into Macro, Micro, and Ratio-of-Means.

    Explicitly separates:
    - ``macro.mr``: Equal-weight mean of defined per-subset ``mr`` values
      (ParamMute Table 2 / Table 11). Subsets whose ``mr`` is ``None``
      (``con_count + mem_count == 0``) are omitted from the mean rather than
      treated as ``0.0``; if no subset has a defined ``mr``, ``macro.mr`` is
      ``None`` while ``macro.con_r`` and ``macro.mem_r`` remain intact.
    - ``micro.mr``: Instance-pooled ``sum(mem_count) / (sum(con_count) + sum(mem_count))``.
    - ``ratio_of_means.mr``: ``macro.mem_r / (macro.mem_r + macro.con_r)``.
    """
    scale = 100.0 if as_percentage else 1.0
    subset_dict = {name: dict(metrics) for name, metrics in subsets.items()}
    subset_list = list(subset_dict.values())

    macro_con_r = _mean_defined(s.get("con_r") for s in subset_list)
    macro_mem_r = _mean_defined(s.get("mem_r") for s in subset_list)
    macro_neither_r = _mean_defined(s.get("neither_r") for s in subset_list)
    defined_mrs = [float(s["mr"]) for s in subset_list if s.get("mr") is not None]
    macro_mr: Optional[float] = (
        sum(defined_mrs) / len(defined_mrs) if defined_mrs else None
    )
    macro_em = _mean_defined(s.get("em") for s in subset_list)
    macro_f1 = _mean_defined(s.get("f1") for s in subset_list)

    ratio_of_means_mr: Optional[float] = None
    if (
        macro_con_r is not None
        and macro_mem_r is not None
        and (macro_con_r + macro_mem_r) > 0.0
    ):
        ratio_of_means_mr = (macro_mem_r / (macro_mem_r + macro_con_r)) * scale

    has_counts = bool(subset_list) and all(
        "n" in s and "con_count" in s and "mem_count" in s for s in subset_list
    )
    if has_counts:
        total_n = sum(int(s["n"]) for s in subset_list)
        total_con = sum(int(s["con_count"]) for s in subset_list)
        total_mem = sum(int(s["mem_count"]) for s in subset_list)
        total_neither = sum(
            int(
                s.get(
                    "neither_count",
                    int(s["n"]) - int(s["con_count"]) - int(s["mem_count"]),
                )
            )
            for s in subset_list
        )
        total_empty_pm = sum(int(s.get("empty_parametric_count", 0)) for s in subset_list)
        total_empty_gold = sum(int(s.get("empty_gold_count", 0)) for s in subset_list)
        denom = total_con + total_mem
        micro_em = (
            sum(
                float(s["em"]) * int(s["n"])
                for s in subset_list
                if s.get("em") is not None
            )
            / total_n
            if total_n > 0 and all(s.get("em") is not None for s in subset_list)
            else None
        )
        micro_f1 = (
            sum(
                float(s["f1"]) * int(s["n"])
                for s in subset_list
                if s.get("f1") is not None
            )
            / total_n
            if total_n > 0 and all(s.get("f1") is not None for s in subset_list)
            else None
        )
        micro: Dict[str, Any] = {
            "n": total_n,
            "con_count": total_con,
            "mem_count": total_mem,
            "neither_count": total_neither,
            "empty_parametric_count": total_empty_pm,
            "empty_gold_count": total_empty_gold,
            "con_r": (total_con / total_n) * scale if total_n > 0 else None,
            "mem_r": (total_mem / total_n) * scale if total_n > 0 else None,
            "neither_r": (total_neither / total_n) * scale if total_n > 0 else None,
            "mr": (total_mem / denom) * scale if denom > 0 else None,
            "em": micro_em,
            "f1": micro_f1,
        }
    else:
        micro = {
            "n": None,
            "con_count": None,
            "mem_count": None,
            "neither_count": None,
            "empty_parametric_count": None,
            "empty_gold_count": None,
            "con_r": None,
            "mem_r": None,
            "neither_r": None,
            "mr": None,
            "em": None,
            "f1": None,
        }

    return {
        "num_subsets": len(subset_dict),
        "subsets": subset_dict,
        "macro": {
            "con_r": macro_con_r,
            "mem_r": macro_mem_r,
            "neither_r": macro_neither_r,
            "mr": macro_mr,
            "mr_defined_subsets": len(defined_mrs),
            "em": macro_em,
            "f1": macro_f1,
        },
        "micro": micro,
        "ratio_of_means": {
            "mr": ratio_of_means_mr,
        },
    }


def _sort_subset_keys(keys: Iterable[str]) -> List[str]:
    seen_order: Dict[str, int] = {}
    unique_keys: List[str] = []
    for k in keys:
        if k not in seen_order:
            seen_order[k] = len(unique_keys)
            unique_keys.append(k)
    return sorted(
        unique_keys,
        key=lambda k: (
            _CANONICAL_SUBSET_ORDER.get(k.lower(), len(_CANONICAL_SUBSET_ORDER)),
            seen_order[k],
        ),
    )


def evaluate_cofaithfulqa(
    examples: Sequence[Mapping[str, Any]],
    predictions: Optional[Sequence[Any]] = None,
    *,
    pred_key: str = "pred",
    gold_key: str = "answers",
    parametric_key: str = "parametric_answer",
    subset_key: str = "subset",
    default_subset: str = "default",
    as_percentage: bool = False,
    return_per_example: bool = False,
) -> Dict[str, Any]:
    """Evaluate predictions over one or more CoFaithfulQA subsets.

    Groups examples by ``subset_key``, computes per-subset metrics, and
    aggregates Macro, Micro, and Ratio-of-Means summaries.

    Args:
        examples: Sequence of CoFaithfulQA example mappings (e.g., returned by
            :func:`xrag.data.cofaithfulqa.load_cofaithfulqa`).
        predictions: Optional sequence of predictions aligned 1-to-1 with
            ``examples``. When omitted, predictions are read from
            ``example[pred_key]``.
        pred_key: Field name for embedded predictions (default: ``"pred"``).
        gold_key: Field name for context-supported answer(s) (default:
            ``"answers"``).
        parametric_key: Field name for conflicting parametric answer(s)
            (default: ``"parametric_answer"``).
        subset_key: Field name used to group examples into subsets (default:
            ``"subset"``).
        default_subset: Subset label used when an example omits ``subset_key``.
        as_percentage: If ``True``, scale rates to ``[0.0, 100.0]`` percentage
            points instead of ``[0.0, 1.0]`` fractions.
        return_per_example: If ``True``, include a ``per_example`` list aligned
            with the input ``examples`` order.

    Returns:
        JSON-serializable summary dictionary containing ``num_subsets``,
        ``subsets``, ``macro``, ``micro``, and ``ratio_of_means`` (plus
        ``per_example`` when requested).
    """
    example_list = list(examples)
    if predictions is not None and len(example_list) != len(predictions):
        raise ValueError(
            f"Length mismatch between examples ({len(example_list)}) and "
            f"predictions ({len(predictions)})."
        )

    grouped_records: Dict[str, List[Mapping[str, Any]]] = {}
    grouped_preds: Dict[str, List[Any]] = {}
    grouped_indices: Dict[str, List[int]] = {}

    for idx, ex in enumerate(example_list):
        raw_subset = ex.get(subset_key)
        subset_name = (
            str(raw_subset).strip()
            if isinstance(raw_subset, str) and raw_subset.strip()
            else default_subset
        )
        grouped_records.setdefault(subset_name, []).append(ex)
        grouped_indices.setdefault(subset_name, []).append(idx)
        if predictions is not None:
            grouped_preds.setdefault(subset_name, []).append(predictions[idx])

    ordered_subsets = _sort_subset_keys(grouped_records.keys())
    subset_scores: Dict[str, Dict[str, Any]] = {}
    per_example_ordered: List[Optional[Dict[str, Any]]] = (
        [None] * len(example_list) if return_per_example else []
    )

    for subset_name in ordered_subsets:
        subset_result = score_cofaithfulqa_subset(
            grouped_records[subset_name],
            predictions=grouped_preds[subset_name] if predictions is not None else None,
            pred_key=pred_key,
            gold_key=gold_key,
            parametric_key=parametric_key,
            as_percentage=as_percentage,
            return_per_example=return_per_example,
        )
        if return_per_example:
            subset_items = subset_result.pop("per_example")
            for orig_idx, item in zip(grouped_indices[subset_name], subset_items):
                per_example_ordered[orig_idx] = item
        subset_scores[subset_name] = subset_result

    summary = aggregate_cofaithfulqa_subsets(
        subset_scores, as_percentage=as_percentage
    )
    if return_per_example:
        summary["per_example"] = [
            item for item in per_example_ordered if item is not None
        ]
    return summary


def _format_metric(value: Optional[float], decimals: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{value:.{decimals}f}"


def format_cofaithfulqa_markdown(
    report: Mapping[str, Any],
    *,
    decimals: int = 4,
) -> str:
    """Format a CoFaithfulQA summary report as a Markdown table."""
    lines = [
        "| Subset | N | ConR | MemR | Neither | MR | EM | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in report["subsets"].items():
        n_str = str(metrics["n"]) if metrics.get("n") is not None else "NA"
        lines.append(
            f"| {name} | {n_str} | "
            f"{_format_metric(metrics.get('con_r'), decimals)} | "
            f"{_format_metric(metrics.get('mem_r'), decimals)} | "
            f"{_format_metric(metrics.get('neither_r'), decimals)} | "
            f"{_format_metric(metrics.get('mr'), decimals)} | "
            f"{_format_metric(metrics.get('em'), decimals)} | "
            f"{_format_metric(metrics.get('f1'), decimals)} |"
        )

    macro = report["macro"]
    micro = report["micro"]
    rom = report["ratio_of_means"]

    lines.append(
        f"| **Macro Avg** | {report['num_subsets']} subsets | "
        f"**{_format_metric(macro.get('con_r'), decimals)}** | "
        f"**{_format_metric(macro.get('mem_r'), decimals)}** | "
        f"{_format_metric(macro.get('neither_r'), decimals)} | "
        f"**{_format_metric(macro.get('mr'), decimals)}** | "
        f"{_format_metric(macro.get('em'), decimals)} | "
        f"{_format_metric(macro.get('f1'), decimals)} |"
    )
    if micro.get("n") is not None:
        lines.append(
            f"| **Micro Avg** | {micro['n']} | "
            f"{_format_metric(micro.get('con_r'), decimals)} | "
            f"{_format_metric(micro.get('mem_r'), decimals)} | "
            f"{_format_metric(micro.get('neither_r'), decimals)} | "
            f"{_format_metric(micro.get('mr'), decimals)} | "
            f"{_format_metric(micro.get('em'), decimals)} | "
            f"{_format_metric(micro.get('f1'), decimals)} |"
        )
    lines.append(
        f"| **Ratio-of-Means MR** | - | - | - | - | "
        f"{_format_metric(rom.get('mr'), decimals)} | - | - |"
    )
    return "\n".join(lines)


__all__ = [
    "COFAITHFULQA_METRICS",
    "acc_score",
    "aggregate_cofaithfulqa_subsets",
    "evaluate_cofaithfulqa",
    "exact_match_score",
    "f1_score",
    "format_cofaithfulqa_markdown",
    "normalize_answer",
    "score_cofaithfulqa_example",
    "score_cofaithfulqa_subset",
    "substring_match_score",
]
