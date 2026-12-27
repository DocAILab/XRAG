"""Loader for CoFaithfulQA (ParamMute, NeurIPS 2025) knowledge-conflict QA data.

Supports both:
- Offline loading from a local JSONL file or directory using only the Python
  standard library (`json`, strict LF `newline="\\n"` line splitting).
- Online loading from Hugging Face Hub (`chengpingan/CoFaithfulQA`, pinned
  revision) via a lazy import of `datasets`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

COFAITHFULQA_DATASET_ID = "chengpingan/CoFaithfulQA"
COFAITHFULQA_REVISION = "0eb28630fe6187a54b1394227457685acead4181"
COFAITHFULQA_SPLIT = "test"

COFAITHFULQA_SUBSETS: Tuple[str, ...] = (
    "hotpotqa",
    "newsqa",
    "natural_questions",
    "searchqa",
    "squad",
    "triviaqa",
)

COFAITHFULQA_SUBSET_FILES: Dict[str, str] = {
    "hotpotqa": "hotpotq_kc.jsonl",
    "newsqa": "NewsQA_kc.jsonl",
    "natural_questions": "NaturalQuestionsShort_kc.jsonl",
    "searchqa": "SearchQA_kc.jsonl",
    "squad": "SQuAD_kc.jsonl",
    "triviaqa": "TriviaQA-web_kc.jsonl",
}

_SUBSET_ORDER: Dict[str, int] = {
    name: idx for idx, name in enumerate(COFAITHFULQA_SUBSETS)
}

_SUBSET_ALIASES: Dict[str, str] = {
    "hotpotqa": "hotpotqa",
    "hotpotq": "hotpotqa",
    "hotpot_qa": "hotpotqa",
    "newsqa": "newsqa",
    "news_qa": "newsqa",
    "natural_questions": "natural_questions",
    "naturalquestions": "natural_questions",
    "naturalquestionsshort": "natural_questions",
    "natural_questions_short": "natural_questions",
    "nq": "natural_questions",
    "searchqa": "searchqa",
    "search_qa": "searchqa",
    "squad": "squad",
    "triviaqa": "triviaqa",
    "trivia_qa": "triviaqa",
    "triviaqa-web": "triviaqa",
    "triviaqa_web": "triviaqa",
}


def canonicalize_subset_name(name: str, *, strict: bool = True) -> str:
    """Normalize a CoFaithfulQA subset name or filename stem to its HF config name.

    Args:
        name: Subset identifier (e.g. ``"hotpotqa"``, ``"HotpotQA"``,
            ``"TriviaQA-web"``, ``"NaturalQuestionsShort"``).
        strict: If ``True``, raise :class:`ValueError` when ``name`` does not
            match one of the 6 canonical CoFaithfulQA subsets.

    Returns:
        Canonical subset name (one of :data:`COFAITHFULQA_SUBSETS`), or the
        stripped stem when ``strict=False`` and no alias matches.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Subset name must be a non-empty string.")
    stem = name.strip()
    for suffix in (".jsonl", ".json"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if stem.lower().endswith("_kc"):
        stem = stem[:-3]
    key = stem.lower()
    if key in _SUBSET_ALIASES:
        return _SUBSET_ALIASES[key]
    if strict:
        supported = ", ".join(COFAITHFULQA_SUBSETS)
        raise ValueError(
            f"Unsupported CoFaithfulQA subset {name!r}. "
            f"Expected one of: {supported}."
        )
    return stem


def _infer_subset_from_path(path: Union[str, Path]) -> str:
    """Infer a canonical subset name (or file stem) from a local JSONL filename."""
    return canonicalize_subset_name(Path(path).name, strict=False)


def _normalize_answers(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return ["" if item is None else str(item) for item in value]
    return [str(value)]


def _normalize_parametric_answer(row: Mapping[str, Any]) -> Union[str, List[str]]:
    if "parametric_answer" in row:
        raw = row["parametric_answer"]
    elif "parametric_answers" in row:
        raw = row["parametric_answers"]
    else:
        return ""
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        return ["" if item is None else str(item) for item in raw]
    return str(raw)


def _normalize_record(
    row: Mapping[str, Any],
    *,
    subset: str,
    index: int,
) -> Dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(
            f"Expected JSON object at subset={subset!r} index={index}, "
            f"got {type(row).__name__}."
        )
    if "question" not in row:
        raise KeyError(
            f"Missing required field 'question' at subset={subset!r} index={index}."
        )
    if "context" not in row:
        raise KeyError(
            f"Missing required field 'context' at subset={subset!r} index={index}."
        )
    if "answers" not in row:
        raise KeyError(
            f"Missing required field 'answers' at subset={subset!r} index={index}."
        )

    raw_subset = row.get("subset")
    if isinstance(raw_subset, str) and raw_subset.strip():
        row_subset = canonicalize_subset_name(raw_subset, strict=False)
    else:
        row_subset = subset

    raw_id = row.get("id")
    if raw_id is not None and str(raw_id) != "":
        example_id = str(raw_id)
    else:
        example_id = f"{row_subset}_{index}"

    record: Dict[str, Any] = {
        "id": example_id,
        "subset": row_subset,
        "question": "" if row["question"] is None else str(row["question"]),
        "context": "" if row["context"] is None else str(row["context"]),
        "answers": _normalize_answers(row["answers"]),
        "parametric_answer": _normalize_parametric_answer(row),
    }
    if "parametric_answer_freq" in row and row["parametric_answer_freq"] is not None:
        record["parametric_answer_freq"] = int(row["parametric_answer_freq"])
    if "pred" in row:
        record["pred"] = row["pred"]
    return record


def load_cofaithfulqa_jsonl(
    path: Union[str, Path],
    *,
    subset: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read a CoFaithfulQA JSONL file strictly delimited by LF (``\\n``).

    Using ``newline="\\n"`` ensures embedded Unicode line breaks such as
    ``U+0085`` (NEL) in ``TriviaQA-web_kc.jsonl`` do not split valid records.

    Args:
        path: Path to a local ``.jsonl`` file.
        subset: Optional subset name to attach to records lacking a ``subset``
            field. When omitted, inferred from the filename.

    Returns:
        List of normalized CoFaithfulQA example dictionaries.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"CoFaithfulQA JSONL file not found: {file_path}")

    resolved_subset = (
        canonicalize_subset_name(subset, strict=False)
        if subset is not None
        else _infer_subset_from_path(file_path)
    )

    records: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8", newline="\n") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_num} of {file_path}: {exc}"
                ) from exc
            records.append(
                _normalize_record(parsed, subset=resolved_subset, index=len(records))
            )
    return records


def _discover_local_subset_files(directory: Path) -> Dict[str, Path]:
    """Discover ``*.jsonl`` files inside ``directory`` mapped to subset names."""
    jsonl_files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".jsonl"
    )
    if not jsonl_files:
        raise FileNotFoundError(
            f"No CoFaithfulQA .jsonl files found in directory: {directory}"
        )

    discovered: List[Tuple[str, Path]] = []
    seen = set()
    for file_path in jsonl_files:
        subset_name = _infer_subset_from_path(file_path)
        if subset_name in seen:
            subset_name = file_path.stem
        seen.add(subset_name)
        discovered.append((subset_name, file_path))

    discovered.sort(
        key=lambda item: (_SUBSET_ORDER.get(item[0], len(_SUBSET_ORDER)), item[0].lower())
    )
    return dict(discovered)


def _normalize_requested_subsets(
    subsets: Optional[Union[str, Sequence[str]]],
    *,
    strict: bool = True,
) -> Optional[List[str]]:
    if subsets is None:
        return None
    if isinstance(subsets, str):
        raw_list = [subsets]
    else:
        raw_list = list(subsets)
    if not raw_list:
        raise ValueError("subsets must not be empty.")
    return [canonicalize_subset_name(item, strict=strict) for item in raw_list]


def load_cofaithfulqa(
    subsets: Optional[Union[str, Sequence[str]]] = None,
    *,
    local_path: Optional[Union[str, Path]] = None,
    dataset_id: str = COFAITHFULQA_DATASET_ID,
    revision: str = COFAITHFULQA_REVISION,
    split: str = COFAITHFULQA_SPLIT,
    limit: Optional[int] = None,
    **load_dataset_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Load CoFaithfulQA examples from local JSONL files or Hugging Face Hub.

    Args:
        subsets: Subset name or sequence of subset names to load. Defaults to
            all 6 canonical subsets (``hotpotqa``, ``newsqa``,
            ``natural_questions``, ``searchqa``, ``squad``, ``triviaqa``) when
            loading from Hugging Face, or all discovered ``.jsonl`` files when
            loading from a local directory.
        local_path: Optional path to a local ``.jsonl`` file or directory of
            per-subset ``.jsonl`` files. Local loading uses only the Python
            standard library.
        dataset_id: Hugging Face dataset repository ID (default:
            ``"chengpingan/CoFaithfulQA"``).
        revision: Pinned Hugging Face dataset commit revision (default:
            ``"0eb28630fe6187a54b1394227457685acead4181"``).
        split: Dataset split to load from Hugging Face (default: ``"test"``).
        limit: Optional positive cap on total returned examples.
        **load_dataset_kwargs: Optional extra keyword arguments forwarded to
            ``datasets.load_dataset`` when downloading from Hugging Face.

    Returns:
        List of normalized example dicts containing ``id``, ``subset``,
        ``question``, ``context``, ``answers``, and ``parametric_answer``
        (plus ``parametric_answer_freq`` when present).

    Raises:
        ValueError: If ``limit < 1``, ``subsets`` is empty or invalid, or
            multiple subsets are requested against a single local JSONL file.
        FileNotFoundError: If ``local_path`` or a requested local subset file
            does not exist.
        ImportError: If loading from Hugging Face without ``datasets``
            installed.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be greater than zero.")

    examples: List[Dict[str, Any]] = []

    if local_path is not None:
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"CoFaithfulQA local path not found: {path}")

        if path.is_file():
            requested = _normalize_requested_subsets(subsets, strict=False)
            if requested is not None and len(requested) > 1:
                raise ValueError(
                    f"Cannot load multiple subsets ({requested}) from a single "
                    f"JSONL file ({path}). Pass a directory of per-subset JSONL "
                    "files or specify a single subset."
                )
            subset_label = requested[0] if requested else _infer_subset_from_path(path)
            examples = load_cofaithfulqa_jsonl(path, subset=subset_label)
        elif path.is_dir():
            discovered = _discover_local_subset_files(path)
            requested = _normalize_requested_subsets(subsets, strict=True)
            if requested is not None:
                missing = [name for name in requested if name not in discovered]
                if missing:
                    available = ", ".join(sorted(discovered.keys()))
                    raise FileNotFoundError(
                        f"Requested CoFaithfulQA subset(s) {missing} not found in "
                        f"{path} (available: {available})."
                    )
                selected_subsets = list(dict.fromkeys(requested))
            else:
                selected_subsets = list(discovered.keys())

            for subset_name in selected_subsets:
                examples.extend(
                    load_cofaithfulqa_jsonl(discovered[subset_name], subset=subset_name)
                )
        else:
            raise ValueError(
                f"CoFaithfulQA local_path must be a file or directory: {path}"
            )
    else:
        requested = _normalize_requested_subsets(subsets, strict=True)
        target_subsets = (
            list(dict.fromkeys(requested))
            if requested is not None
            else list(COFAITHFULQA_SUBSETS)
        )
        try:
            from datasets import load_dataset as hf_load_dataset
        except ImportError as exc:
            raise ImportError(
                "Loading CoFaithfulQA from Hugging Face requires the 'datasets' "
                "package (`pip install datasets`). For offline loading with only "
                "the Python standard library, pass local_path=<file_or_dir>."
            ) from exc

        for subset_name in target_subsets:
            ds = hf_load_dataset(
                dataset_id,
                subset_name,
                split=split,
                revision=revision,
                **load_dataset_kwargs,
            )
            for idx, row in enumerate(ds):
                examples.append(
                    _normalize_record(dict(row), subset=subset_name, index=idx)
                )

    if limit is not None:
        examples = examples[:limit]
    return examples


def build_cofaithfulqa_xrag_dataset(
    examples: Sequence[Mapping[str, Any]],
    *,
    get_documents_fn: Optional[
        Callable[[Dict[str, List[str]], Dict[str, int]], List[Any]]
    ] = None,
) -> Dict[str, Any]:
    """Convert normalized CoFaithfulQA examples into XRAG's ``get_qa_dataset`` format.

    CoFaithfulQA is a test-only evaluation benchmark, so all examples are placed
    in ``test_data`` while ``train_data`` and ``valid_data`` are empty.
    """
    title2sentences: Dict[str, List[str]] = {}
    title2id: Dict[str, int] = {}
    context2title: Dict[str, str] = {}
    titles: List[str] = []
    sources: List[str] = []

    questions: List[str] = []
    expected_answers: List[str] = []
    all_answers: List[List[str]] = []
    parametric_answers: List[Union[str, List[str]]] = []
    golden_contexts: List[List[str]] = []
    golden_context_ids: List[List[int]] = []
    subsets: List[str] = []
    ids: List[str] = []

    for idx, ex in enumerate(examples):
        context = str(ex["context"])
        if context not in context2title:
            doc_id = len(titles)
            title = f"doc_{doc_id}"
            context2title[context] = title
            title2sentences[title] = [context]
            title2id[title] = doc_id
            titles.append(title)
            sources.append(context)
        doc_title = context2title[context]
        doc_id = title2id[doc_title]

        ans_list = _normalize_answers(ex.get("answers"))
        questions.append(str(ex["question"]))
        expected_answers.append(ans_list[0] if ans_list else "")
        all_answers.append(ans_list)
        parametric_answers.append(_normalize_parametric_answer(ex))
        golden_contexts.append([context])
        golden_context_ids.append([doc_id])
        subsets.append(str(ex.get("subset", "default")))
        ids.append(str(ex.get("id", f"cofaithfulqa_{idx}")))

    empty_split: Dict[str, List[Any]] = {
        "question": [],
        "expected_answer": [],
        "answers": [],
        "parametric_answer": [],
        "golden_context": [],
        "golden_context_ids": [],
        "subset": [],
        "id": [],
    }

    test_data: Dict[str, List[Any]] = {
        "question": questions,
        "expected_answer": expected_answers,
        "answers": all_answers,
        "parametric_answer": parametric_answers,
        "golden_context": golden_contexts,
        "golden_context_ids": golden_context_ids,
        "subset": subsets,
        "id": ids,
    }

    documents = (
        get_documents_fn(title2sentences, title2id)
        if get_documents_fn is not None
        else [
            {"id": title2id[title], "title": title, "text": " ".join(sents)}
            for title, sents in title2sentences.items()
        ]
    )

    unique_subsets = list(dict.fromkeys(subsets))

    return {
        "train_data": {k: list(v) for k, v in empty_split.items()},
        "valid_data": {k: list(v) for k, v in empty_split.items()},
        "test_data": test_data,
        "sources": sources,
        "titles": titles,
        "title2sentences": title2sentences,
        "title2id": title2id,
        "documents": documents,
        "examples": [dict(ex) for ex in examples],
        "subsets": unique_subsets,
        "dataset": {
            "name": COFAITHFULQA_DATASET_ID,
            "revision": COFAITHFULQA_REVISION,
            "split": COFAITHFULQA_SPLIT,
            "subsets": unique_subsets,
        },
    }


__all__ = [
    "COFAITHFULQA_DATASET_ID",
    "COFAITHFULQA_REVISION",
    "COFAITHFULQA_SPLIT",
    "COFAITHFULQA_SUBSET_FILES",
    "COFAITHFULQA_SUBSETS",
    "build_cofaithfulqa_xrag_dataset",
    "canonicalize_subset_name",
    "load_cofaithfulqa",
    "load_cofaithfulqa_jsonl",
]
