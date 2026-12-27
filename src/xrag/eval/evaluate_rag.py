from ..utils import get_module_logger
from ..config import Config
from .cofaithfulqa import COFAITHFULQA_METRICS, score_cofaithfulqa_example
from .seper import SePerEvaluator
import numpy as np
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    HallucinationMetric,
    BiasMetric,
    ToxicityMetric,
)
from deepeval.test_case import LLMTestCase
from llama_index.core import PromptTemplate
from llama_index.core.schema import NodeWithScore, TextNode
from uptrain import Settings, Evals, EvalLlamaIndex, operators
from uptrain.framework import DataSchema

from jury import Jury
import jury
import evaluate
import typing as t
import polars as pl
from uptrain.framework.evals import ParametricEval, ResponseMatching
from uptrain.framework.evalllm import EvalLLM

import nest_asyncio

logger = get_module_logger(__name__)

ppl_bug_number = 0

_seper_evaluator = None

LLAMA_CUSTOM_FAITHFULNESS_TEMPLATE = PromptTemplate(
    "Please tell if the context supports the given information related to the question.\n"
    "You need to answer with either YES or NO.\n"
    "Answer YES if the context supports the information related to the question, even if most of the context is unrelated. \n"
    "See the examples below.\n"
    "Question: Is apple pie usually double-crusted?\n"
    "Information: Apple pie is generally double-crusted.\n"
    "Context: An apple pie is a fruit pie in which the principal filling ingredient is apples. \n"
    "Apple pie is often served with whipped cream, ice cream ('apple pie à la mode'), custard or cheddar cheese.\n"
    "It is generally double-crusted, with pastry both above and below the filling; the upper crust may be solid or latticed (woven of crosswise strips).\n"
    "Answer: YES\n"
    "Question: Does apple pie usually taste bad?\n"
    "Information: Apple pies tastes bad.\n"
    "Context: An apple pie is a fruit pie in which the principal filling ingredient is apples. \n"
    "Apple pie is often served with whipped cream, ice cream ('apple pie à la mode'), custard or cheddar cheese.\n"
    "It is generally double-crusted, with pastry both above and below the filling; the upper crust may be solid or latticed (woven of crosswise strips).\n"
    "Answer: NO\n"
    "Question and Information: {query_str}\n"
    "Context: {context_str}\n"
    "Answer: "
)
class EvaluationResult:
    def __init__(self, metrics = None):
        self.results = {
            "n":0,
            "F1": 0.0,
            "em": 0.0,
            "mrr": 0.0,
            "hit1": 0.0,
            "hit10": 0.0,
            "MAP": 0.0,
            "NDCG": 0.0,
            "DCG": 0.0,
            "IDCG": 0.0,
        }
        self.global_counts = {key: 0 for key in self.results if key != "n"}
        self.errors = {}
        # 初始化用于评估的指标，每一个指标都是一个包含score和count的字典
        evaluation_metrics = ["Llama_retrieval_Faithfulness", "Llama_retrieval_Relevancy", "Llama_response_correctness",
                              "Llama_response_semanticSimilarity", "Llama_response_answerRelevancy","Llama_retrieval_RelevancyG",
                              "Llama_retrieval_FaithfulnessG",
                              "DeepEval_retrieval_contextualPrecision","DeepEval_retrieval_contextualRecall",
                              "DeepEval_retrieval_contextualRelevancy","DeepEval_retrieval_faithfulness",
                              "DeepEval_response_answerRelevancy","DeepEval_response_hallucination",
                              "DeepEval_response_bias","DeepEval_response_toxicity",
                              "UpTrain_Response_Completeness","UpTrain_Response_Conciseness","UpTrain_Response_Relevance",
                              "UpTrain_Response_Valid","UpTrain_Response_Consistency","UpTrain_Response_Response_Matching",
                              "UpTrain_Retrieval_Context_Relevance","UpTrain_Retrieval_Context_Utilization",
                              "UpTrain_Retrieval_Factual_Accuracy","UpTrain_Retrieval_Context_Conciseness",
                              "UpTrain_Retrieval_Code_Hallucination",
                              "NLG_chrf", "NLG_meteor", "NLG_rouge", "NLG_wer", "NLG_cer", "NLG_chrf_pp",
                             "NLG_perplexity",
                               "NLG_rouge_rouge1", "NLG_rouge_rouge2", "NLG_rouge_rougeL", "NLG_rouge_rougeLsum"
                              ]
        evaluation_metrics += ["SePer_with_context", "SePer_without_context", "SePer_delta"]
        evaluation_metrics += list(COFAITHFULQA_METRICS)

        self.evaluationName = evaluation_metrics
        for i in Map_Uptrain_metrics_truth_val.keys():
            evaluation_metrics.append(i)
        evaluation_metrics_rev = []
        for i in evaluation_metrics:
            evaluation_metrics_rev.append(i+"_rev")
        self.metrics_results = {}
        for metric in evaluation_metrics:
            self.metrics_results[metric] = {"score": 0, "count": 0}
            self.metrics_results[metric+"_rev"] = {"score": 0, "count": 0}

        metrics = list(metrics or [])
        metrics.append("n")
        metrics.append("F1")
        metrics.append("em")
        metrics.append("mrr")
        metrics.append("hit1")
        metrics.append("hit10")
        metrics.append("MAP")
        metrics.append("NDCG")
        metrics.append("DCG")
        metrics.append("IDCG")

        self.metrics = metrics

    def add(self, evaluate_result):
        for key in self.results.keys():
            if key in self.metrics and key != "n":
                self.results[key] += evaluate_result.results[key]
                self.global_counts[key] += evaluate_result.global_counts[key]
        for key in self.metrics_results.keys():
            if key in self.metrics:
                if evaluate_result.metrics_results[key]["score"] != None:
                    self.metrics_results[key]["score"] += evaluate_result.metrics_results[key]["score"]
                    self.metrics_results[key]["count"] += evaluate_result.metrics_results[key]["count"]
        for key, messages in evaluate_result.errors.items():
            self.errors.setdefault(key, []).extend(messages)
        self.results["n"] += 1

    def record_error(self, metric, exc):
        message = str(exc) or type(exc).__name__
        self.errors.setdefault(metric, []).append(message)
        logger.error("Metric %s failed: %s", metric, message)
    def print_results(self):
        for key, value in self.results.items():
            if key in self.metrics:
                if key == 'n':
                    print(f"{key}: {value}")
                else:
                    print(f"{key}: {value/self.results['n']}")
        for key, value in self.metrics_results.items():
            if key in self.metrics:
                if value['count'] == 0:
                    print(f"{key}: 0, valid number : {value['count']}")
                else:
                    print(f"{key}: {value['score']/value['count']}, valid number : {value['count']}")

    def get_results_str(self):
        ans = ''
        cur = 0
        for key, value in self.results.items():
            if key in self.metrics:
                if key == 'n':
                    ans += f"{key}: {value}"+ ",\t"
                else:
                    ans += f"{key}: {value/self.results['n']:.2f}"+ ",\t"
                cur += 1
                if cur % 5 == 0:
                    ans += "\n"
        for key, value in self.metrics_results.items():
            if key in self.metrics:
                if value['count'] == 0:
                    ans += f"{key}: 0, valid number : {value['count']}"+",\t"
                else:
                    ans += f"{key}: {value['score']/value['count']:.2f}, valid number : {value['count']}"+",\t"
                cur += 1
                if cur % 5 == 0:
                    ans += "\n"
        return ans


    def print_results_to_path(self, path, config, sample_arr):
        print("save data to " + path)
        f = open(path, 'a')
        f.writelines("\n")
        f.writelines("=========================== begin ==================\n")
        f.writelines("database: " + config.dataset + "\n")
        f.writelines("sample_arr: " + str(sample_arr) + "\n")
        for key, value in self.results.items():
            if key in self.metrics:
                if key == 'n':
                    f.writelines(f"{key}: {value}\n")
                else:
                    f.writelines(f"{key}: {value/self.results['n']}\n")
        for key, value in self.metrics_results.items():
            if key in self.metrics:
                if value['count'] == 0:
                    f.writelines(f"{key}: 0, valid number : {value['count']}\n")
                else:
                    f.writelines(f"{key}: {value['score']/value['count']}, valid number : {value['count']}\n")

# 在使用uptrain本地模型前，请下载ollama
def upTrain_evaluate_self(
    settings,
    data: t.Union[list[dict], pl.DataFrame],
    checks: list[t.Union[str, Evals, ParametricEval]],
    project_name: str = None,
    schema: t.Union[DataSchema, dict[str, str], None] = None,
    metadata: t.Optional[dict[str, str]] = None,
):
    client = EvalLLM(settings)

    nest_asyncio.apply()

    results = client.evaluate(
        data=data, checks=checks, schema=schema, metadata=metadata
    )
    return results
# 咱们定义的指标对应Uptrain中的指标
Map_Uptrain_metrics_truth_val = {
    "UpTrain_Response_Completeness": Evals.RESPONSE_COMPLETENESS,
    "UpTrain_Response_Conciseness": Evals.RESPONSE_CONCISENESS,
    "UpTrain_Response_Relevance": Evals.RESPONSE_RELEVANCE,
    "UpTrain_Response_Valid": Evals.VALID_RESPONSE,
    "UpTrain_Response_Consistency": Evals.RESPONSE_CONSISTENCY,
    "UpTrain_Response_Response_Matching":ResponseMatching(method = 'llm'),

    "UpTrain_Retrieval_Context_Relevance":Evals.CONTEXT_RELEVANCE,
    "UpTrain_Retrieval_Context_Utilization":Evals.RESPONSE_COMPLETENESS_WRT_CONTEXT,
    "UpTrain_Retrieval_Factual_Accuracy":Evals.FACTUAL_ACCURACY,
    "UpTrain_Retrieval_Context_Conciseness":Evals.CONTEXT_CONCISENESS,
    "UpTrain_Retrieval_Code_Hallucination":Evals.CODE_HALLUCINATION,

}
# 指标对应得分的名字
Map_Uptrain_metrics_score_name = {
    "UpTrain_Response_Completeness":        "score_response_completeness",
    "UpTrain_Response_Conciseness":         "score_response_conciseness",
    "UpTrain_Response_Relevance":           "score_response_relevance",
    "UpTrain_Response_Valid":               "score_valid_response",
    "UpTrain_Response_Consistency":         "score_response_consistency",
    "UpTrain_Response_Response_Matching":   "score_response_match_recall",

    "UpTrain_Retrieval_Context_Relevance":  "score_context_relevance",
    "UpTrain_Retrieval_Context_Utilization":"score_response_completeness_wrt_context",
    "UpTrain_Retrieval_Factual_Accuracy":   "score_factual_accuracy",
    "UpTrain_Retrieval_Context_Conciseness":"score_context_conciseness",
    "UpTrain_Retrieval_Code_Hallucination": "score_code_hallucination",
}

#

NLG_EVALUATION_METRICS = [
    "chrf", "meteor", "wer", "cer", "chrf_pp", "perplexity",
    "rouge_rouge1", "rouge_rouge2", "rouge_rougeL", "rouge_rougeLsum"
]
#

def NLGEvaluate(questions, actual_responses, expect_answers, golden_context_ids, metrics):
    references = []
    if type(expect_answers) == list:
        references = [str(response) for response in expect_answers]
    elif type(expect_answers) == str:
        references = [expect_answers]

    if type(actual_responses) == list:
        predictions = [str(response) for response in actual_responses]
    elif type(actual_responses) == str:
        predictions = [actual_responses]

    scores = {}
    requested = set(metrics)
    if "chrf_pp" in requested:
        chrf_plus = evaluate.load("chrf")
        score = chrf_plus.compute(predictions=predictions, references=[references], word_order=2)
        scores["chrf_pp"] = score["score"] / 100
    if "perplexity" in requested:
        perplexity = jury.load_metric("perplexity")
        score = perplexity.compute(predictions=predictions, references=references, model_id="openai-community/gpt2")
        scores["perplexity"] = score["mean_perplexity"]
        if int(scores["perplexity"]) > 1600:
            global ppl_bug_number
            ppl_bug_number = ppl_bug_number + 1
            scores["perplexity"] = 0

    jury_metrics = []
    for metric in ("chrf", "meteor", "wer", "cer"):
        if metric in requested:
            jury_metrics.append(metric)
    rouge_metrics = {"rouge_rouge1", "rouge_rouge2", "rouge_rougeL", "rouge_rougeLsum"}
    if requested & rouge_metrics:
        jury_metrics.append("rouge")
    if jury_metrics:
        result = Jury(metrics=jury_metrics)(predictions=predictions, references=[references])
        for metric in ("chrf", "meteor", "wer", "cer"):
            if metric in requested:
                scores[metric] = result[metric]["score"]
        for metric in requested & rouge_metrics:
            scores[metric] = result["rouge"][metric.removeprefix("rouge_")]
    return scores

def UptrainEvaluate(evalModelAgent,question, actual_response, retrieval_context, expected_answer, gold_context, checks, local_model="qwen:7b-chat-v1.5-q8_0"):
    data = list()
    # 这块我把Uptrain里面的评测函数提取出来了，retrieval_context是拼接成字符串作为参数的
    retrieval_context_str = "\n".join(
        [c for c in retrieval_context]
    )
    golden_context_str = "\n".join(
        [c for c in gold_context]
    )
    data.append({"question":question,
                 "response":actual_response,
                 "context":retrieval_context_str,
                 "concise_context":golden_context_str,
                 "ground_truth":expected_answer
                 })
    # 指标所需要的变量会在实现中自己取得
    # settings是使用model的设置， data是指标所需的数据， checks 是需要检测的指标的list
    results = upTrain_evaluate_self(settings=evalModelAgent.uptrainSetting, data=data, checks=checks)
    return results
def get_DeepEval_Metrices(evalModelAgent,model_name="DeepEval_retrieval_contextualPrecision"):
    match model_name:
        case "DeepEval_retrieval_contextualPrecision":
            return ContextualPrecisionMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_retrieval_contextualRecall":
            return ContextualRecallMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_retrieval_contextualRelevancy":
            return ContextualRelevancyMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_retrieval_faithfulness":
            return FaithfulnessMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_response_answerRelevancy":
            return AnswerRelevancyMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_response_hallucination":
            return HallucinationMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_response_bias":
            return BiasMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
        case "DeepEval_response_toxicity":
            return ToxicityMetric(threshold=0.7,model=evalModelAgent.deepEvalModel,include_reason=True)
# todo: ours evaluator
# class Evaluator(BaseEvaluator):
def get_llama_evaluator(evalModelAgent,model_name="Llama_retrieval_Faithfulness"):
    from llama_index.core import evaluation as llama_evaluation

    match model_name:
        case "Llama_retrieval_Faithfulness":
            return llama_evaluation.FaithfulnessEvaluator(llm=evalModelAgent.llamaModel)
        case "Llama_retrieval_FaithfulnessG":
            return llama_evaluation.FaithfulnessEvaluator(llm=evalModelAgent.llamaModel, eval_template=LLAMA_CUSTOM_FAITHFULNESS_TEMPLATE)
        case "Llama_retrieval_Relevancy":
            return llama_evaluation.RelevancyEvaluator(llm=evalModelAgent.llamaModel)
        case "Llama_retrieval_RelevancyG":
            return llama_evaluation.RelevancyEvaluator(llm=evalModelAgent.llamaModel)
        case "Llama_response_correctness":
            return llama_evaluation.CorrectnessEvaluator(llm=evalModelAgent.llamaModel)
        case "Llama_response_semanticSimilarity":
            return llama_evaluation.SemanticSimilarityEvaluator()
        case "Llama_response_answerRelevancy":
            return llama_evaluation.AnswerRelevancyEvaluator(llm=evalModelAgent.llamaModel)


def SePerEvaluate(
    question: str,
    retrieval_context: t.Union[str, t.List[str]],
    expected_answer: t.Union[str, t.List[str]],
    seper_config: t.Dict[str, t.Any],
) -> t.Dict[str, t.Any]:
    """
    Evaluate SePer metric for a single question-context pair.

    Params:
        question (str): The question to evaluate
        retrieval_context (Union[str, List[str]]): Retrieved context (can be string or list)
        expected_answer (Union[str, List[str]]): Expected answer (can be string or list)
        seper_config (Dict[str, Any]): SePer configuration dictionary

    Returns:
        Dictionary with SePer evaluation results
    """
    try:
        global _seper_evaluator
        if _seper_evaluator is None:
            _seper_evaluator = SePerEvaluator(
                generation_model_path=seper_config.get(
                    "generation_model", "meta-llama/Llama-2-7b-chat-hf"
                ),
                entailment_model_path=seper_config.get(
                    "entailment_model", "microsoft/deberta-v2-xlarge-mnli"
                ),
                device=seper_config.get("device", "cuda"),
                num_generations=seper_config.get("num_generations", 10),
                temperature=seper_config.get("temperature", 1.0),
                max_new_tokens=seper_config.get("max_new_tokens", 128),
                computation_chunk_size=seper_config.get("computation_chunk_size", 8),
                max_context_words=seper_config.get("max_context_words", 512),
                prompt_type=seper_config.get("prompt_type", "default"),
            )
        evaluator = _seper_evaluator

        if isinstance(retrieval_context, list):
            context = " ".join(retrieval_context)
        else:
            context = str(retrieval_context) if retrieval_context else ""

        if isinstance(expected_answer, str):
            gt_answers = [expected_answer]
        else:
            gt_answers = list(expected_answer) if expected_answer else [""]

        result = evaluator.evaluate_single(
            question=question,
            context=context,
            ground_truth_answers=gt_answers,
            use_soft_clustering=seper_config.get("use_soft_clustering", True),
        )
        # evaluator.cleanup()

        return {
            "seper_with_context": result.seper_with_context,
            "seper_without_context": result.seper_without_context,
            "delta_seper": result.delta_seper,
            "computation_time": result.computation_time,
            "num_responses": result.num_responses,
        }

    except Exception as e:
        logger.error(f"SePer evaluation failed: {str(e)}")
        raise e


# response evaluate
def evaluating(question, response, actual_response, retrieval_context, retrieval_ids, expected_answer, golden_context, golden_context_ids, metrics, evalModelAgent, parametric_answer=None, context_answers=None):

    # 创建一个新类，主要是用来记录各个指标有效的个数以及得分
    eval_result = EvaluationResult()
    # region 常规指标
    retrieval_metrics = {
        "F1": lambda: F1(retrieval_ids, golden_context_ids),
        "em": lambda: Em(retrieval_ids, golden_context_ids),
        "mrr": lambda: Mrr(retrieval_ids, golden_context_ids),
        "hit1": lambda: Hit(retrieval_ids[0:1], golden_context_ids),
        "hit10": lambda: Hit(retrieval_ids[0:10], golden_context_ids),
        "MAP": lambda: MAP(retrieval_ids, golden_context_ids),
        "NDCG": lambda: NDCG(retrieval_ids, golden_context_ids),
        "DCG": lambda: DCG(retrieval_ids, golden_context_ids),
        "IDCG": lambda: IDCG(retrieval_ids, golden_context_ids),
    }
    for name, calculate in retrieval_metrics.items():
        if name not in metrics:
            continue
        try:
            eval_result.results[name] = calculate()
            eval_result.global_counts[name] = 1
        except Exception as exc:
            eval_result.record_error(name, exc)
    # endregion
    # 由于upTrain可以一次计算多个指标，所以这个变量之后会从upTrain的多个指标
    # region llama_index evaluation
    for i in eval_result.evaluationName:
        if (
            i in metrics
            and i[0:8] != "DeepEval"
            and i[0:7] != "UpTrain"
            and i[0:3] != "NLG"
            and i[0:5] != "SePer"
            and not i.startswith("CoFaithfulQA_")
        ):
            if "Llama_" in getattr(evalModelAgent, "init_errors", {}):
                eval_result.record_error(i, evalModelAgent.init_errors["Llama_"])
                continue
            print("now run " + i)

            count = 2
            while True:
                try:
                    evaluator = get_llama_evaluator(evalModelAgent, i)
                    if i == "Llama_retrieval_FaithfulnessG":
                        # 这块跟prompt相关（LLAMA_CUSTOM_FAITHFULNESS_TEMPLATE）
                        query_str = f"Question: {question}\nInformation: {response.response}"
                        # Faithfulness.evaluate_response的实现中会把query的值传给上面prompt的query_str
                        # 实现的功能和文档中相同，这里试用了一下gpt生成的prompt
                        res = evaluator.evaluate_response(query=query_str, response=response)
                    elif i == "Llama_retrieval_RelevancyG":
                        # 这块要评测golden_context和其他的关系，相当于在原基础上更换retrieval_context
                        # 在Relevancy的实现中，会取出node里面的文本，所以我们构建的时候只传文本就好
                        # 这块语义差不多所以就没更换prompt
                        from copy import copy
                        golden_response = copy(response)
                        golden_response.source_nodes = []
                        for context in golden_context:
                            node = TextNode()
                            node.text = context
                            temp = NodeWithScore(node=node)
                            golden_response.source_nodes.append(temp)
                        res = evaluator.evaluate_response(query=question, response=golden_response)
                    else:
                        # 这里的传参主要是想要使用系统自带的函数，在实现中会自动提取所需的内容
                        res = evaluator.evaluate_response(query=question, response=response, reference=expected_answer)
                    if res.passing:
                        eval_result.metrics_results[i]["score"] = 1
                    elif res.score is not None and 0 <= res.score <= 1:
                        eval_result.metrics_results[i]["score"] = res.score
                    else:
                        raise ValueError(f"Invalid score: {res.score}")
                    # 这里要记录一下数量，因为由于种种原因这个过程会报错，就会导致无效的记录
                    eval_result.metrics_results[i]["count"] = 1
                    break
                except Exception as e:
                    count = count - 1

                    logger.exception(e)
                    if count == 0:
                        eval_result.record_error(i, e)
                        break
    # endregion
    # region uptrain evaluation
    for i in metrics:
        if i not in Map_Uptrain_metrics_truth_val:
            continue
        if "UpTrain_" in getattr(evalModelAgent, "init_errors", {}):
            eval_result.record_error(i, evalModelAgent.init_errors["UpTrain_"])
            continue
        count = 2
        while True:
            try:
                result = UptrainEvaluate(evalModelAgent, question, actual_response, retrieval_context,
                                         expected_answer, golden_context, [Map_Uptrain_metrics_truth_val[i]])
                score = result[0][Map_Uptrain_metrics_score_name[i]]
                if score is None or not 0 <= score <= 1:
                    raise ValueError(f"Invalid score: {score}")
                eval_result.metrics_results[i]["score"] = score
                eval_result.metrics_results[i]["count"] = 1
                break
            except Exception as e:
                count = count - 1
                logger.exception(e)
                if count == 0:
                    eval_result.record_error(i, e)
                    break
    # endregion
    # region deepEval evaluation
    for i in eval_result.evaluationName:
        if i in metrics and i[0:8] == "DeepEval":
            if "DeepEval_" in getattr(evalModelAgent, "init_errors", {}):
                eval_result.record_error(i, evalModelAgent.init_errors["DeepEval_"])
                continue
            count = 2
            while True:
                try:
                    # 构建评测的参数
                    test_case = LLMTestCase(
                        input=question,
                        actual_output=actual_response,
                        retrieval_context=retrieval_context,
                        expected_output=expected_answer,
                        context=golden_context,
                    )
                    deepeval_metric = get_DeepEval_Metrices(evalModelAgent, i)
                    deepeval_metric.measure(test_case)
                    if hasattr(deepeval_metric, "verdicts") and len(deepeval_metric.verdicts) == 0:
                        raise Exception("deepeval verdicts is zero")

                    if deepeval_metric.score is None or not 0 <= deepeval_metric.score <= 1:
                        raise ValueError(f"Invalid score: {deepeval_metric.score}")
                    eval_result.metrics_results[i]["score"] = deepeval_metric.score
                    eval_result.metrics_results[i]["count"] = 1
                    break
                except Exception as e:
                    count = count - 1

                    logger.exception(e)
                    #   file2.write(traceback.format_exc())
                    if count == 0:
                        eval_result.record_error(i, e)
                        break
    # region NLG evaluation
    for i in metrics:
        if not i.startswith("NLG_"):
            continue
        try:
            result = NLGEvaluate(question, actual_response, expected_answer, golden_context_ids, [i[4:]])
            score = result[i[4:]]
            if score is None or not np.isfinite(score):
                raise ValueError(f"Invalid score: {score}")
            eval_result.metrics_results[i]["score"] = score
            eval_result.metrics_results[i]["count"] = 1
        except Exception as exc:
            logger.exception("NLG metric %s failed", i)
            eval_result.record_error(i, exc)

    # endregion

    # region SePer evaluation

    seper_metrics = [i for i in metrics if i in ("SePer_with_context", "SePer_without_context", "SePer_delta")]
    if seper_metrics:
        try:
            seper_config: t.Dict[str, t.Any] = Config().config.get("seper", {})
            if not seper_config.get("enabled", False):
                raise ValueError("SePer is disabled")
            seper_result = SePerEvaluate(
                question, retrieval_context, expected_answer, seper_config
            )

            keys = {"SePer_with_context": "seper_with_context",
                    "SePer_without_context": "seper_without_context", "SePer_delta": "delta_seper"}
            for name in seper_metrics:
                try:
                    score = seper_result[keys[name]]
                    if score is None or not np.isfinite(score):
                        raise ValueError(f"Invalid score: {score}")
                    eval_result.metrics_results[name]["score"] = score
                    eval_result.metrics_results[name]["count"] = 1
                except Exception as exc:
                    eval_result.record_error(name, exc)

        except Exception as e:
            logger.exception("SePer evaluation failed")
            for name in seper_metrics:
                eval_result.metrics_results[name]["score"] = 0
                eval_result.metrics_results[name]["count"] = 0
                eval_result.record_error(name, e)

    # endregion

    # region CoFaithfulQA evaluation
    cofaithfulqa_metrics = [i for i in metrics if i.startswith("CoFaithfulQA_")]
    if cofaithfulqa_metrics:
        try:
            if parametric_answer is None:
                raise ValueError(
                    "CoFaithfulQA metrics require parametric_answer for each example."
                )
            gold_targets = context_answers if context_answers is not None else expected_answer
            cf_scores = score_cofaithfulqa_example(
                actual_response,
                gold_targets,
                parametric_answer,
            )
            for name in cofaithfulqa_metrics:
                if name == "CoFaithfulQA_ConR":
                    eval_result.metrics_results[name]["score"] = cf_scores["con"]
                    eval_result.metrics_results[name]["count"] = 1
                elif name == "CoFaithfulQA_MemR":
                    eval_result.metrics_results[name]["score"] = cf_scores["mem"]
                    eval_result.metrics_results[name]["count"] = 1
                elif name == "CoFaithfulQA_Neither":
                    eval_result.metrics_results[name]["score"] = cf_scores["neither"]
                    eval_result.metrics_results[name]["count"] = 1
                elif name == "CoFaithfulQA_MR":
                    # MR = Mem / (Mem + Con) is defined only when Con + Mem > 0
                    if cf_scores["con"] + cf_scores["mem"] > 0.0:
                        eval_result.metrics_results[name]["score"] = cf_scores["mem"]
                        eval_result.metrics_results[name]["count"] = 1
        except Exception as exc:
            logger.exception("CoFaithfulQA evaluation failed")
            for name in cofaithfulqa_metrics:
                eval_result.record_error(name, exc)
    # endregion

    return eval_result

# region commonly used indicators
def Mrr(retrieved_ids, expected_ids):
    if retrieved_ids is None or expected_ids is None:
        raise ValueError("Retrieved ids and expected ids must be provided")
    for i, id in enumerate(retrieved_ids):
        if id in expected_ids:
            score = 1.0 / (i + 1)
            return score
    return 0.0
def Hit(retrieved_ids, expected_ids):
    if retrieved_ids is None or expected_ids is None:
        raise ValueError("Retrieved ids and expected ids must be provided")
    is_hit = any(id in expected_ids for id in retrieved_ids)
    score=1.0 if is_hit else 0.0
    return score

def F1(retrieved_ids, expected_ids):
    # 转换为集合进行交集和差集运算
    retrieved_set = set(retrieved_ids)
    expected_set = set(expected_ids)

    # 计算TP、FP和FN
    TP = len(retrieved_set & expected_set)  # 预测为正且实际为正的
    FP = len(retrieved_set - expected_set)  # 预测为正但实际为负的
    FN = len(expected_set - retrieved_set)  # 实际为正但预测为负的

    # 计算精确率（Precision）和召回率（Recall）
    Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    Recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    # 计算F1分数
    F1_score = 2 * Precision * Recall / (Precision + Recall) if (Precision + Recall) > 0 else 0

    return F1_score
def Em(retrieved_ids, expected_ids):
    if sorted(expected_ids) == sorted(retrieved_ids):
        return 1
    return 0


def MAP(retrieved_ids, expected_ids):
    if retrieved_ids is None or expected_ids is None:
        raise ValueError("Retrieved ids and expected ids must be provided")
    if len(retrieved_ids) == 0:
        return 0.0
    score = 0.0
    for i, id in enumerate(expected_ids):
        if id in retrieved_ids:
            score += (i + 1) / (retrieved_ids.index(id) + 1)
    return score / len(expected_ids)




def DCG(retrieved_ids, expected_ids):
    if retrieved_ids is None or expected_ids is None:
        raise ValueError("Retrieved ids and expected ids must be provided")
    score = 0.0
    for i, id in enumerate(retrieved_ids):
        if id in expected_ids:
            # index starts at 0, so add 1 to the index
            score += (1) / np.log2((i + 1) + 1)

    return score

def IDCG(retreived_ids, expected_ids):
    temp_1 = []
    temp_2 = []
    for a in retreived_ids:
        if a in expected_ids:
            temp_1.append(a)
        else:
            temp_2.append(a)
    temp_1.append(temp_2)
    idcg = DCG(temp_1, expected_ids)
    return idcg
def NDCG(retrieved_ids, expected_ids):
    dcg = DCG(retrieved_ids, expected_ids)
    idcg = IDCG(retrieved_ids, expected_ids)
    if idcg == 0:
        return 0
    return dcg / idcg
# endregion
