import os
import hashlib
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core import Settings, PromptTemplate
from ..llms import get_llm
from ..index import get_index, load_persisted_index
from ..eval.evaluate_rag import evaluating
from ..embs.embedding import get_embedding
from ..data.qa_loader import get_qa_dataset
from ..config import Config
from ..retrievers.retriever import get_retriver, query_expansion, response_synthesizer
import warnings
from ..eval.evaluate_rag import EvaluationResult
from ..eval.EvalModelAgent import EvalModelAgent
from ..process.postprocess_rerank import get_postprocessor
from ..process.query_transform import transform_and_query
import random
import numpy as np
import torch
from ..sim_rag import run_simrag
from ..self_rag import SelfRAGPipeline
from llama_index.core.schema import NodeWithScore, TextNode
from ..adaptive_rag.engine import AdaptiveRAG
from ..open_rag import OpenRAGPipeline
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_index_persist_dir(cfg):
    embedding_id = cfg.embeddings
    if getattr(cfg, "embedding_type", "local") == "openai":
        api_base = (getattr(cfg, "embedding_api_base", "") or "").rstrip("/")
        provider_id = hashlib.sha256(api_base.encode("utf-8")).hexdigest()[:10]
        embedding_id = f"openai-{provider_id}-{embedding_id.replace('/', '_')}"
    return (
        f"{cfg.persist_dir}-{cfg.dataset}-{embedding_id}-"
        f"{cfg.split_type}-{cfg.chunk_size}"
    )


def configure_embedding_model(cfg):
    embeddings = get_embedding(
        cfg.embeddings,
        cfg.embed_batch_size,
        embedding_type=getattr(cfg, "embedding_type", "local"),
        api_key=getattr(cfg, "embedding_api_key", None),
        api_base=getattr(cfg, "embedding_api_base", None),
    )
    Settings.chunk_size = cfg.chunk_size
    Settings.embed_model = embeddings
    return embeddings


def load_index(persist_dir, progress_callback=None):
    cfg = Config()
    if progress_callback:
        progress_callback({"phase": "loading_model", "completed": 0, "total": 1, "progress": 0.05})
    configure_embedding_model(cfg)
    if progress_callback:
        progress_callback({"phase": "model_ready", "completed": 0, "total": 1, "progress": 0.15})
    return load_persisted_index(
        persist_dir,
        split_type=cfg.split_type,
        progress_callback=progress_callback,
    )

def build_index(documents, progress_callback=None):
    cfg = Config()
    if progress_callback:
        progress_callback({"phase": "loading_model", "completed": 0, "total": 0, "progress": 0.02})
    # Index construction only needs the embedding model. The generation model
    # is initialized later when the query engine is built.
    configure_embedding_model(cfg)
    if progress_callback:
        progress_callback({"phase": "model_ready", "completed": 0, "total": 0, "progress": 0.08})

    # pip install llama-index-embeddings-langchain

    # Keep the configured base directory stable across repeated builds.
    # Mutating cfg.persist_dir here used to append the suffix again on every run.
    persist_dir = get_index_persist_dir(cfg)

    semantic_setting={
        "buffer_size":cfg.buffer_size,
        "include_metadata":cfg.include_metadata,
        "include_prev_next_rel":cfg.include_prev_next_rel,
        "breakpoint_percentile_threshold":cfg.breakpoint_percentile_threshold
    }
    index, hierarchical_storage_context = get_index(documents, persist_dir, split_type=cfg.split_type,
                                                    chunk_size=cfg.chunk_size,chunk_overlap=cfg.chunk_overlap,
                                                    chunk_sizes=cfg.chunk_sizes,semantic_setting=semantic_setting, window_size=cfg.window_size,
                                                    progress_callback=progress_callback)


    return index, hierarchical_storage_context

def build_query_engine(index, hierarchical_storage_context, use_async=False):
    cfg = Config()
    Settings.llm = get_llm(cfg.llm)
    query_engine = RetrieverQueryEngine(
        retriever=get_retriver(cfg.retriever, index, hierarchical_storage_context=hierarchical_storage_context,cfg=cfg),
        response_synthesizer=response_synthesizer(cfg.responce_synthsizer),
        node_postprocessors=[get_postprocessor(cfg)]
    )

    text_qa_template_str = cfg.text_qa_template_str
    text_qa_template = PromptTemplate(text_qa_template_str)

    refine_template_str = cfg.refine_template_str
    refine_template = PromptTemplate(refine_template_str)

    query_engine.update_prompts({"response_synthesizer:text_qa_template": text_qa_template,
                                "response_synthesizer:refine_template": refine_template})
    # query_engine = query_expansion([query_engine], query_number=4, similarity_top_k=10)
    query_engine = RetrieverQueryEngine.from_args(query_engine, use_async=use_async)

    return query_engine


def eval_cli(qa_dataset, query_engine):
    cfg = Config()
    true_num = 0
    all_num = 0
    evaluateResults = EvaluationResult(metrics=cfg.metrics)
    evalAgent = EvalModelAgent(cfg)
    if cfg.experiment_1:
        if len(qa_dataset) < cfg.test_init_total_number_documents:
            warnings.filterwarnings('default')
            warnings.warn("使用的数据集长度大于数据集本身的最大长度，请修改。 本轮代码无法运行", UserWarning)
    else:
        cfg.test_init_total_number_documents = cfg.n
    test_data = qa_dataset['test_data']
    parametric_answers = test_data.get('parametric_answer')
    all_answers = test_data.get('answers')
    for idx, (question, expected_answer, golden_context, golden_context_ids) in enumerate(zip(
            test_data['question'][:cfg.test_init_total_number_documents],
            test_data['expected_answer'][:cfg.test_init_total_number_documents],
            test_data['golden_context'][:cfg.test_init_total_number_documents],
            test_data['golden_context_ids'][:cfg.test_init_total_number_documents]
    )):
        response = transform_and_query(question, cfg, query_engine)
        # 返回node节点
        retrieval_ids = []
        retrieval_context = []
        for source_node in response.source_nodes:
            retrieval_ids.append(source_node.metadata['id'])
            retrieval_context.append(source_node.get_content())
        actual_response = response.response
        eval_kwargs = {}
        if parametric_answers is not None and idx < len(parametric_answers):
            eval_kwargs["parametric_answer"] = parametric_answers[idx]
        if all_answers is not None and idx < len(all_answers):
            eval_kwargs["context_answers"] = all_answers[idx]
        eval_result = evaluating(question, response, actual_response, retrieval_context, retrieval_ids,
                                 expected_answer, golden_context, golden_context_ids, evaluateResults.metrics,
                                 evalAgent, **eval_kwargs)
        evaluateResults.add(eval_result)
        all_num = all_num + 1
        evaluateResults.print_results()
        print("总数：" + str(all_num))
    return evaluateResults

def eval_self_rag(qa_dataset):
    cfg = Config()
    try:
        index, hierarchical_storage_context = build_index(qa_dataset['documents'])
        external_retriever = get_retriver(cfg.retriever, index, hierarchical_storage_context=hierarchical_storage_context, cfg=cfg)
    except Exception as e:
        warnings.warn(f"Failed to build standard retriever for Self-RAG; fallback to internal retriever. Error: {e}")
        external_retriever = None

    pipeline = SelfRAGPipeline(cfg, external_retriever=external_retriever)
    evaluateResults = EvaluationResult(metrics=cfg.metrics)
    evalAgent = EvalModelAgent(cfg)

    class _SelfRAGResponseAdapter:
        def __init__(self, answer, retrieved_docs):
            self.response = answer
            self.source_nodes = []
            for d in retrieved_docs:
                node = TextNode(text=d.get("text", ""), metadata={"id": d.get("id", str(d.get("rank", 0)))})
                self.source_nodes.append(NodeWithScore(node=node, score=d.get("score", 1.0)))

    total = cfg.test_init_total_number_documents if not cfg.experiment_1 else min(
        cfg.test_init_total_number_documents, len(qa_dataset['test_data']['question'])
    )

    for q_idx, (question, expected_answer, golden_context, golden_context_ids) in enumerate(zip(
            qa_dataset['test_data']['question'][:total],
            qa_dataset['test_data']['expected_answer'][:total],
            qa_dataset['test_data']['golden_context'][:total],
            qa_dataset['test_data']['golden_context_ids'][:total]
    )):
        out = pipeline.query(question)
        retrieved_docs = out.get("retrieved_documents", []) or []
        adapter = _SelfRAGResponseAdapter(out.get("response", ""), retrieved_docs)
        retrieval_ids = [d.get("id", str(i)) for i, d in enumerate(retrieved_docs)]
        retrieval_context = [d.get("text", "") for d in retrieved_docs]
        actual_response = out.get("response", "")
        eval_result = evaluating(question, adapter, actual_response, retrieval_context, retrieval_ids,
                                 expected_answer, golden_context, golden_context_ids, evaluateResults.metrics,
                                 evalAgent)
        evaluateResults.add(eval_result)
        evaluateResults.print_results()
    return evaluateResults
def eval_adaptive_rag(qa_dataset, index):
    cfg = Config()

    engine = AdaptiveRAG(index=index, config=cfg)
    evaluateResults = EvaluationResult(metrics=cfg.metrics)
    evalAgent = EvalModelAgent(cfg)

    class _AdaptiveAdapter:
        def __init__(self, underlying):
            self.response = getattr(underlying, "response", getattr(underlying, "text", ""))
            self.source_nodes = getattr(underlying, "source_nodes", [])

    total = cfg.test_init_total_number_documents if not cfg.experiment_1 else min(
        cfg.test_init_total_number_documents, len(qa_dataset['test_data']['question'])
    )

    for question, expected_answer, golden_context, golden_context_ids in zip(
            qa_dataset['test_data']['question'][:total],
            qa_dataset['test_data']['expected_answer'][:total],
            qa_dataset['test_data']['golden_context'][:total],
            qa_dataset['test_data']['golden_context_ids'][:total]
    ):
        out = engine.query(question)
        underlying = out.get("response_obj")
        adapter = _AdaptiveAdapter(underlying)
        retrieval_ids = []
        retrieval_context = []
        for node_with_score in adapter.source_nodes:
            try:
                retrieval_ids.append(node_with_score.node.metadata.get('id'))
                retrieval_context.append(node_with_score.node.get_content())
            except Exception:
                pass
        actual_response = adapter.response
        eval_result = evaluating(question, adapter, actual_response, retrieval_context, retrieval_ids,
                                 expected_answer, golden_context, golden_context_ids, evaluateResults.metrics,
                                 evalAgent)
        evaluateResults.add(eval_result)
        evaluateResults.print_results()
    return evaluateResults

def eval_open_rag(qa_dataset):
    cfg = Config()

    try:
        index, hierarchical_storage_context = build_index(qa_dataset['documents'])
        external_retriever = get_retriver(cfg.retriever, index, hierarchical_storage_context=hierarchical_storage_context, cfg=cfg)

    except Exception as e:
        warnings.warn(f"Failed to build standard retriever for Open-RAG; fallback to internal/no retriever. Error: {e}")
        external_retriever = None

    pipeline = OpenRAGPipeline(cfg, external_retriever=external_retriever)
    evaluateResults = EvaluationResult(metrics=cfg.metrics)
    evalAgent = EvalModelAgent(cfg)

    class _OpenRAGResponseAdapter:
        def __init__(self, answer, retrieved_docs):
            self.response = answer
            self.source_nodes = []
            for i, d in enumerate(retrieved_docs):
                node = TextNode(
                    text=d.get("text", ""),
                    metadata={"id": d.get("id", str(i)),
                              "title": d.get("title", "")          
                    }
                )
                self.source_nodes.append(
                    NodeWithScore(node=node, score=float(d.get("score", 0.0) or 0.0))
                )

    total = cfg.test_init_total_number_documents if not cfg.experiment_1 else min(
        cfg.test_init_total_number_documents, len(qa_dataset['test_data']['question'])
    )

    for question, expected_answer, golden_context, golden_context_ids in zip(
            qa_dataset['test_data']['question'][:total],
            qa_dataset['test_data']['expected_answer'][:total],
            qa_dataset['test_data']['golden_context'][:total],
            qa_dataset['test_data']['golden_context_ids'][:total]
    ):
        
        out = pipeline.query(question)
        retrieved_docs = out.get("retrieved_documents", []) or []

        actual_response = out.get("response", "") or out.get("raw_response", "")
        adapter = _OpenRAGResponseAdapter(actual_response, retrieved_docs)

        retrieval_ids = [d.get("id", str(i)) for i, d in enumerate(retrieved_docs)]
        retrieval_context = [d.get("text", "") for d in retrieved_docs]

        eval_result = evaluating(
            question, adapter, actual_response, retrieval_context, retrieval_ids,
            expected_answer, golden_context, golden_context_ids, evaluateResults.metrics,
            evalAgent
        )
        evaluateResults.add(eval_result)
        evaluateResults.print_results()

    return evaluateResults
    
def run(cli=True, custom_dataset=None):

    seed_everything(42)
    cfg = Config()
    if cfg.dataset_type == 'local':
        print('Using local dataset')
        qa_dataset = get_qa_dataset(cfg.dataset, cfg.dataset_path)
    else:
        print('Using huggingface dataset')
        qa_dataset = get_qa_dataset(cfg.dataset)

    enabled_orchestrators = []
    if cfg.config.get("self_rag", {}).get("enabled", False):
        enabled_orchestrators.append("self_rag")
    if cfg.config.get("adaptive_rag", {}).get("enabled", False):
        enabled_orchestrators.append("adaptive_rag")
    if cfg.config.get("open_rag", {}).get("enabled", False):
        enabled_orchestrators.append("open_rag")
    if cfg.config.get("sim_rag", {}).get("enabled", False):
        enabled_orchestrators.append("sim_rag")

    if len(enabled_orchestrators) > 1:
        raise ValueError(f"Only one orchestrator can be enabled, got: {enabled_orchestrators}")


    if cfg.config.get("self_rag", {}).get("enabled", False):
        if cli:
            return eval_self_rag(qa_dataset)
        else:
            return None, qa_dataset

    if cfg.config.get("adaptive_rag", {}).get("enabled", False):
        index, hierarchical_storage_context = build_index(qa_dataset['documents'])
        if cli:
            return eval_adaptive_rag(qa_dataset, index)
        else:
            adaptive_engine = AdaptiveRAG(index=index, config=cfg)
            return adaptive_engine, qa_dataset

    if cfg.config.get("open_rag", {}).get("enabled", False):
        if cli:
            return eval_open_rag(qa_dataset)
        else:
            index, hierarchical_storage_context = build_index(qa_dataset['documents'])
            external_retriever = get_retriver(
                cfg.retriever, index,
                hierarchical_storage_context=hierarchical_storage_context, cfg=cfg
            )
            openrag_engine = OpenRAGPipeline(cfg, external_retriever=external_retriever)
            return openrag_engine, qa_dataset

    # If Sim-RAG is enabled (nested section), use its inference pipeline instead of the standard RetrieverQueryEngine
    sim_rag_cfg = cfg.config.get('sim_rag', {}) if hasattr(cfg, 'config') else {}
    if bool(sim_rag_cfg.get('enabled', False)):
        evaluateResults = EvaluationResult(metrics=cfg.metrics)
        evalAgent = EvalModelAgent(cfg)
        # Build embeddings/index once to speed up retrieval within Sim-RAG
        index, hierarchical_storage_context = build_index(qa_dataset['documents'])
        retriever = get_retriver(cfg.retriever, index, hierarchical_storage_context=hierarchical_storage_context, cfg=cfg)
        # Iterate questions and call Sim-RAG
        limit = cfg.test_init_total_number_documents if cfg.experiment_1 else cfg.n
        for question, expected_answer, golden_context, golden_context_ids in zip(
                qa_dataset['test_data']['question'][:limit],
                qa_dataset['test_data']['expected_answer'][:limit],
                qa_dataset['test_data']['golden_context'][:limit],
                qa_dataset['test_data']['golden_context_ids'][:limit]
        ):
            sim_out = run_simrag(question, retriever=retriever, cfg=cfg)
            actual_response = sim_out["response"]
            retrieval_context = sim_out["retrieved_texts"]
            retrieval_ids = sim_out["retrieved_ids"]
            # Build a lightweight response-like object to satisfy evaluators that expect .response and .source_nodes
            class _Resp:
                def __init__(self, text, texts):
                    self.response = text
                    from llama_index.core.schema import TextNode, NodeWithScore
                    self.source_nodes = [NodeWithScore(node=TextNode(text=t)) for t in texts]
            response = _Resp(actual_response, retrieval_context)
            eval_result = evaluating(question, response, actual_response, retrieval_context, retrieval_ids,
                                     expected_answer, golden_context, golden_context_ids, evaluateResults.metrics,
                                     evalAgent)
            evaluateResults.add(eval_result)
            evaluateResults.print_results()
        return evaluateResults
    else:
        index, hierarchical_storage_context = build_index(qa_dataset['documents'])
        query_engine = build_query_engine(index, hierarchical_storage_context)
        if cli:
            evaluateResults = eval_cli(qa_dataset, query_engine)
            return evaluateResults
        else:
            return query_engine, qa_dataset





if __name__ == '__main__':
    run()
    print('Success')
