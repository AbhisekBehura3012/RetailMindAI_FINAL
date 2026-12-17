"""
Day 20 - Advanced RAG: Hybrid Retrieval, Cross-Encoder Re-ranking, and RAGAS Evaluation.
"""

import json
import os
from pathlib import Path
import pandas as pd
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, Faithfulness
from sentence_transformers import CrossEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = BASE_DIR / "vector_store" / "day18_faiss"
OUTPUT_DIR = BASE_DIR / "output"
RESULTS_FILE = OUTPUT_DIR / "day20_rag_evaluation.csv"
CONFIG_FILE = OUTPUT_DIR / "day20_best_config.txt"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.8-flash"

TOP_K = 5
CANDIDATE_K = 10
RELEVANCE_THRESHOLD = 0.30

EVALUATION_QUESTIONS = [
    {
        "question": "What is the usage and season of Basics Men Blue Checked Shirt?",
        "reference": "The usage is Casual and the season is Summer.",
    },
    {
        "question": "What is the category of Basics Men Blue Shirt?",
        "reference": "The product category is Shirts.",
    },
    {
        "question": "Which blue casual shirts for men are available?",
        "reference": "Basics Men Blue Checked Shirt and Basics Men Blue Shirt are available.",
    },
    {
        "question": "What is the product ID of Basics Men Blue Checked Shirt?",
        "reference": "The product ID is 41610.",
    },
]


def load_components():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = FAISS.load_local(str(VECTOR_DB_PATH), embeddings, allow_dangerous_deserialization=True)
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.2)
    reranker = CrossEncoder(RERANKER_MODEL)
    print("FAISS database and models loaded successfully!")
    return embeddings, vector_store, llm, reranker


def vector_retrieval(vector_store, question):
    results = vector_store.similarity_search_with_relevance_scores(question, k=TOP_K)
    return [doc for doc, score in results if score >= RELEVANCE_THRESHOLD]


def hybrid_retrieval(vector_store, bm25_retriever, question):
    keyword_docs = bm25_retriever.invoke(question)
    vector_docs = vector_store.similarity_search(question, k=CANDIDATE_K)

    combined_docs = []
    seen_content = set()
    for doc in keyword_docs + vector_docs:
        if doc.page_content not in seen_content:
            combined_docs.append(doc)
            seen_content.add(doc.page_content)
    return combined_docs


def rerank_documents(reranker, question, documents):
    if not documents:
        return []
    scores = reranker.predict([[question, doc.page_content] for doc in documents])
    ranked_docs = sorted(zip(documents, scores), key=lambda item: item[1], reverse=True)
    return [doc for doc, _ in ranked_docs[:TOP_K]]


ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are the RetailMind AI assistant. Answer using only the supplied context. "
        "Do not use outside knowledge or invent information. "
        "If the answer is not present in the context, clearly say that you do not have enough information.",
    ),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])


def generate_answer(llm, question, documents):
    if not documents:
        return "I don't have enough information to answer this question."

    context = "\n\n".join(doc.page_content for doc in documents)
    return llm.invoke(ANSWER_PROMPT.format(context=context, question=question)).content


def prepare_evaluation_data(llm, retrieval_function, questions):
    evaluation_data = []
    for item in questions:
        question = item["question"]
        print(f"\nEvaluating question: {question}")
        documents = retrieval_function(question)
        evaluation_data.append({
            "user_input": question,
            "retrieved_contexts": [doc.page_content for doc in documents],
            "response": generate_answer(llm, question, documents),
            "reference": item["reference"],
        })
    return evaluation_data


def evaluate_rag(evaluation_data, llm, embeddings, config_name):
    dataset = EvaluationDataset.from_list(evaluation_data)
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), AnswerRelevancy()],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )

    result_df = result.to_pandas()
    faithfulness = result_df["faithfulness"].mean()
    answer_relevancy = result_df["answer_relevancy"].mean()
    average_score = (faithfulness + answer_relevancy) / 2

    print(f"\n{config_name} Results")
    print(f"Faithfulness: {faithfulness:.4f} | Answer Relevancy: {answer_relevancy:.4f} | Avg: {average_score:.4f}")
    return {
        "configuration": config_name,
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "average_score": average_score,
    }


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    embeddings, vector_store, llm, reranker = load_components()

    all_documents = list(vector_store.docstore._dict.values())
    bm25_retriever = BM25Retriever.from_documents(all_documents)
    bm25_retriever.k = CANDIDATE_K

    print("\n========== DAY 19 BASELINE ==========")
    baseline_data = prepare_evaluation_data(
        llm, lambda q: vector_retrieval(vector_store, q), EVALUATION_QUESTIONS
    )
    baseline_result = evaluate_rag(baseline_data, llm, embeddings, "Day 19 - Vector Search")

    print("\n========== DAY 20 ADVANCED RAG ==========")
    day20_data = prepare_evaluation_data(
        llm,
        lambda q: rerank_documents(reranker, q, hybrid_retrieval(vector_store, bm25_retriever, q)),
        EVALUATION_QUESTIONS,
    )
    day20_result = evaluate_rag(day20_data, llm, embeddings, "Day 20 - Hybrid + Re-ranking")

    results = [baseline_result, day20_result]
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_FILE, index=False)

    best_result = max(results, key=lambda item: item["average_score"])
    best_config = {
        "best_configuration": best_result["configuration"],
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "reranker_model": RERANKER_MODEL,
        "faithfulness": float(best_result["faithfulness"]),
        "answer_relevancy": float(best_result["answer_relevancy"]),
        "average_score": float(best_result["average_score"]),
    }
    CONFIG_FILE.write_text(json.dumps(best_config, indent=4), encoding="utf-8")

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))
    print("\nBest Configuration:", best_result["configuration"])
    print("Evaluation results saved to:", RESULTS_FILE)
    print("Best configuration saved to:", CONFIG_FILE)


if __name__ == "__main__":
    main()
