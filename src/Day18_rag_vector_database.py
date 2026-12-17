"""Day 18: RAG Foundations - Vector Database."""

from pathlib import Path
import pandas as pd
import torch
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "fashion-product-images-small" / "styles.csv"
POLICY_PATH = ROOT_DIR / "data" / "product_policy.txt"
VECTOR_DB_PATH = ROOT_DIR / "vector_store" / "day18_faiss"
OUTPUT_PATH = ROOT_DIR / "output"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

products = pd.read_csv(DATA_PATH, engine="python", on_bad_lines="warn")
products = products[["id", "productDisplayName", "articleType", "usage", "season"]]
products = products.dropna(subset=["id", "productDisplayName"]).fillna("")
print("Products loaded:", len(products))

documents = []
for _, product in products.iterrows():
    product_text = (
        f"Product Name: {product['productDisplayName']}\n"
        f"Category: {product['articleType']}\n"
        f"Usage: {product['usage']}\n"
        f"Season: {product['season']}"
    )
    documents.append(
        Document(
            page_content=product_text,
            metadata={
                "type": "product",
                "product_id": str(product["id"]),
                "product_name": str(product["productDisplayName"]),
            },
        )
    )

with open(POLICY_PATH, "r", encoding="utf-8") as file:
    policy_text = file.read()

documents.append(Document(page_content=policy_text, metadata={"type": "policy", "source": "product_policy.txt"}))
print("Total source documents:", len(documents))

chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)
print("Total chunks created:", len(chunks))

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True},
)

if (VECTOR_DB_PATH / "index.faiss").exists():
    print("\nLoading existing FAISS database...")
    vector_db = FAISS.load_local(str(VECTOR_DB_PATH), embedding_model, allow_dangerous_deserialization=True)
else:
    print("\nCreating FAISS vector database...")
    vector_db = FAISS.from_documents(documents=chunks, embedding=embedding_model)
    vector_db.save_local(str(VECTOR_DB_PATH))
    print("FAISS database saved:", VECTOR_DB_PATH)

print("FAISS database ready!")


def search_knowledge_base(query, top_k=5):
    results = vector_db.similarity_search_with_relevance_scores(query, k=top_k)
    search_results = []
    for document, score in results:
        search_results.append({
            "Content": document.page_content,
            "Type": document.metadata.get("type", ""),
            "Product ID": document.metadata.get("product_id", ""),
            "Product Name": document.metadata.get("product_name", ""),
            "Similarity": round(float(score), 4),
        })
    return pd.DataFrame(search_results)


if __name__ == "__main__":
    print("\n========== SEMANTIC SEARCH ==========")
    query = input("Enter your search query: ")
    results = search_knowledge_base(query)
    print("\nTop matching results:\n", results.to_string(index=False))
    results.to_csv(OUTPUT_PATH / "day18_search_results.csv", index=False)
    print("\nDay 18 completed successfully!")
