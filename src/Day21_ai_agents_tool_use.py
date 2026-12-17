"""Day 21 - AI Agents: Tool Use."""

import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "online_retail_II.xlsx"
VECTOR_DB_PATH = BASE_DIR / "vector_store" / "day18_faiss"


def load_components():
    sheets = pd.read_excel(DATA_PATH, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={
        "invoiceno": "invoice",
        "invoice no": "invoice",
        "stockcode": "stock_code",
        "customer id": "customer_id",
        "unitprice": "price",
    })

    required_columns = [
        "invoice", "stock_code", "description", "quantity",
        "invoicedate", "price", "customer_id", "country",
    ]
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = FAISS.load_local(str(VECTOR_DB_PATH), embeddings, allow_dangerous_deserialization=True)
    print("Dataset and RAG database loaded successfully!")
    return df, vector_store


def create_retail_tools(df, vector_store):
    @tool
    def order_status_lookup(invoice_no: str) -> str:
        """Look up an order by invoice number and return transaction details and cancellation status."""
        invoice_no = str(invoice_no).strip().upper()
        order = df[df["invoice"].astype(str).str.upper() == invoice_no]
        if order.empty:
            return f"No order found for invoice {invoice_no}."

        # UCI Online Retail II marks cancelled invoices with a leading 'C'.
        status = "Cancelled" if invoice_no.startswith("C") else "Recorded transaction"
        total = (order["quantity"] * order["price"]).sum()
        return (
            f"Invoice: {invoice_no}\n"
            f"Transaction status: {status}\n"
            f"Customer ID: {order['customer_id'].iloc[0]}\n"
            f"Country: {order['country'].iloc[0]}\n"
            f"Products: {len(order)}\n"
            f"Total transaction value: £{total:.2f}\n"
            "Note: Shipping or delivery status is not available in this dataset."
        )

    @tool
    def inventory_lookup(stock_code: str) -> str:
        """Look up a product by stock code and return description, price, and historical quantity sold."""
        stock_code = str(stock_code).strip().upper()
        product = df[df["stock_code"].astype(str).str.upper() == stock_code]
        if product.empty:
            return f"No product found for stock code {stock_code}."

        sales = product[
            (~product["invoice"].astype(str).str.upper().str.startswith("C")) & (product["quantity"] > 0)
        ]
        quantity_sold = 0 if sales.empty else int(sales["quantity"].sum())

        description = product["description"].dropna()
        product_name = description.iloc[0] if not description.empty else "Description unavailable"
        price = product["price"].iloc[-1]

        return (
            f"Stock Code: {stock_code}\n"
            f"Product: {product_name}\n"
            f"Recorded unit price: £{price:.2f}\n"
            f"Historical quantity sold: {quantity_sold}\n"
            "Note: Actual current warehouse stock is not available in this dataset."
        )

    @tool
    def rag_knowledge_search(question: str) -> str:
        """Search the RetailMind knowledge base for product information and store policies."""
        documents = vector_store.similarity_search(question, k=5)
        if not documents:
            return "No relevant information found in the knowledge base."
        return "\n\n".join(doc.page_content for doc in documents)

    return [order_status_lookup, inventory_lookup, rag_knowledge_search]


def create_retail_agent(tools):
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.2)
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are the RetailMind AI retail assistant. Use the available tools whenever the user asks "
            "about orders, products, inventory or store policies. You may call multiple tools for a question. "
            "If a tool returns no result, clearly inform the user. Never invent order or product information. "
            "The dataset contains transaction history only; never claim to know actual delivery status or "
            "current warehouse stock. Use the RAG knowledge search for product information and store policies."
        ),
    )


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")

    df, vector_store = load_components()
    tools = create_retail_tools(df, vector_store)
    agent = create_retail_agent(tools)

    print("\n========== RETAILMIND AI AGENT ==========")
    print("Ask about orders, products or store policies. Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            print("Agent stopped.")
            break
        if not question:
            continue

        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print("\nRetailMind AI:")
        print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
