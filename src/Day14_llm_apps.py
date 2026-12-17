import os
import pandas as pd
from google import genai
from google.genai import types
from transformers import pipeline

DATA_PATH = "data/Reviews.csv"
POLICY_PATH = "data/product_policy.txt"
SUMMARY_PATH = "output/day14_product_summaries.csv"

MODEL_NAME = "sshleifer/distilbart-cnn-6-6"
GEMINI_MODEL = "gemini-3.8-flash"
MAX_PRODUCTS = 5
REVIEWS_PER_PRODUCT = 5

os.makedirs("output", exist_ok=True)

df = pd.read_csv(DATA_PATH)
text_col = next((c for c in ["Text", "text", "content", "reviewText"] if c in df.columns), None)
product_col = next((c for c in ["ProductId", "product_id", "productId"] if c in df.columns), None)

if text_col is None or product_col is None:
    raise ValueError("Reviews.csv must contain review text and ProductId columns.")

df = df.dropna(subset=[text_col, product_col])
print("Reviews loaded:", len(df))

print("\nLoading Hugging Face summarization model...")
summarizer = pipeline("summarization", model=MODEL_NAME, device=-1, framework="pt")

summaries = []
for product_id in df[product_col].value_counts().head(MAX_PRODUCTS).index:
    product_reviews = df[df[product_col] == product_id]
    review_text = " ".join(product_reviews[text_col].dropna().astype(str).head(REVIEWS_PER_PRODUCT).tolist())
    if not review_text.strip():
        continue

    result = summarizer(review_text, max_length=100, min_length=25, do_sample=False, truncation=True)
    summaries.append({
        "ProductId": product_id,
        "Review_Count": len(product_reviews),
        "Summary": result[0]["summary_text"],
    })
    print("Summarized product:", product_id)

summary_df = pd.DataFrame(summaries)
summary_df.to_csv(SUMMARY_PATH, index=False)
print("\nProduct summaries saved:", SUMMARY_PATH)

if not os.path.exists(POLICY_PATH):
    raise FileNotFoundError("Product policy file not found.")

with open(POLICY_PATH, "r", encoding="utf-8") as file:
    policy_text = file.read()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing.")

client = genai.Client(api_key=api_key)

print("\nAvailable products:")
for product_id in summary_df["ProductId"]:
    print(product_id)

selected_product = input("\nEnter Product ID: ").strip()
selected = summary_df[summary_df["ProductId"].astype(str) == selected_product]
if selected.empty:
    raise ValueError("Product ID not found in generated summaries.")

product_summary = selected.iloc[0]["Summary"]
metadata = df[df[product_col].astype(str) == selected_product].iloc[0].to_dict()

context = f"""
Product Metadata:
{metadata}

Customer Review Summary:
{product_summary}

Product and Store Policies:
{policy_text}
"""

system_prompt = f"""
You are the RetailMind AI customer support assistant.
Answer customer questions using only the provided product information, customer review summary, and store policies.
Do not invent product details, prices, delivery promises, or policies.
If information is unavailable, clearly say that you do not have that information.
Keep answers helpful, clear, and professional.

Context:
{context}
"""

chat = client.chats.create(
    model=GEMINI_MODEL,
    config=types.GenerateContentConfig(system_instruction=system_prompt),
)

print("\nRetailMind AI Chatbot (type 'exit' to end)\n")
while True:
    question = input("You: ").strip()
    if question.lower() == "exit":
        print("Chatbot session ended.")
        break
    if not question:
        continue
    response = chat.send_message(question)
    print("\nRetailMind AI:", response.text, "\n")
