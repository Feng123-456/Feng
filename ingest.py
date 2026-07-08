import os
import requests
from bs4 import BeautifulSoup
from readability import Document
import tiktoken
import openai
import pinecone
from dotenv import load_dotenv
import uuid
import time
import json

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "langgraph-pka")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

if not OPENAI_API_KEY or not PINECONE_API_KEY or not PINECONE_ENV:
    raise SystemExit("请在 .env 中设置 OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_ENVIRONMENT")

openai.api_key = OPENAI_API_KEY

# 初始化 Pinecone
pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
if PINECONE_INDEX not in pinecone.list_indexes():
    # 默认维度 1536；如需更改，请手动修改
    pinecone.create_index(PINECONE_INDEX, dimension=1536)
index = pinecone.Index(PINECONE_INDEX)

def fetch_and_extract(url, timeout=15):
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "pka-bot/1.0"})
    resp.raise_for_status()
    doc = Document(resp.text)
    title = doc.short_title()
    summary_html = doc.summary()
    soup = BeautifulSoup(summary_html, "html.parser")
    text = soup.get_text(separator="\n")
    return title or url, text

def chunk_text(text, max_tokens=500, tokenizer_name="cl100k_base"):
    enc = tiktoken.get_encoding(tokenizer_name)
    tokens = enc.encode(text)
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i+max_tokens]
        chunks.append(enc.decode(chunk_tokens))
    return chunks

def embed_texts(texts, model=EMBEDDING_MODEL):
    # OpenAI 批量嵌入
    resp = openai.Embedding.create(model=model, input=texts)
    embeddings = [r["embedding"] for r in resp["data"]]
    return embeddings

def ingest_url(url, max_chunk_tokens=700, excerpt_chars=1000, batch_size=32):
    title, text = fetch_and_extract(url)
    chunks = chunk_text(text, max_tokens=max_chunk_tokens)
    # 逐批嵌入并 upsert
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i+batch_size]
        embeddings = embed_texts(batch_chunks)
        vectors = []
        for j, emb in enumerate(embeddings):
            chunk_id = f"{uuid.uuid4().hex}"
            chunk_text_excerpt = batch_chunks[j][:excerpt_chars]
            metadata = {
                "url": url,
                "title": title,
                "chunk_index": i + j,
                "source": url,
                "text": chunk_text_excerpt
            }
            vectors.append({"id": chunk_id, "values": emb, "metadata": metadata})
        index.upsert(vectors=vectors)
        time.sleep(0.2)

def ingest_list(urls_file="urls.txt"):
    # urls.txt: 每行一个 URL
    if not os.path.exists(urls_file):
        print(f"{urls_file} not found. Create one with URLs to ingest.")
        return
    with open(urls_file, "r", encoding="utf-8") as f:
        urls = [u.strip() for u in f.readlines() if u.strip()]
    for u in urls:
        try:
            print("Ingesting:", u)
            ingest_url(u)
        except Exception as e:
            print("Failed:", u, e)

if __name__ == "__main__":
    # 如果你想快速测试，创建一个 urls.txt
    ingest_list()
