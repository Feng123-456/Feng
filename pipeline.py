import os
import openai
import pinecone
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "langgraph-pka")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")

openai.api_key = OPENAI_API_KEY
pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
index = pinecone.Index(PINECONE_INDEX)

def embed_query(query, model=EMBEDDING_MODEL):
    resp = openai.Embedding.create(model=model, input=query)
    return resp["data"][0]["embedding"]

def pinecone_search(query, top_k=5):
    q_emb = embed_query(query)
    resp = index.query(vector=q_emb, top_k=top_k, include_metadata=True, include_values=False)
    matches = resp.get("matches", [])
    results = []
    for m in matches:
        meta = m.get("metadata", {})
        results.append({
            "id": m.get("id"),
            "score": m.get("score"),
            "metadata": meta
        })
    return results

PROMPT_TEMPLATE = """
你是一个基于检索的问答系统。请严格仅使用下面的检索片段来回答问题；如果片段中无法确定，则回答“我不确定”，同时给出可能的后续查询建议。
用户问题: {query}

检索片段:
{context}

请给出简短、清晰的答案并在末尾列出引用（每行：标题或 URL + chunk_index）。
"""

def build_context(matches, max_chars=3000):
    parts = []
    for m in matches:
        meta = m["metadata"]
        excerpt = meta.get("text", "")
        parts.append(f"来源: {meta.get('title') or meta.get('url')} | chunk_index: {meta.get('chunk_index')}\n{excerpt}\n---\n")
    ctx = "\n".join(parts)
    return ctx[:max_chars]

def answer_query(query, top_k=6):
    matches = pinecone_search(query, top_k=top_k)
    context = build_context(matches)
    prompt = PROMPT_TEMPLATE.format(query=query, context=context)
    resp = openai.ChatCompletion.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.0,
        max_tokens=512
    )
    text = resp["choices"][0]["message"]["content"]
    return {"answer": text, "sources": matches}
