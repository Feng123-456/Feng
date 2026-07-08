import streamlit as st
from pipeline import answer_query
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Personal Knowledge Agent", layout="wide")
st.title("个人知识代理（OpenAI + Pinecone）")

with st.sidebar:
    st.markdown("说明：先用 `ingest.py` 导入网页到 Pinecone，然后在此向系统提问。")

query = st.text_input("请输入问题：")
top_k = st.slider("检索片段数 (top_k)", 1, 10, 6)
if st.button("查询") and query.strip():
    with st.spinner("检索并生成答案..."):
        res = answer_query(query, top_k=top_k)
    st.subheader("回答")
    st.write(res["answer"])
    st.subheader("引用（检索结果）")
    for s in res["sources"]:
        meta = s["metadata"]
        st.markdown(f"- **{meta.get('title') or meta.get('url')}**  （score={s['score']:.3f}）")
        if meta.get("text"):
            st.write(meta.get("text")[:500] + ("…" if len(meta.get("text"))>500 else ""))
        st.write(meta.get("url"))
