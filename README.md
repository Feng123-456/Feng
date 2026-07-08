# Personal Knowledge Agent — Starter (OpenAI + Pinecone + LangGraph + Streamlit)

简介
- 最小可运行的个人知识代理示例，栈：OpenAI (embeddings + LLM)、Pinecone（向量库）、LangGraph（flow 概念）、Streamlit（网页 UI）。
- 包含：网页抓取并上载向量（ingest.py）、检索并调用 LLM 生成回答（pipeline.py）、Streamlit 前端（app.py）。

准备
1. 安装 Python 3.10+
2. 复制并编辑 `.env`（参见 `.env.example`）
3. 创建虚拟环境并安装依赖：
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

运行示例
1. 配置环境变量（复制 .env.example 为 .env 并填入密钥）
2. 编辑 `ingest.py` 中的 `urls` 列表，加入要抓取的网页
3. 执行索引导入：
   ```bash
   python ingest.py
   ```
   （脚本会尝试创建 Pinecone index（dimension=1536）如不存在）
4. 启动 Streamlit 前端：
   ```bash
   streamlit run app.py
   ```
   在浏览器打开 http://localhost:8501 输入问题并查询。

备注与建议
- Pinecone metadata 有大小限制：脚本将每个 chunk 的前 1000 字保存为 metadata["text"]（可改）。若想保存完整 chunk，请改为把原文存到 S3 或本地 JSON 文件，并在 metadata 中放置指针或 id。
- 根据 OpenAI 模型更新调整 embedding/LLM 模型名与向量维度（默认 1536）。
- 若要部署为生产：建议把 pipeline（查询/LLM 调用）放到后端服务（FastAPI），前端仅负责展示；并用 CI/CD、Docker 部署到 Render/Cloud Run 等。

如果你想我现在把这些文件打包成 ZIP 或推到指定的 GitHub 仓库，请回复： 
- ZIP 或 push:owner/repo
