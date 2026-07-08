# Personal Knowledge Agent — Starter（OpenAI + Pinecone + LangGraph + Streamlit）

说明（中文）

这是一个最小可运行的个人知识代理示例工程，使用栈：OpenAI（嵌入与 LLM）、Pinecone（向量库）、LangGraph（流程概念）与 Streamlit（网页 UI）。该工程演示从网页抓取、生成向量索引到基于检索的问答流程的完整最小实现，便于本地测试与功能验证。

工程目标
- 把网页内容抓取、清洗、分段，并生成向量后上载到向量库（Pinecone）。
- 在查询时检索相关片段并由大语言模型结合片段生成带引用的回答。
- 提供一个简单的 Streamlit 网页界面供本地测试与演示。

重要提醒（请在继续前阅读）
- 本仓库包含示例代码与演示流水线；用于生产或处理敏感数据前请务必评估隐私与合规性。
- .env 文件包含密钥，请不要提交到公开仓库（项目已在 .gitignore 中忽略 .env）。
- 向量数据库的 metadata 有大小限制；脚本默认只保存每个 chunk 的前 1000 字作为摘录（metadata["text"]）。如需保存完整文本，请改为对象存储并在 metadata 中放置指针（例如 S3）。
- 使用第三方 API（嵌入/LLM/向量库）会产生费用，请在运行前确认账户与配额。

前置条件
- Python 3.10 或更高（推荐 3.11）
- pip（或 Poetry）
- OpenAI API Key（填入 .env）
- Pinecone API Key 与 environment（填入 .env）
- 可选：Docker（如果你希望用容器运行）

快速开始（本地运行）
1. 克隆仓库并切换到 pka-starter 分支（或下载 ZIP 并解压）
   ```bash
   git clone git@github.com:Feng123-456/Feng.git
   cd Feng
   git fetch origin
   git checkout -b pka-starter origin/pka-starter
   ```

2. 创建虚拟环境并安装依赖
   macOS / Linux:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. 配置环境变量
   - 复制 `.env.example` 为 `.env` 并编辑，填入你的 OPENAI_API_KEY、PINECONE_API_KEY、PINECONE_ENVIRONMENT 等。
   - 示例（仅示例，不要提交）：  
     ```text
     OPENAI_API_KEY=sk-...
     PINECONE_API_KEY=pcx-...
     PINECONE_ENVIRONMENT=us-west1-gcp
     PINECONE_INDEX=langgraph-pka
     OPENAI_EMBEDDING_MODEL=text-embedding-3-small
     OPENAI_LLM_MODEL=gpt-4o-mini
     ```

4. 准备要抓取的网页 URL 列表
   - 在项目根目录创建 `urls.txt`，每行一个有效的 HTTP/HTTPS URL。

5. 导入网页到向量库（抓取 -> 分段 -> 嵌入 -> upsert）
   ```bash
   python ingest.py
   ```
   - `ingest.py` 会读取 `urls.txt` 并逐条处理；首次运行会尝试创建名为 `PINECONE_INDEX` 的索引（默认维度 1536）。

6. 启动前端（Streamlit）并测试查询
   ```bash
   streamlit run app.py
   ```
   - 浏览器访问 http://localhost:8501，输入问题并查询。

Docker（可选）
- 使用 Dockerfile 构建并运行容器：
  ```bash
  docker build -t pka-starter:latest .
  docker run --env-file .env -p 8501:8501 pka-starter:latest
  ```
- 说明：通过 `--env-file .env` 将环境变量注入容器，避免在镜像中硬编码密钥。

设计与实现要点
- 分块策略：采用 token-based 切片（示例采用 500–700 tokens），便于检索与上下文拼接。
- metadata 字段：建议存储 `url`, `title`, `chunk_index`, `source`，以及短摘录 `text`（前 500–1000 字）。
- 检索策略：先用向量相似度检索 top_k（常见取值 3–8），必要时可加入重排（reranker）或 BM25 混合检索提升精确度。
- 回答策略：在 prompt 中强制要求引用检索片段并限制模型只使用检索到的片段来回答，降低幻觉风险。
- 评价与调参：用小规模 QA 集评估召回率与准确率，调整 chunk 尺寸、top_k、prompt 与 temperature。

提示词（Prompt 模板）——可直接复制使用（中文）
1) 简洁事实回答并引用检索片段（默认）
```
请基于下面的检索片段回答用户问题。严格只使用检索片段中的信息来作答；若片段中无法确定则请回答“我不确定”，并给出可能的后续查询建议。

用户问题：{用户的具体问题}

检索片段：
{在此放入检索到的片段列表}

请给出简短、清晰的答案，并在回答末尾列出引用（每行格式：标题或URL — chunk_index）。
```

2) 要求给出简短摘要并按重要性排序来源
```
请基于检索到的片段为下列问题给出不超过150字的摘要，并按最相关到最不相关列出最多3个来源（每个来源一行，格式：标题或URL — chunk_index — 简短说明）。

问题：{用户问题}

片段：{检索片段}
```

3) 逐步推理并给出可操作建议（保守模式：当证据不足时明确说明）
```
你是一个助理：
- 先从检索片段中找出支持性证据并列点说明。
- 若无法确定，明确写出“证据不足”并给出1-2条可行的后续查询或步骤（例如搜索关键词或需要检查的文档）。

问题：{用户问题}

片段：{检索片段}
```

4) 提取事实（结构化输出）
```
请从以下检索片段中提取与“{实体或主题}”相关的事实，按照 JSON 列表输出，每条包含字段：text(原文摘录)、source(url)、chunk_index。

片段：{检索片段}
```

提示词使用建议
- 在对话中保持低 temperature（例如 0.0–0.2）以减少发散与虚构。
- 在 prompt 中**显式要求引用来源**并限制模型仅使用检索片段的内容。
- 对高风险或敏感结论使用人工审查与二次确认流程。

安全与成本注意
- 调试与批量导入会产生大量嵌入与 LLM 调用，可能导致较高费用；请先在小规模数据上测试并估算成本。
- 不要把高度敏感或受保护的数据上传到第三方服务，若必须处理请考虑自托管嵌入模型/向量库。

致谢
- 如果你需要我把 README 扩展成更详细的部署指南（例如在 Render / Cloud Run 上的 CI/CD 配置），回复我我会继续为你生成相应文件与步骤。
```