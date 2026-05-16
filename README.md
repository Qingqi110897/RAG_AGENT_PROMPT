# RAG + Agent Demo (Interview Edition)

一个可运行的小型项目，覆盖：
- RAG 全链路（文档清洗、切片、向量化、索引、检索、Rerank、Prompt）
- Agent 开发（工具调用 + 多步推理）
- Prompt 工程（引用约束、结构化回答）
- FastAPI + SSE + OpenAI API 接入
- Agent 增强：会话记忆 + 决策路由 + 多Agent协作

## 1. 环境准备

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 配置环境变量

本地规则模式（默认，可离线演示）：
```bash
set LLM_PROVIDER=local
set EMBEDDING_PROVIDER=local
```

OpenAI 模式：
```bash
set LLM_PROVIDER=openai
set OPENAI_API_KEY=你的key
set OPENAI_MODEL=gpt-5-mini
```

Milvus 向量检索模式（默认）：
```bash
set VECTOR_BACKEND=milvus
```

## 3. CLI

```bash
python scripts/build_index.py
python scripts/ask.py "退款政策是什么？"
python scripts/agent_chat.py "请先查知识库里的SLA，再总结成3条建议"
```

## 4. FastAPI

```bash
python scripts/run_api.py
```

接口：
- `GET /health`
- `POST /api/rag/ask`
- `POST /api/rag/ask/stream` (SSE)
- `POST /api/agent/run`
- `GET /api/agent/memory/{session_id}`

示例请求：
```bash
curl -X POST http://127.0.0.1:8000/api/rag/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"退款政策是什么？\"}"
```

SSE 示例：
```bash
curl -N -X POST http://127.0.0.1:8000/api/rag/ask/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"SLA里故障响应时间是多少？\"}"
```

## 5. 技术要点

- 离线与在线一致性：同一个 embedding provider、同样清洗规则。
- 检索优先精准：默认 `top_k=8`，rerank 后取 `final_k=3`。
- 混合检索：向量检索 + BM25，RRF 融合。
- Prompt 约束：要求基于上下文回答并输出引用。
- SSE：逐 token/delta 推送，降低首字等待。
- Agent：通过工具 `search_kb` / `answer_with_rag` 做显式调用。
- Agent 升级：`Planner -> Retriever -> Responder` 三角色协作，带 `session_id` 历史记忆。
