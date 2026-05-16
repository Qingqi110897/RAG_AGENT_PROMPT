from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_agent.agent import DemoAgent
from rag_agent.memory import GLOBAL_MEMORY
from rag_agent.pipeline import rag_answer, rag_answer_stream

app = FastAPI(title="RAG Agent Demo API", version="0.1.0")


class AskRequest(BaseModel):
    question: str
    session_id: str = "demo-session"


DEMO_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RAG Agent Demo</title>
  <style>
    body { font-family: "Microsoft YaHei", sans-serif; margin: 24px; background:#f7f8fa; color:#1f2937; }
    .wrap { max-width: 900px; margin: 0 auto; background:white; border-radius:12px; padding:20px; box-shadow:0 8px 24px rgba(0,0,0,.06); }
    h1 { margin-top:0; }
    textarea { width:100%; min-height:80px; padding:10px; border:1px solid #d1d5db; border-radius:8px; }
    button { margin-top:10px; margin-right:8px; padding:10px 14px; border:none; border-radius:8px; background:#2563eb; color:white; cursor:pointer; }
    button.secondary { background:#374151; }
    pre { white-space:pre-wrap; word-break:break-word; background:#111827; color:#e5e7eb; padding:12px; border-radius:8px; min-height:120px; }
    .row { display:grid; grid-template-columns: 1fr 1fr; gap:12px; }
    .card { background:#f9fafb; border:1px solid #e5e7eb; border-radius:8px; padding:10px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>面向企业知识库问答的轻量 Agent </h1>
    <p>输入问题后，可选择普通问答、流式问答、Agent 问答。</p>
    <textarea id="q">SLA里故障响应时间是多少？</textarea>
    <div>
      <button onclick="ask()">普通问答</button>
      <button onclick="streamAsk()">流式问答(SSE)</button>
      <button class="secondary" onclick="agentRun()">Agent问答</button>
    </div>
    <h3>输出</h3>
    <pre id="out"></pre>
    <div class="row">
      <div class="card">
        <h4>命中片段</h4>
        <pre id="hits"></pre>
      </div>
      <div class="card">
        <h4>Prompt 预览</h4>
        <pre id="prompt"></pre>
      </div>
    </div>
  </div>

  <script>
    const out = document.getElementById('out');
    const hits = document.getElementById('hits');
    const prompt = document.getElementById('prompt');
    const qEl = document.getElementById('q');

    async function ask() {
      out.textContent = '请求中...';
      hits.textContent = '';
      prompt.textContent = '';
      const r = await fetch('/api/rag/ask', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value})
      });
      const j = await r.json();
      if (!r.ok) { out.textContent = JSON.stringify(j, null, 2); return; }
      out.textContent = j.answer || '';
      hits.textContent = JSON.stringify((j.hits || []).map(x => ({
        chunk_id: x.chunk.chunk_id, title: x.chunk.title, source: x.chunk.source, score: x.score
      })), null, 2);
      prompt.textContent = j.prompt_preview || '';
    }

    async function streamAsk() {
      out.textContent = '';
      hits.textContent = '';
      prompt.textContent = '';

      const queue = [];
      let renderTimer = null;
      const flush = () => {
        const step = 3; // 每帧输出字符数，可调大/调小
        if (queue.length === 0) {
          renderTimer = null;
          return;
        }
        out.textContent += queue.splice(0, step).join('');
        renderTimer = requestAnimationFrame(flush);
      };
      const enqueueText = (text) => {
        for (const ch of text) queue.push(ch);
        if (!renderTimer) renderTimer = requestAnimationFrame(flush);
      };

      const r = await fetch('/api/rag/ask/stream', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value})
      });
      const reader = r.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\\n\\n');
        buffer = parts.pop();
        for (const part of parts) {
          const line = part.split('\\n').find(x => x.startsWith('data: '));
          if (!line) continue;
          try {
            const evt = JSON.parse(line.slice(6));
            if (evt.type === 'delta') enqueueText(evt.text || '');
            if (evt.type === 'error') enqueueText('\\n[ERROR] ' + evt.message);
          } catch {}
        }
      }
    }

    async function agentRun() {
      out.textContent = '请求中...';
      hits.textContent = '';
      prompt.textContent = '';
      const r = await fetch('/api/agent/run', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({question:qEl.value, session_id:'demo-session'})
      });
      const j = await r.json();
      out.textContent = j.output || JSON.stringify(j, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/demo", response_class=HTMLResponse)
def demo_page():
    return DEMO_HTML


@app.post("/api/rag/ask")
def ask(req: AskRequest):
    try:
        result = rag_answer(req.question)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/rag/ask/stream")
async def ask_stream(req: AskRequest):
    async def event_gen() -> AsyncIterator[str]:
        try:
            for delta in rag_answer_stream(req.question):
                payload = {"type": "delta", "text": delta}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "data: {\"type\":\"done\"}\n\n"
        except Exception as e:
            payload = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/agent/run")
def agent_run(req: AskRequest):
    try:
        agent = DemoAgent()
        result = agent.run(req.question, session_id=req.session_id)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/agent/memory/{session_id}")
def agent_memory(session_id: str):
    turns = [t.__dict__ for t in GLOBAL_MEMORY.get(session_id)]
    return JSONResponse({"session_id": session_id, "turns": turns})
