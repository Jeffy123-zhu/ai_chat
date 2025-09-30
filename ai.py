# -*- coding: utf-8 -*-
"""
ai.py - 本地 AI 聊天服务器 (FastAPI)
功能:
- 登录 / 注册 (SQLite)
- 多轮上下文保存
- 本地 HuggingFace 模型调用（默认公开小模型）
- 前端静态资源服务
- 启动时尝试开启 ngrok 隧道以实现公网访问（需安装 pyngrok）
运行: python ai.py
"""

import os
import sys
import sqlite3
from pathlib import Path
from typing import List, Dict
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from passlib.hash import bcrypt
import logging

# ---- 尝试导入 transformers/torch ----
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    import torch
except Exception as e:
    print("ERROR: transformers/torch import failed. 请先按 requirements.txt 安装依赖。")
    print(e)
    sys.exit(1)

# -------- 配置 --------
BASE_DIR = Path(__file__).parent.resolve()
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
DB_FILE = BASE_DIR / "database.db"

# 默认模型（改为公开可用的，不需要 Hugging Face 登录）
MODEL_NAME = os.environ.get("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")

# 设备探测
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ai_chat")

# -------- FastAPI 初始化 --------
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# -------- 数据库初始化 --------
def init_db():
    conn = sqlite3.connect(str(DB_FILE))
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL
    )""")
    c.execute("""
    CREATE TABLE IF NOT EXISTS chats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        role TEXT,
        message TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit()
    conn.close()

init_db()

# -------- 辅助函数: DB & 用户 & 聊天记录 --------
def get_db():
    conn = sqlite3.connect(str(DB_FILE))
    conn.row_factory = sqlite3.Row
    return conn

def add_user(username: str, password: str) -> bool:
    try:
        conn = get_db()
        ph = bcrypt.hash(password)
        conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (username, ph))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        log.warning("add_user error: %s", e)
        return False

def verify_user(username: str, password: str):
    conn = get_db()
    row = conn.execute("SELECT id, password_hash FROM users WHERE username=?", (username,)).fetchone()
    conn.close()
    if not row:
        return None
    if bcrypt.verify(password, row["password_hash"]):
        return int(row["id"])
    return None

def save_chat(user_id: int, role: str, message: str):
    conn = get_db()
    conn.execute("INSERT INTO chats (user_id, role, message) VALUES (?, ?, ?)", (user_id, role, message))
    conn.commit()
    conn.close()

def load_history(user_id: int, limit: int = 10) -> List[Dict]:
    conn = get_db()
    rows = conn.execute("SELECT role, message FROM chats WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]

# -------- 模型加载 --------
tokenizer = None
model = None
generator = None

def load_model(name: str):
    global tokenizer, model, generator
    try:
        log.info("尝试加载模型: %s 到设备: %s", name, DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", trust_remote_code=True)
        generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto")
        log.info("模型加载成功: %s", name)
        return True
    except Exception as e:
        log.error("模型加载失败: %s", e, exc_info=True)
        return False

_ok = load_model(MODEL_NAME)
if not _ok:
    log.warning("模型未能加载。服务可用，但 /api/chat 会返回提示。可尝试更换模型。")

# -------- 路由：页面与认证 --------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "model_name": MODEL_NAME, "device": DEVICE})

@app.post("/register")
def route_register(username: str = Form(...), password: str = Form(...)):
    if add_user(username, password):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse("index.html", {"request": {}, "error": "用户名已存在，请换一个。", "model_name": MODEL_NAME})

@app.post("/login")
def route_login(username: str = Form(...), password: str = Form(...)):
    user_id = verify_user(username, password)
    if user_id:
        resp = RedirectResponse("/chat", status_code=303)
        resp.set_cookie(key="user_id", value=str(user_id), httponly=True)
        return resp
    return templates.TemplateResponse("index.html", {"request": {}, "error": "用户名或密码错误", "model_name": MODEL_NAME})

@app.get("/chat", response_class=HTMLResponse)
def chat_page(request: Request):
    if not request.cookies.get("user_id"):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse("index.html", {"request": request, "model_name": MODEL_NAME})

# -------- 聊天 API --------
@app.post("/api/chat")
async def api_chat(payload: dict):
    if "user_id" not in payload or "message" not in payload:
        return JSONResponse({"error": "invalid payload"}, status_code=400)
    user_id = int(payload["user_id"])
    user_message = str(payload["message"]).strip()
    if not user_message:
        return JSONResponse({"error": "message empty"}, status_code=400)
    save_chat(user_id, "user", user_message)

    if generator is None:
        hint = (
            "⚠️ 模型当前未加载或加载失败。\n"
            "请检查 MODEL_NAME 或服务器资源（显存/内存/磁盘）。\n"
            "推荐尝试公开模型 'HuggingFaceH4/zephyr-7b-beta' 或 'mistralai/Mistral-7B-Instruct-v0.2'。"
        )
        return JSONResponse({"reply": hint, "error": "model_not_loaded"})

    history = load_history(user_id, limit=8)
    prompt_lines = []
    for h in history:
        role_token = "User" if h["role"] == "user" else "Assistant"
        prompt_lines.append(f"{role_token}: {h['message']}")
    prompt_lines.append(f"User: {user_message}")
    prompt = "\n".join(prompt_lines) + "\nAssistant:"

    try:
        out = generator(prompt, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
        if isinstance(out, list) and len(out) > 0:
            text = out[0].get("generated_text") or out[0].get("text") or str(out[0])
        else:
            text = str(out)
        reply = text.strip()
    except Exception as e:
        log.error("生成异常: %s", e, exc_info=True)
        return JSONResponse({"reply": "模型生成发生错误，请查看服务端日志。", "error": "generation_error"})

    save_chat(user_id, "ai", reply)
    return JSONResponse({"reply": reply})

@app.get("/api/history")
def api_history(user_id: int):
    return {"history": load_history(user_id, limit=50)}

# -------- 启动（含 ngrok 公网支持） --------
if __name__ == "__main__":
    import uvicorn, webbrowser
    public_url = None
    port = 8899

    # 尝试启用 pyngrok
    try:
        from pyngrok import ngrok, conf
        token = os.environ.get("NGROK_AUTH_TOKEN")
        if token:
            try:
                ngrok.set_auth_token(token)
            except Exception:
                try:
                    cfg = conf.get_default()
                    cfg.auth_token = token
                    conf.set_default(cfg)
                except Exception:
                    pass
        tunnel = ngrok.connect(addr=port, bind_tls=True)
        public_url = tunnel.public_url if hasattr(tunnel, "public_url") else str(tunnel)
        log.info("🌍 ngrok 公网地址: %s", public_url)
        print(f"🌍 ngrok 公网地址: {public_url}")
    except Exception as e:
        log.warning("未启用 ngrok（pyngrok 未安装或发生错误）：%s", e)

    local_url = f"http://127.0.0.1:{port}"
    try:
        if public_url:
            webbrowser.open(public_url)
        webbrowser.open(local_url)
    except Exception:
        pass

    uvicorn.run("ai:app", host="0.0.0.0", port=port, log_level="info")
