#!/usr/bin/env python3
"""GigaChat API client — OAuth + chat completions + embeddings."""

import os
import json
import time
import uuid
import base64
import urllib.request
import urllib.error

# GigaChat API
GIGACHAT_AUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
GIGACHAT_API_URL = "https://gigachat.devices.sberbank.ru/api/v1"

CLIENT_SECRET = os.environ.get("GIGACHAT_CLIENT_SECRET", "")
SCOPE = os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")

# Token cache
_token_cache = {"token": None, "expires_at": 0}


def _get_access_token():
    """Get GigaChat OAuth access token, with caching."""
    now = time.time()
    if _token_cache["token"] and _token_cache["expires_at"] > now + 60:
        return _token_cache["token"]

    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "RqUID": str(uuid.uuid4()),
        "Authorization": f"Basic {CLIENT_SECRET}",
    }
    body = f"scope={SCOPE}".encode()

    req = urllib.request.Request(GIGACHAT_AUTH_URL, data=body, headers=headers, method="POST")
    # GigaChat uses a self-signed cert — need to skip verification
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
        data = json.loads(resp.read())
        token = data["access_token"]
        expires_in = data.get("expires_in", 3600)
        _token_cache["token"] = token
        _token_cache["expires_at"] = now + expires_in
        return token


def chat(prompt, model="GigaChat-Pro"):
    """Send a chat completion request to GigaChat."""
    token = _get_access_token()
    url = f"{GIGACHAT_API_URL}/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": (
                "Ты — RAG Knowledge Agent, специализированный AI-помощник для работы с базой знаний.\n"
                "Отвечай чётко, информативно, без общих фраз и повторов.\n"
                "Основывайся ТОЛЬКО на предоставленных фрагментах документов.\n"
                "Если фрагменты не содержат ответа — напиши: в базе знаний нет релевантной информации.\n"
                "Формат: markdown — **жирный** для ключевых понятий, списки с `-`, `код` для проводок и номеров."
            )},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 2000,
    }).encode()

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }

    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
        data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]


def embed(texts, model="Embeddings"):
    """Get embeddings from GigaChat. Returns list of float vectors."""
    token = _get_access_token()
    url = f"{GIGACHAT_API_URL}/embeddings"

    if isinstance(texts, str):
        texts = [texts]

    body = json.dumps({
        "model": model,
        "input": texts,
    }).encode()

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }

    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        data = json.loads(resp.read())
        return [item["embedding"] for item in data["data"]]
