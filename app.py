"""图片描述服务：部署在 AI Builders Space 上。

架构说明：
- 前端页面与本后端同源（都在 xxx.ai-builders.space 域名下），无 CORS 问题。
- 本后端用平台自动注入的 AI_BUILDER_TOKEN，服务端调用 space.ai-builders.com 的视觉模型，
  也不受浏览器 CORS 限制。
- 用户不填任何 Key。
"""

import base64
import os

import httpx
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="图片描述服务")

# 平台注入的 token；LLM 网关地址固定
API_BASE = "https://space.ai-builders.com/backend/v1"
DEFAULT_MODEL = "gemini-3.8-flash"

# 静态页面挂到根路径（放在 /api 注册之后，避免路由抢占）
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def _data_url(raw: bytes, content_type: str) -> str:
    """把图片字节转成 data URL，绕开服务端抓不到外部图源的问题。"""
    ct = content_type.split(";")[0].strip() or "image/jpeg"
    return f"data:{ct};base64," + base64.b64encode(raw).decode("ascii")


def _looks_like_image(content_type: str) -> bool:
    return content_type.lower().startswith("image/")


async def fetch_image_as_data_url(url: str) -> tuple[str | None, str | None]:
    """尽力把图片 URL 抓成 data URL；失败则返回 (None, 错误原因)。

    服务端抓取有超时/防盗链风险，所以先尝试抓取；失败时回退为原始 URL，
    让模型网关自己尝试抓（部分图源这条能成）。
    """
    if url.startswith("data:image/"):
        return url, None
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ImageCaptioner/1.0)"},
            )
        ct = resp.headers.get("content-type", "")
        if resp.status_code == 200 and _looks_like_image(ct) and resp.content:
            # 限制 8MB，避免超大图撑爆 256MB 容器
            if len(resp.content) > 8 * 1024 * 1024:
                return None, "图片超过 8MB 限制"
            return _data_url(resp.content, ct), None
        return None, f"抓取失败：HTTP {resp.status_code}, content-type={ct!r}"
    except Exception as exc:  # noqa: BLE001
        return None, f"抓取异常：{type(exc).__name__}: {exc}"


@app.get("/api/health")
async def health():
    token = os.getenv("AI_BUILDER_TOKEN", "")
    return {"ok": True, "token_injected": bool(token)}


@app.get("/api/describe")
async def describe(
    url: str = Query(..., description="图片 URL"),
    task: str = Query("请用中文一句话描述这张图片", description="描述要求"),
    model: str = Query(DEFAULT_MODEL, description="视觉模型 id"),
):
    token = os.getenv("AI_BUILDER_TOKEN", "")
    if not token:
        return JSONResponse(
            {"error": "服务端未检测到 AI_BUILDER_TOKEN，请确认已部署到 AI Builders Space"},
            status_code=500,
        )

    # 1) 尽量把图片抓成 data URL（最稳）
    image_url, fetch_err = await fetch_image_as_data_url(url)
    used = "data-url"
    if image_url is None:
        # 2) 回退：把原始 URL 交给网关，让它服务端去抓
        image_url = url
        used = "origin-url"

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": task},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        # gemini 系列给足预算，避免小 budget 被思考耗尽返回空
        "max_tokens": 1024,
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        data = resp.json()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"error": f"调用模型异常：{type(exc).__name__}: {exc}"}, status_code=502
        )

    if resp.status_code != 200 or "choices" not in data:
        detail = data.get("detail", data) if isinstance(data, dict) else data
        return JSONResponse(
            {"error": f"模型返回错误：{detail}", "image_source": used, "fetch_error": fetch_err},
            status_code=502,
        )

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = ""

    if not content or not content.strip():
        # data URL 失败时，换原始 URL 再试一次（部分模型只认 URL）
        if used == "data-url":
            payload["messages"][0]["content"][1]["image_url"]["url"] = url
            try:
                async with httpx.AsyncClient(timeout=90.0) as client:
                    resp2 = await client.post(
                        f"{API_BASE}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                data2 = resp2.json()
                content = data2["choices"][0]["message"]["content"] or ""
            except Exception:  # noqa: BLE001
                content = ""

    return {
        "description": content.strip(),
        "model": data.get("model", model),
        "image_source": used,
        "fetch_error": fetch_err,
    }


# 静态页面挂载到最后（根路径 SPA）
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
