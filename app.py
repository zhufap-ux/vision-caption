"""图片描述服务：部署在 AI Builders Space 上。

架构说明：
- 前端页面与本后端同源（都在 xxx.ai-builders.space 域名下），无 CORS 问题。
- 本后端用平台自动注入的 AI_BUILDER_TOKEN，服务端调用 space.ai-builders.com 的视觉模型，
  也不受浏览器 CORS 限制。
- 用户不填任何 Key。

隐私约定（本地上传链路）：
- 图片以 data URL 放在 POST 请求体里，不进 URL / 访问日志 / 浏览器历史。
- 服务端纯内存处理：不写文件、不入库、不打印图片内容或 base64，处理完即丢弃。
- /api/* 响应统一 Cache-Control: no-store，禁止浏览器/代理缓存。
- EXIF（GPS/设备/时间）在浏览器端 canvas 重绘时剥离，服务端拿到的已是纯像素。
"""

import base64
import json
import os
import threading
from datetime import datetime, timezone, timedelta

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="图片描述服务")

# 平台注入的 token；LLM 网关地址固定
API_BASE = "https://space.ai-builders.com/backend/v1"
DEFAULT_MODEL = "gemini-3.8-flash"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# 网关偶发会把请求路由到临时故障的上游（如 mistral.run 502）。按此顺序自动降级重试。
FALLBACK_MODELS = ["gemini-3.8-flash", "gpt-5", "grok-4-fast", "gemini-4-argon"]

# 静态页面挂到根路径（放在 /api 注册之后，避免路由抢占）
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# ===== 极简调用计数器 =====
# 只累计三个纯数字：成功描述次数、按日期分布、首末时间。
# 绝不记录 IP、图片、描述内容或任何请求正文，符合隐私约定。
# 存储：优先应用目录下的 JSON 文件（原子写）；只读文件系统时降级到内存。
# 注意：平台容器深度休眠/重新部署会重建实例，文件与内存都会重置——
# 这是"本次运行以来"的计数，不是永久累计；每次计数会打印一行纯数字到运行日志便于追溯。
_STATS_LOCK = threading.Lock()
_MEM_STATS = None  # 文件不可写时的内存兜底
# 优先应用目录（若将来挂卷可持久），不可写再退到 /tmp
_STATS_CANDIDATES = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".usage_stats.json"),
    os.path.join("/tmp", "vision-caption-usage.json"),
]


def _blank_stats() -> dict:
    return {"total": 0, "days": {}, "first": None, "last": None}


def _stats_path() -> str | None:
    """返回第一个可写的统计文件路径；都不可写则返回 None（用内存兜底）。"""
    for p in _STATS_CANDIDATES:
        d = os.path.dirname(p)
        if os.access(d, os.W_OK):
            return p
    return None


def _load_stats() -> dict:
    global _MEM_STATS
    path = _stats_path()
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("total"), int):
                data.setdefault("days", {})
                data.setdefault("first", None)
                data.setdefault("last", None)
                return data
        except Exception:  # noqa: BLE001
            pass
    return dict(_MEM_STATS) if _MEM_STATS else _blank_stats()


def _save_stats(data: dict) -> None:
    global _MEM_STATS
    _MEM_STATS = dict(data)  # 内存始终同步一份
    path = _stats_path()
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        pass  # 只读环境：保留内存兜底


def _bump_usage() -> int:
    """成功返回一次描述后调用：计数 +1，返回累计次数。线程安全。"""
    with _STATS_LOCK:
        s = _load_stats()
        s["total"] = s.get("total", 0) + 1
        # 北京时间（UTC+8）按天归档，与看板其他部分一致
        day = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
        days = s.get("days") or {}
        days[day] = days.get(day, 0) + 1
        s["days"] = days
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not s.get("first"):
            s["first"] = now
        s["last"] = now
        _save_stats(s)
        # 纯数字日志，便于从运行日志追溯；不含任何请求内容
        print(f"[USAGE] total={s['total']} day={day}", flush=True)
        return s["total"]


@app.middleware("http")
async def _no_store(request: Request, call_next):
    """API 响应禁止缓存；静态页面保持默认以便正常加载。"""
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
    return response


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
            if len(resp.content) > MAX_IMAGE_BYTES:
                return None, "图片超过 8MB 限制"
            return _data_url(resp.content, ct), None
        return None, f"抓取失败：HTTP {resp.status_code}, content-type={ct!r}"
    except Exception as exc:  # noqa: BLE001
        return None, f"抓取异常：{type(exc).__name__}: {exc}"


async def _call_vision_once(
    image_url: str, task: str, model: str, token: str
) -> tuple[str | None, dict | None, str | None]:
    """单次调用视觉模型。返回 (描述文本, 原始响应, 错误信息)。

    只把图片 data URL 作为请求体发给模型网关；不落盘、不打印请求内容。
    """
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
    except Exception as exc:  # noqa: BLE001
        return None, None, f"调用模型异常：{type(exc).__name__}: {exc}"

    if resp.status_code != 200:
        return None, None, f"HTTP {resp.status_code}：{resp.text[:200]}"

    try:
        data = resp.json()
    except Exception as exc:  # noqa: BLE001
        return None, None, f"响应解析失败：{type(exc).__name__}: {resp.text[:200]}"

    if "choices" not in data:
        detail = data.get("detail", data) if isinstance(data, dict) else data
        return None, data, f"模型返回错误：{detail}"

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = ""
    return content, data, None


def _is_transient(error: str | None) -> bool:
    """判断是否是可重试的临时故障（网关 5xx / 上游 bad gateway / 超时 / 连接异常）。

    401/400 之类的永久性错误不重试，避免浪费时间。
    """
    if not error:
        return False
    e = error.lower()
    return any(
        kw in e
        for kw in (
            "502", "503", "504", "500", "bad gateway", "temporarily unavailable",
            "timeout", "timed out", "调用模型异常", "响应解析失败",
        )
    )


async def _call_vision(
    image_url: str, task: str, model: str, token: str
) -> tuple[str | None, dict | None, str | None]:
    """调用视觉模型，遇到临时网关故障时按顺序换模型重试。

    平台网关偶发会把请求路由到故障上游（如 mistral.run 返回 502 Bad gateway），
    此时换一个模型重试通常就能成功。始终返回最后一次的结果与错误。
    """
    # 用户指定模型时优先用它，随后依次降级；默认模型已在列表首位则直接用列表
    order = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_error = "未知错误"
    for m in order:
        content, data, error = await _call_vision_once(image_url, task, m, token)
        if error is None:
            return content, data, None
        last_error = f"[{m}] {error}"
        if not _is_transient(error):
            break  # 永久性错误（如认证失败）不换模型
    return None, None, last_error


def _token_error():
    return JSONResponse(
        {"error": "服务端未检测到 AI_BUILDER_TOKEN，请确认已部署到 AI Builders Space"},
        status_code=500,
    )


@app.get("/api/health")
async def health():
    token = os.getenv("AI_BUILDER_TOKEN", "")
    return {"ok": True, "token_injected": bool(token)}


@app.get("/api/stats")
async def stats():
    """返回匿名使用统计（仅次数与日期，不含任何用户/图片信息）。"""
    s = _load_stats()
    return {
        "total": s.get("total", 0),
        "days": s.get("days", {}),
        "first": s.get("first"),
        "last": s.get("last"),
    }


@app.get("/api/describe")
async def describe(
    url: str = Query(..., description="图片 URL"),
    task: str = Query("请用中文一句话描述这张图片", description="描述要求"),
    model: str = Query(DEFAULT_MODEL, description="视觉模型 id"),
):
    token = os.getenv("AI_BUILDER_TOKEN", "")
    if not token:
        return _token_error()

    # 1) 尽量把图片抓成 data URL（最稳）
    image_url, fetch_err = await fetch_image_as_data_url(url)
    used = "data-url"
    if image_url is None:
        # 2) 回退：把原始 URL 交给网关，让它服务端去抓
        image_url = url
        used = "origin-url"

    content, data, err = await _call_vision(image_url, task, model, token)
    if err:
        return JSONResponse(
            {"error": err, "image_source": used, "fetch_error": fetch_err},
            status_code=502,
        )

    if not content or not content.strip():
        # data URL 失败时，换原始 URL 再试一次（部分模型只认 URL）
        if used == "data-url":
            content2, data2, err2 = await _call_vision(url, task, model, token)
            if content2 and content2.strip():
                content, data = content2, data2

    _bump_usage()  # 仅在成功产出描述后计一次有效调用
    return {
        "description": (content or "").strip(),
        "model": (data or {}).get("model", model),
        "image_source": used,
        "fetch_error": fetch_err,
    }


class UploadRequest(BaseModel):
    image: str  # data URL，形如 data:image/jpeg;base64,....
    task: str = "请用中文一句话描述这张图片"
    model: str = DEFAULT_MODEL


@app.post("/api/describe_upload")
async def describe_upload(req: UploadRequest):
    """本地上传图片描述：图片以 data URL 放在 POST 请求体里。

    服务端只做校验后直接转给视觉模型，全程内存处理、不落盘、不记日志。
    """
    token = os.getenv("AI_BUILDER_TOKEN", "")
    if not token:
        return _token_error()

    image = req.image or ""
    if not image.startswith("data:image/"):
        return JSONResponse({"error": "图片数据格式不正确（需为 data:image/...）"}, status_code=400)

    # 仅校验大小，绝不打印 / 存储图片内容
    try:
        _, b64 = image.split(",", 1)
        raw = base64.b64decode(b64, validate=True)
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "图片数据解析失败"}, status_code=400)
    if not raw:
        return JSONResponse({"error": "图片数据为空"}, status_code=400)
    if len(raw) > MAX_IMAGE_BYTES:
        return JSONResponse({"error": "图片超过 8MB 限制"}, status_code=400)

    content, data, err = await _call_vision(image, req.task, req.model, token)
    if err:
        return JSONResponse({"error": err}, status_code=502)

    _bump_usage()  # 仅在成功产出描述后计一次有效调用
    return {
        "description": (content or "").strip(),
        "model": (data or {}).get("model", req.model),
        "image_source": "upload",
    }


# 静态页面挂载到最后（根路径 SPA）
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
