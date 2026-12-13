"""
Minimal in-memory per-IP rate limiting, to protect the LLM API key and the
server's CPU on a public deployment. Not distributed or durable: fine for a
single-instance demo; use Redis (or the platform's rate limiting) if you
scale beyond one instance.

Two separate buckets:
  - chat:   questions cost a Gemini call
  - ingest: indexing a repo costs a clone plus CPU-heavy embedding, so it
            gets a much lower limit

Client IP behind a proxy: on Render (and most platforms) requests arrive
through a proxy, so request.client.host is the *proxy's* address and every
visitor would share one bucket. Setting TRUSTED_PROXY_HOPS=1 makes the
limiter use the address your proxy appended to X-Forwarded-For (the
rightmost entry). Entries further left are written by the client and can be
faked, which is why trusting the whole header (e.g. uvicorn's
--forwarded-allow-ips='*') would let anyone dodge the limit.
Leave it at 0 when nothing sits in front of the app (local runs).
"""
import time
from collections import defaultdict

from fastapi import HTTPException, Request

from app.config import settings

_hits: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))


def client_ip(request: Request) -> str:
    hops = settings.trusted_proxy_hops
    forwarded = request.headers.get("x-forwarded-for", "")
    if hops > 0 and forwarded:
        entries = [e.strip() for e in forwarded.split(",") if e.strip()]
        if len(entries) >= hops:
            return entries[-hops]
    return request.client.host if request.client else "unknown"


def _enforce(bucket: str, limit: int, request: Request) -> None:
    ip = client_ip(request)
    now = time.time()
    window_start = now - 3600
    hits = [t for t in _hits[bucket][ip] if t > window_start]
    if len(hits) >= limit:
        _hits[bucket][ip] = hits
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} per hour). Try again later.",
        )
    hits.append(now)
    _hits[bucket][ip] = hits
    # Drop idle IPs so the table doesn't grow forever.
    if len(_hits[bucket]) > 10_000:
        for key in [k for k, v in _hits[bucket].items() if not v or v[-1] <= window_start]:
            del _hits[bucket][key]


def enforce_rate_limit(request: Request) -> None:
    """Chat questions."""
    _enforce("chat", settings.max_requests_per_ip_per_hour, request)


def enforce_ingest_rate_limit(request: Request) -> None:
    """Repository indexing jobs."""
    _enforce("ingest", settings.max_ingest_jobs_per_ip_per_hour, request)
