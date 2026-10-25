#!/usr/bin/env python3
"""Async HTTP load & rate-limit verification tool for deployed Findwise instances."""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx


async def run_load(base_url: str, total: int, concurrency: int, endpoint: str) -> dict[str, object]:
    sem = asyncio.Semaphore(concurrency)
    results: list[tuple[int, float]] = []

    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        products = (await client.get("/api/v1/products?limit=10")).json()
        if not products:
            raise RuntimeError("No products returned by API")
        asin = products[0]["asin"]
        question = (products[0].get("examples") or ["Does this work well?"])[0]

        async def _one(i: int) -> None:
            async with sem:
                t0 = time.perf_counter()
                payload = {"asin": asin, "question": f"{question} (probe {i})" if endpoint == "ask" else question}
                path = "/api/v1/ask" if endpoint == "ask" else "/api/v1/retrieve"
                r = await client.post(path, json=payload)
                results.append((r.status_code, round((time.perf_counter() - t0) * 1000, 1)))

        t_all = time.perf_counter()
        await asyncio.gather(*[_one(i) for i in range(total)])
        wall = round(time.perf_counter() - t_all, 2)

    by_status: dict[int, int] = {}
    lats = []
    for code, ms in results:
        by_status[code] = by_status.get(code, 0) + 1
        if code == 200:
            lats.append(ms)
    lats.sort()
    return {
        "base_url": base_url,
        "endpoint": endpoint,
        "total": total,
        "concurrency": concurrency,
        "wall_seconds": wall,
        "status_counts": by_status,
        "p50_ms": lats[len(lats) // 2] if lats else None,
        "p95_ms": lats[int(len(lats) * 0.95)] if lats else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:6060")
    p.add_argument("--total", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--endpoint", choices=("retrieve", "ask"), default="retrieve")
    args = p.parse_args()
    print(json.dumps(asyncio.run(run_load(args.url, args.total, args.concurrency, args.endpoint)), indent=2))


if __name__ == "__main__":
    main()
