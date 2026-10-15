"""Catalog browsing and passage inspection REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

router = APIRouter(prefix="/api/v1/products", tags=["Catalog"])


@router.get("")
def list_products(request: Request, q: str = Query(default="", max_length=120), limit: int = Query(default=30, ge=1, le=60)):
    svc = request.app.state.service
    return svc.catalog.search_products(query=q, limit=limit)


@router.get("/{asin}")
def get_product(request: Request, asin: str):
    svc = request.app.state.service
    prod = svc.catalog.get_product(asin)
    if prod is None:
        raise HTTPException(status_code=404, detail="Unknown product ASIN.")
    return prod


@router.get("/{asin}/passages")
def get_product_passages(request: Request, asin: str, limit: int = Query(default=20, ge=1, le=100)):
    svc = request.app.state.service
    if not svc.catalog.has_product(asin):
        raise HTTPException(status_code=404, detail="Unknown product ASIN.")
    passages = svc.catalog.get_passages(asin)
    return {"asin": asin, "total_passages": len(passages), "passages": passages[:limit]}
