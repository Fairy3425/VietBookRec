"""Normalise the raw Tiki crawl (gzip JSONL, possibly still being written) into tidy parquet tables.

Outputs (data/interim/):
  reviews.parquet   one row per review (deduplicated by review id); user id is a salted hash
  products.parquet  one row per product: real metadata from /api/v2/products, else listing fields (flagged)
  normalize_report.json  counts and field coverage

Rules: no imputation (missing stays missing, with a source flag); purchase time comes only from the original
`created_by.purchased_at` field; names, avatars and raw customer ids never leave data/raw.

Usage: python -m vbr.data.normalize [--raw data/raw] [--out data/interim]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from vbr.data.crawl import iter_jsonl, read_jsonl

VN_TZ_OFFSET_S = 7 * 3600  # timeline dates are Vietnam local time strings
SELLER_RE = re.compile(r"^Mua từ nhà bán\s+(.+)$")


def load_salt(raw_dir: Path) -> bytes:
    """Per-dataset secret salt for hashing customer ids; created once, never committed (data/ is gitignored)."""
    path = raw_dir.parent / "salt.txt"
    if not path.exists():
        path.write_text(secrets.token_hex(16), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip().encode()


def hash_user(customer_id: Any, salt: bytes) -> str | None:
    if customer_id in (None, "", 0):
        return None
    return hashlib.sha256(salt + str(customer_id).encode()).hexdigest()[:16]


def parse_local_dt(s: Any) -> float:
    """'YYYY-mm-dd HH:MM:SS' in Vietnam local time -> unix seconds (NaN if absent/unparseable)."""
    try:
        dt = datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return float("nan")
    return (dt - datetime(1970, 1, 1)).total_seconds() - VN_TZ_OFFSET_S


def clean_text(x: Any) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(str(x or "")))
    return re.sub(r"\s+", " ", text).strip()


def review_row(r: dict[str, Any], salt: bytes) -> dict[str, Any]:
    by = r.get("created_by") or {}
    tl = r.get("timeline") or {}
    summary = ((by.get("contribute_info") or {}).get("summary")) or {}
    raw_purchased = by.get("purchased_at")
    seller_obj = r.get("seller") if isinstance(r.get("seller"), dict) else {}
    seller = seller_obj.get("name")
    if not seller:  # older payloads: only the "Mua từ nhà bán X" attribute string
        for a in r.get("attributes") or []:
            m = SELLER_RE.match(str(a))
            if m:
                seller = m.group(1).strip()
    delivery = r.get("delivery_rating") or []
    tags = [str(t) for t in r.get("suggestions") or []]
    return {
        "review_id": int(r["id"]),
        "product_id": int(r.get("_product_id") or r.get("product_id")),
        "user": hash_user(r.get("customer_id") or by.get("id"), salt),
        "rating": int(r["rating"]) if r.get("rating") is not None else None,
        "title": clean_text(r.get("title")),
        "content": clean_text(r.get("content")),
        "created_at": float(r["created_at"]) if r.get("created_at") else float("nan"),
        "purchased_at": float(raw_purchased) if raw_purchased else float("nan"),
        "purchase_time_source": "created_by.purchased_at" if raw_purchased else "missing",
        "is_purchased": by.get("purchased"),  # as returned by the API; None if absent
        "delivery_date": parse_local_dt(tl.get("delivery_date")),
        "timeline_text": str(tl.get("content") or ""),
        "delivery_rating": json.dumps(delivery, ensure_ascii=False) if delivery else None,
        "n_delivery_answers": len(delivery),
        # quick-tag chips the reviewer ticked (e.g. "Giao hàng nhanh", "Chất lượng tốt"): a self-reported
        # aspect signal, kept raw; it is NOT used as a gold label (see labeling/GUIDELINE.md)
        "suggestions": json.dumps(tags, ensure_ascii=False) if tags else None,
        "n_suggestions": len(tags),
        "seller": seller,
        "seller_id": seller_obj.get("id"),
        "spid": r.get("spid"),
        "edition": "; ".join(map(str, r.get("product_attributes") or [])) or None,
        "is_photo": bool(r.get("is_photo")),
        "n_comments": int(r.get("comment_count") or 0),  # comment texts are not kept (they contain names)
        "thank_count": int(r.get("thank_count") or 0),
        "n_images": len(r.get("images") or []),
        "user_total_reviews": summary.get("total_review"),
    }


def spec_value(p: dict[str, Any], code: str) -> Any:
    for s in p.get("specifications") or []:
        for a in s.get("attributes") or []:
            if a.get("code") == code:
                return a.get("value")
    return None


def product_row(p: dict[str, Any]) -> dict[str, Any]:
    cat = p.get("categories") or {}
    crumbs = [str(b.get("name", "")) for b in p.get("breadcrumbs") or []]
    pages = spec_value(p, "number_of_page")
    return {
        "product_id": int(p["id"]),
        "master_id": p.get("master_id"),
        "name": clean_text(p.get("name")),
        "authors": "; ".join(a.get("name", "") for a in p.get("authors") or []) or None,
        "translator": spec_value(p, "dich_gia"),
        "publisher": spec_value(p, "publisher_vn"),
        "manufacturer": spec_value(p, "manufacturer"),
        "n_pages": pd.to_numeric(pages, errors="coerce") if pages is not None else float("nan"),
        "publication_date": spec_value(p, "publication_date"),
        "book_cover": spec_value(p, "book_cover"),
        "leaf_category_id": cat.get("id"),
        "leaf_category": cat.get("name"),
        "category_path": " > ".join(crumbs[:-1]) if crumbs else None,
        "description": clean_text(p.get("description")) or None,
        "short_description": clean_text(p.get("short_description")) or None,
        "price": p.get("price"),
        "list_price": p.get("list_price"),
        "rating_average": p.get("rating_average"),
        "review_count": p.get("review_count"),
        "quantity_sold": (p.get("all_time_quantity_sold") or (p.get("quantity_sold") or {}).get("value")),
        "metadata_source": "product_detail",
    }


def listing_row(it: dict[str, Any], cat_names: dict[int, str]) -> dict[str, Any]:
    return {
        "product_id": int(it["id"]),
        "name": clean_text(it.get("name")),
        "authors": it.get("author_name") or None,  # listing field; may be absent
        "leaf_category_id": it.get("_category"),
        "leaf_category": cat_names.get(it.get("_category")),
        "price": it.get("price"),
        "list_price": it.get("list_price"),
        "rating_average": it.get("rating_average"),
        "review_count": it.get("review_count"),
        "metadata_source": "listing_only",
    }


def normalize(raw: Path, out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    salt = load_salt(raw)

    # streamed in chunks: the raw review file holds ~1.5 KB per review, too big to load as a list of dicts
    frames: list[pd.DataFrame] = []
    chunk: list[dict[str, Any]] = []
    for r in iter_jsonl(raw / "reviews.jsonl.gz"):
        if r.get("id"):
            chunk.append(review_row(r, salt))
        if len(chunk) >= 200_000:
            frames.append(pd.DataFrame(chunk))
            chunk = []
    frames.append(pd.DataFrame(chunk))
    reviews = pd.concat([f for f in frames if len(f)] or [pd.DataFrame()], ignore_index=True)
    n_raw = len(reviews)
    reviews = reviews.drop_duplicates("review_id", keep="last").reset_index(drop=True)

    cats = {int(c["id"]): c.get("name") for c in read_jsonl(raw / "categories.jsonl.gz")}
    detail = {int(p["id"]): product_row(p) for p in read_jsonl(raw / "products.jsonl.gz") if p.get("id")}
    listing: dict[int, dict[str, Any]] = {}
    for it in iter_jsonl(raw / "listings.jsonl.gz"):
        if it.get("id") and int(it["id"]) not in listing:
            listing[int(it["id"])] = listing_row(it, cats)
    reviewed = set(reviews["product_id"]) if len(reviews) else set()
    rows = [detail.get(pid) or listing.get(pid) or {"product_id": pid, "metadata_source": "none"} for pid in reviewed]
    products = pd.DataFrame(rows)

    reviews.to_parquet(out / "reviews.parquet", index=False)
    products.to_parquet(out / "products.parquet", index=False)

    def pct(mask: pd.Series) -> float:
        return round(100.0 * float(mask.mean()), 2) if len(mask) else 0.0

    report = {
        "raw_review_lines": n_raw,
        "reviews": len(reviews),
        "duplicate_review_lines_dropped": n_raw - len(reviews),
        "users": int(reviews["user"].nunique()) if len(reviews) else 0,
        "products_reviewed": len(products),
        "products_with_detail": int((products.get("metadata_source") == "product_detail").sum()) if len(products) else 0,
        "pct_reviews_with_purchased_at": pct(reviews["purchased_at"].notna()) if len(reviews) else 0,
        "pct_reviews_empty_text": pct((reviews["title"] + reviews["content"]).str.len() == 0) if len(reviews) else 0,
        "pct_reviews_empty_content": pct(reviews["content"].str.len() == 0) if len(reviews) else 0,
        "pct_reviews_with_delivery_rating": pct(reviews["n_delivery_answers"] > 0) if len(reviews) else 0,
        "pct_reviews_with_suggestions": pct(reviews["n_suggestions"] > 0) if len(reviews) else 0,
        "pct_reviews_created_before_purchase": pct(reviews["created_at"] < reviews["purchased_at"]) if len(reviews) else 0,
        "top_suggestions": (reviews["suggestions"].dropna().map(json.loads).explode().value_counts().head(15).to_dict()
                            if len(reviews) else {}),
        "rating_distribution": reviews["rating"].value_counts(normalize=True).round(4).sort_index().to_dict()
        if len(reviews)
        else {},
    }
    (out / "normalize_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/interim")
    a = ap.parse_args()
    print(json.dumps(normalize(Path(a.raw), Path(a.out)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
