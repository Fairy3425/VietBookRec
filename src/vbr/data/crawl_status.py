"""Print a one-screen status of the running crawl.  Usage: python -m vbr.data.crawl_status [--raw data/raw]"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from vbr.data.crawl import iter_jsonl, read_done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    raw = Path(ap.parse_args().raw)

    n_reviews, books, users = 0, set(), set()
    for r in iter_jsonl(raw / "reviews.jsonl.gz"):  # streamed: the file is too big for a list of dicts
        n_reviews += 1
        books.add(r.get("_product_id"))
        users.add(r.get("customer_id"))
    books_done = read_done(raw / "reviews.done")
    counts: dict[int, int] = {}
    for r in iter_jsonl(raw / "listings.jsonl.gz"):
        if r.get("id"):
            counts[int(r["id"])] = max(counts.get(int(r["id"]), 0), int(r.get("review_count") or 0))
    target = {p: n for p, n in counts.items() if n >= 3}
    pages_total = sum(math.ceil(n / 20) for n in target.values())
    pages_done = sum(math.ceil(target.get(int(p), 0) / 20) for p in books_done)

    print(f"Thời điểm        : {time.strftime('%H:%M:%S')}")
    print(f"Review đã lấy    : {n_reviews:,} (từ {len(books):,} sách, {len(users):,} user)")
    print(f"Sách đã xong     : {len(books_done):,}/{len(target):,}")
    print(f"Trang review     : ~{pages_done:,}/{pages_total:,} ({100 * pages_done / max(pages_total, 1):.1f}%)")
    print(f"Chi tiết sản phẩm: {len(read_done(raw / 'products.done')):,}")
    for f in sorted(raw.glob("pacing_*.json")):
        pace = json.loads(f.read_text(encoding="utf-8"))
        state = "đã từng bị chặn" if pace.get("cautious") else "chưa bị chặn"
        print(f"Tốc độ {f.stem[7:]:<10}: {60 / pace['interval']:.0f} request/phút ({state})")
    log = raw / "crawl.log"
    if log.exists():
        print("\nLog gần nhất:")
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]:
            print("  " + line[:160])


if __name__ == "__main__":
    main()
