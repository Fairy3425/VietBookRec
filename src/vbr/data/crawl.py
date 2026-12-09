"""Resumable, adaptively-paced crawler for Tiki "Sách tiếng Việt" (category 316 under Nhà Sách Tiki 8322).

Stages (each resumable; re-running skips completed work):
  1. tree      category tree under the root                  -> categories.jsonl.gz
  2. listings  product ids + review_count from every leaf (Tiki caps a listing at 50 pages x 40)
  3. reviews   every review page, books with most reviews first -> reviews.jsonl.gz
  4. products  /api/v2/products/{id} detail, only for books reviewed by >= --min-reviewers distinct users

Politeness: one adaptive Pacer per API endpoint (listings / reviews / products / other). Each slows down and
pauses when its endpoint signals overload or blocking (403/428/429/503, or a 200 that is not JSON), honours
Retry-After, speeds up slowly after sustained success, and takes a long rest after repeated blocks. Per-endpoint
state means a block on the listing API slows the listing API only, instead of also throttling the review API.
The User-Agent states the academic purpose; no browser impersonation.

Raw API objects are stored unmodified as gzip JSONL under data/raw/. Nothing is imputed here.

Usage (repo root):
  python -m vbr.data.crawl --limit-books 2 --out data/raw/smoke    # smoke test
  python -m vbr.data.crawl                                           # full crawl (resumable, many hours)
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import httpx

API = "https://tiki.vn/api"
OUT_DIR = Path("data/raw")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VietBookRec-academic-crawler",
    "Accept": "application/json",
    "Accept-Language": "vi-VN,vi;q=0.9",
}
VI_BOOKS_ROOT = 316  # "Sách tiếng Việt"
SKIP_LEAF_KEYWORDS = ("tạp chí", "catalogue")  # not books people read and review as books
BLOCK_STATUSES = {403, 428, 429, 503}


class FetchError(RuntimeError):
    """Retries exhausted for one request; the unit of work is left undone and retried on the next run."""


class CrawlAborted(RuntimeError):
    """The server kept blocking after several long rests; stop and let a human decide."""


# --------------------------------------------------------------------------- adaptive pacing
class Pacer:
    """Adaptive spacing of requests to one host. Pure logic + an injectable clock so it is unit-testable."""

    def __init__(
        self,
        interval: float = 1.5,
        min_interval: float = 0.8,
        max_interval: float = 30.0,
        pause: float = 90.0,
        max_pause: float = 900.0,
        max_strikes: int = 6,
        long_rest: float = 1800.0,
        max_long_rests: int = 4,
        state_path: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        jitter: Callable[[], float] = lambda: random.lognormvariate(0, 0.3),
    ) -> None:
        self.interval, self.min_interval, self.max_interval = interval, min_interval, max_interval
        self.base_pause, self.pause, self.max_pause = pause, pause, max_pause
        self.max_strikes, self.long_rest, self.max_long_rests = max_strikes, long_rest, max_long_rests
        self.cautious = False
        self.state_path, self.clock, self.jitter = state_path, clock, jitter
        self.next_slot = 0.0
        self.resume_at = 0.0
        self.strikes = 0
        self.ok_streak = 0
        self.n_blocks = 0
        self.n_long_rests = 0
        self.sent: list[float] = []
        if state_path and state_path.exists():
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.interval = float(saved.get("interval", interval))
            self.cautious = bool(saved.get("cautious", False))

    @property
    def per_min(self) -> float:
        return 60.0 / self.interval

    def reserve(self) -> float:
        """Reserve the next send slot; returns how long the caller must wait before sending."""
        now = self.clock()
        start = max(now, self.next_slot, self.resume_at)
        self.next_slot = start + max(self.interval * self.jitter(), self.min_interval * 0.7)
        self.sent.append(start)
        if len(self.sent) > 500:
            self.sent = self.sent[-500:]
        return start - now

    def success(self) -> None:
        self.ok_streak += 1
        if self.ok_streak % 25 == 0:
            self.strikes = 0
            self.pause = max(self.base_pause, self.pause * 0.9)
        step, factor = (150, 0.95) if self.cautious else (50, 0.9)
        if self.ok_streak % step == 0 and self.interval > self.min_interval:
            self.interval = max(self.min_interval, self.interval * factor)
            self._save()

    def blocked(self, reason: str, retry_after: float = 0.0) -> str:
        """Register a block signal; returns a log line. Raises CrawlAborted when blocking persists."""
        now = self.clock()
        if now < self.resume_at:  # already resting because of a parallel request
            return ""
        recent = sum(1 for t in self.sent if now - t <= 60)
        self.n_blocks += 1
        self.strikes += 1
        self.ok_streak = 0
        self.cautious = True
        self.interval = min(self.max_interval, self.interval * 1.25)
        if self.strikes >= self.max_strikes:
            self.n_long_rests += 1
            self.strikes = 0
            if self.n_long_rests > self.max_long_rests:
                self._save()
                raise CrawlAborted(f"blocked repeatedly after {self.max_long_rests} long rests ({reason})")
            rest = max(retry_after, self.long_rest)
            msg = f"{reason}: {self.max_strikes} blocks in a row, long rest {rest/60:.0f} min"
        else:
            rest = max(retry_after, self.pause) * random.uniform(1.0, 1.15)
            self.pause = min(self.max_pause, self.pause * 1.6)
            msg = f"{reason}: {recent} req in last minute, pause {rest:.0f}s"
        self.resume_at = now + rest
        self._save()
        return f"{msg}, new pace {self.per_min:.0f} req/min"

    def rearm(self) -> None:
        """Forget the strikes that triggered CrawlAborted so the endpoint can be tried again later."""
        self.strikes = 0
        self.n_long_rests = 0
        self.ok_streak = 0

    def _save(self) -> None:
        if self.state_path:
            self.state_path.write_text(
                json.dumps({"interval": round(self.interval, 3), "cautious": self.cautious}), encoding="utf-8"
            )


# --------------------------------------------------------------------------- storage helpers
def append_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream gzip JSONL one record at a time, tolerating a truncated tail (file being written or a hard kill).
    Use this for the review file: ~1.5 KB per raw review, so a full list of dicts would need several GB."""
    if not path.exists():
        return
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass
    except (EOFError, gzip.BadGzipFile, OSError):
        return


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def read_done(path: Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").split()) if path.exists() else set()


def mark_done(path: Path, key: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{key}\n")


def log(msg: str) -> None:
    if msg:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# --------------------------------------------------------------------------- HTTP
ENDPOINTS = (("listings", "/blocks/listings"), ("reviews", "/v2/reviews"), ("products", "/v2/products/"))


def endpoint_of(url: str) -> str:
    return next((name for name, marker in ENDPOINTS if marker in url), "other")


class Client:
    def __init__(self, state_dir: Path | None = None, pacer_overrides: dict[str, dict[str, Any]] | None = None) -> None:
        self.state_dir = state_dir
        self.pacer_overrides = pacer_overrides or {}
        self.pacers: dict[str, Pacer] = {}
        self.n_requests = 0
        self.n_failed = 0

    def pacer(self, endpoint: str) -> Pacer:
        """The pacer of one endpoint, with its state persisted in <state_dir>/pacing_<endpoint>.json."""
        if endpoint not in self.pacers:
            path = self.state_dir / f"pacing_{endpoint}.json" if self.state_dir else None
            self.pacers[endpoint] = Pacer(state_path=path, **self.pacer_overrides.get(endpoint, {}))
        return self.pacers[endpoint]

    @property
    def n_blocks(self) -> int:
        return sum(p.n_blocks for p in self.pacers.values())

    async def __aenter__(self) -> Client:
        self.http = httpx.AsyncClient(headers=HEADERS, timeout=25.0, follow_redirects=True)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.http.aclose()

    async def get(self, url: str, params: dict[str, Any] | None = None, retries: int = 6) -> dict[str, Any] | None:
        """JSON on success, None on a genuine 404, FetchError when retries are exhausted."""
        last = "?"
        endpoint = endpoint_of(url)
        pacer = self.pacer(endpoint)
        for _ in range(retries):
            await asyncio.sleep(pacer.reserve())
            self.n_requests += 1
            try:
                r = await self.http.get(url, params=params)
            except httpx.HTTPError as e:
                last = type(e).__name__
                await asyncio.sleep(random.uniform(3, 8))
                continue
            if r.status_code == 404:
                return None
            is_json = "json" in r.headers.get("content-type", "")
            if r.status_code == 200 and is_json:
                try:
                    data = r.json()
                except ValueError:
                    data = None
                if data is not None:
                    pacer.success()
                    return data
            last = f"HTTP {r.status_code}{'' if is_json else ' non-JSON'}"
            if r.status_code in BLOCK_STATUSES or (r.status_code == 200 and not is_json):
                ra = r.headers.get("Retry-After", "")
                msg = pacer.blocked(last, float(ra) if ra.isdigit() else 0.0)
                log(f"[{endpoint}] {msg}" if msg else "")
            elif 400 <= r.status_code < 500:  # client error: retrying cannot help
                self.n_failed += 1
                raise FetchError(f"{last}: {url} {params}")
            else:
                await asyncio.sleep(random.uniform(2, 5))
        self.n_failed += 1
        raise FetchError(f"{last} after {retries} tries: {url} {params}")


async def gather_limited(coros: Iterable[Any], limit: int) -> None:
    """Run with at most `limit` in flight; if one fails (e.g. CrawlAborted), cancel the rest and re-raise."""
    sem = asyncio.Semaphore(limit)

    async def run(co: Any) -> None:
        try:
            async with sem:
                await co
        finally:
            co.close()  # silences "never awaited" when cancelled before it started

    tasks = [asyncio.ensure_future(run(co)) for co in coros]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


# --------------------------------------------------------------------------- stages
async def stage_tree(c: Client, root: int) -> list[dict[str, Any]]:
    path = OUT_DIR / "categories.jsonl.gz"
    cached = read_jsonl(path)
    if cached:
        return cached
    cats: list[dict[str, Any]] = []
    frontier = [root]
    while frontier:
        parent = frontier.pop()
        data = await c.get(f"{API}/v2/categories", {"parent_id": parent})  # FetchError aborts: tree must be complete
        for cat in (data or {}).get("data", []):
            cats.append(cat)
            if not cat.get("is_leaf"):
                frontier.append(cat["id"])
    append_jsonl(path, cats)
    return cats


async def stage_listings(c: Client, cats: list[dict[str, Any]], max_leaves: int, max_pages: int) -> dict[int, int]:
    path = OUT_DIR / "listings.jsonl.gz"
    done_path = OUT_DIR / "listings.done"
    done = read_done(done_path)
    leaves = [
        cat["id"]
        for cat in cats
        if cat.get("is_leaf") and not any(k in str(cat.get("name", "")).lower() for k in SKIP_LEAF_KEYWORDS)
    ]
    if max_leaves:
        leaves = leaves[:max_leaves]
    todo = [x for x in leaves if str(x) not in done]
    log(f"[listings] {len(leaves)} leaves, {len(todo)} to crawl")

    async def crawl_leaf(cat_id: int) -> None:
        page, last_page = 1, 1
        while page <= last_page:
            try:
                data = await c.get(
                    f"{API}/personalish/v1/blocks/listings",
                    {"limit": 40, "category": cat_id, "page": page, "sort": "top_seller"},
                )
            except FetchError as e:
                log(f"[listings] FAILED leaf {cat_id} page {page}: {e} (retry next run)")
                return
            items = (data or {}).get("data", [])
            append_jsonl(path, ({"_category": cat_id, "_page": page, **it} for it in items))
            last_page = min(max_pages, int(((data or {}).get("paging") or {}).get("last_page") or 1))
            if not items:
                break
            page += 1
        mark_done(done_path, str(cat_id))

    await gather_limited((crawl_leaf(x) for x in todo), 2)
    return listing_counts()


def listing_counts() -> dict[int, int]:
    """product_id -> max review_count seen in the listings crawled so far."""
    counts: dict[int, int] = {}
    for r in iter_jsonl(OUT_DIR / "listings.jsonl.gz"):
        if r.get("id"):
            pid = int(r["id"])
            counts[pid] = max(counts.get(pid, 0), int(r.get("review_count") or 0))
    return counts


async def probe_review_page_size(c: Client, product_id: int) -> int:
    """Use limit=50 if the API honours it (2.5x fewer requests), else the documented 20."""
    try:
        data = await c.get(f"{API}/v2/reviews", {"product_id": product_id, "limit": 50, "page": 1})
    except FetchError:
        return 20
    per_page = int(((data or {}).get("paging") or {}).get("per_page") or 0)
    return 50 if per_page == 50 else 20


async def stage_reviews(
    c: Client, review_counts: dict[int, int], min_reviews: int, page_size: int, deadline: float | None = None
) -> bool:
    """Crawl reviews, most-reviewed books first. With a `deadline` (time.monotonic()), books not yet started
    when it passes are left for later; books in progress are finished. Returns True if no book was left."""
    path = OUT_DIR / "reviews.jsonl.gz"
    meta_path = OUT_DIR / "review_summaries.jsonl.gz"
    done_path = OUT_DIR / "reviews.done"
    done = read_done(done_path)
    todo = sorted(
        (pid for pid, n in review_counts.items() if n >= min_reviews and str(pid) not in done),
        key=lambda pid: -review_counts[pid],  # most-reviewed first: most user overlap per request
    )
    total_pages = sum(-(-review_counts[p] // page_size) for p in todo)
    log(f"[reviews] {len(todo)} books to crawl, ~{total_pages} pages at {page_size}/page")
    t0, finished, pages_done, left = time.monotonic(), 0, 0, 0
    est_pages_finished = 0  # listing-based page estimate of the finished books (listing counts undercount)

    async def one(pid: int) -> None:
        nonlocal finished, pages_done, left, est_pages_finished
        if deadline is not None and time.monotonic() >= deadline:
            left += 1
            return
        page, last_page = 1, 1
        while page <= last_page:
            try:
                data = await c.get(
                    f"{API}/v2/reviews",
                    {"product_id": pid, "limit": page_size, "page": page, "sort": "id|asc",
                     "include": "comments,contribute_info"},
                )
            except FetchError as e:  # partial pages are de-duplicated by review id in normalize
                log(f"[reviews] FAILED {pid} page {page}: {e} (retry next run)")
                return
            rows = (data or {}).get("data", [])
            append_jsonl(path, ({"_product_id": pid, **r} for r in rows))
            paging = (data or {}).get("paging") or {}
            if page == 1:
                keys = ("stars", "rating_average", "reviews_count", "attribute_vote_summary")
                summary = {k: (data or {}).get(k) for k in keys}
                append_jsonl(meta_path, [{"_product_id": pid, "paging_total": paging.get("total"), **summary}])
            last_page = int(paging.get("last_page") or 1)
            pages_done += 1
            if not rows:
                break
            page += 1
        mark_done(done_path, str(pid))
        finished += 1
        est_pages_finished += -(-review_counts[pid] // page_size)
        if finished % 25 == 0 or finished == len(todo):
            el = (time.monotonic() - t0) / 60
            rate = pages_done / max(el, 1e-6)
            # rescale the estimate of the remaining books by the observed real/estimated page ratio
            ratio = pages_done / max(est_pages_finished, 1)
            left_pages = max(total_pages - est_pages_finished, 0) * ratio
            eta = left_pages / max(rate, 1e-6) / 60
            log(f"[reviews] {finished}/{len(todo)} books, {pages_done} pages done (~{left_pages:.0f} left), "
                f"{rate:.0f} pages/min (pace {c.pacer('reviews').per_min:.0f}/min), ETA ~{eta:.1f} h")

    await gather_limited((one(p) for p in todo), 2)
    if left:
        log(f"[reviews] paused with {left} books left (time to retry listings)")
    return left == 0


def reviewers_per_product(path: Path) -> dict[int, int]:
    users: dict[int, set[Any]] = defaultdict(set)
    for r in iter_jsonl(path):
        users[int(r["_product_id"])].add(r.get("customer_id"))
    return {p: len(u) for p, u in users.items()}


async def stage_products(c: Client, product_ids: list[int]) -> None:
    path = OUT_DIR / "products.jsonl.gz"
    done_path = OUT_DIR / "products.done"
    done = read_done(done_path)
    todo = [p for p in product_ids if str(p) not in done]
    log(f"[products] {len(todo)} product details to fetch")

    async def one(pid: int) -> None:
        try:
            data = await c.get(f"{API}/v2/products/{pid}")
        except FetchError as e:
            log(f"[products] FAILED {pid}: {e} (retry next run)")
            return
        if data and data.get("id"):
            append_jsonl(path, [data])
        mark_done(done_path, str(pid))

    await gather_limited((one(p) for p in todo), 2)


# --------------------------------------------------------------------------- main
async def main_async(args: argparse.Namespace) -> None:
    global OUT_DIR
    OUT_DIR = Path(args.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.limit_books)
    started = time.time()
    # listings: give up for this run after N blocks in a row (no long rest) and move on to reviews
    overrides = {"listings": {"max_strikes": args.listing_switch_after, "max_long_rests": 0}}
    async with Client(state_dir=OUT_DIR, pacer_overrides=overrides) as c:
        try:
            cats = await stage_tree(c, args.root)
            log(f"[tree] {len(cats)} categories, {sum(1 for x in cats if x.get('is_leaf'))} leaves")
            # The listing API gets blocked, the review API does not: when listings are blocked
            # (--listing-switch-after blocks in a row) crawl reviews for --listing-retry-min minutes, then try
            # listings again; books found in the meantime join the review queue on the next round.
            listing_open, attempts, page_size = not args.skip_listing, 0, args.page_size
            while True:
                if listing_open:
                    attempts += 1
                    try:
                        await stage_listings(c, cats, max_leaves=2 if smoke else 0, max_pages=1 if smoke else 50)
                        listing_open = False
                        log("[listings] complete")
                    except CrawlAborted as e:
                        c.pacer("listings").rearm()
                        if attempts >= args.max_listing_attempts:
                            listing_open = False
                            log(f"[ABORTED] listings still blocked after {attempts} attempts ({e}); re-run to finish.")
                        else:
                            log(f"[listings] blocked ({e}); reviews for {args.listing_retry_min:g} min, then retry "
                                f"(attempt {attempts}/{args.max_listing_attempts})")
                counts = listing_counts()
                log(f"[listings] {len(counts)} unique products, "
                    f"{sum(n >= args.min_reviews for n in counts.values())} with >= {args.min_reviews} reviews")
                if smoke:
                    mid = {p: n for p, n in counts.items() if 30 <= n <= 300}
                    counts = dict(list((mid or counts).items())[: args.limit_books])
                if args.stage in ("listings",):
                    return
                if args.max_books:  # request budget: only the N most-reviewed books (most reviews/users per request)
                    top = sorted((p for p, n in counts.items() if n >= args.min_reviews), key=lambda p: -counts[p])
                    counts = {p: counts[p] for p in top[: args.max_books]}
                    log(f"[budget] reviews limited to the {len(counts)} most-reviewed books")
                if not page_size:
                    page_size = await probe_review_page_size(c, max(counts, key=counts.get))
                    log(f"[reviews] page size {page_size}")
                deadline = time.monotonic() + 60 * args.listing_retry_min if listing_open else None
                no_book_left = await stage_reviews(c, counts, args.min_reviews, page_size, deadline)
                if not listing_open:
                    break
                if no_book_left and deadline is not None:  # review queue empty: wait out the listing block
                    await asyncio.sleep(max(0.0, deadline - time.monotonic()))
            n_rev = reviewers_per_product(OUT_DIR / "reviews.jsonl.gz")
            keep = sorted(p for p, n in n_rev.items() if n >= (1 if smoke else args.min_reviewers))
            await stage_products(c, keep)
        except CrawlAborted as e:
            log(f"[ABORTED] {e}. Data so far is kept; re-run later to resume.")
        finally:
            manifest_path = OUT_DIR / "manifest.json"
            old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
            manifest = {
                "snapshot_started_utc": old.get("snapshot_started_utc")
                or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                "last_run_finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "root_category": args.root,
                "min_reviews": args.min_reviews,
                "min_reviewers_for_detail": args.min_reviewers,
                "limit_books": args.limit_books,
                "user_agent": HEADERS["User-Agent"],
                "runs": old.get("runs", 0) + 1,
                "requests_last_run": c.n_requests,
                "failed_requests_last_run": c.n_failed,
                "blocks_last_run": c.n_blocks,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            log(f"[run end] {c.n_requests} requests, {c.n_failed} failed, {c.n_blocks} blocks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["listings", "all"], default="all")
    ap.add_argument("--root", type=int, default=VI_BOOKS_ROOT)
    ap.add_argument("--skip-listing", action="store_true", help="use listings collected so far; go straight to reviews")
    ap.add_argument("--listing-switch-after", type=int, default=3,
                    help="after this many blocks in a row, leave listings and crawl reviews for a while")
    ap.add_argument("--listing-retry-min", type=float, default=60.0,
                    help="minutes of reviews before listings are tried again (a block is assumed to expire by then)")
    ap.add_argument("--max-listing-attempts", type=int, default=12,
                    help="listing attempts per run; after that the run finishes without them (crawl_all re-runs)")
    ap.add_argument("--max-books", type=int, default=0, help="crawl reviews only for the N most-reviewed books")
    ap.add_argument("--min-reviews", type=int, default=3, help="crawl reviews of books with >= this review_count")
    ap.add_argument("--min-reviewers", type=int, default=3, help="fetch details of books with >= this many reviewers")
    ap.add_argument("--page-size", type=int, default=0, help="review page size (0 = probe 50, else 20)")
    ap.add_argument("--limit-books", type=int, default=0, help="smoke test: only N books, 2 leaves, 1 listing page")
    ap.add_argument("--out", default=str(OUT_DIR), help="output directory for raw gzip JSONL")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
