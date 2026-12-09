import pytest

from vbr.data.crawl import CrawlAborted, Pacer


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make(**kw) -> tuple[Pacer, FakeClock]:
    clock = FakeClock()
    return Pacer(clock=clock, jitter=lambda: 1.0, **kw), clock


def test_requests_are_spaced_by_interval():
    p, clock = make(interval=2.0)
    assert p.reserve() == 0.0
    assert p.reserve() == pytest.approx(2.0)
    assert p.reserve() == pytest.approx(4.0)


def test_block_slows_down_and_pauses():
    p, clock = make(interval=1.0, pause=90.0)
    p.reserve()
    p.blocked("HTTP 429")
    assert p.interval == pytest.approx(1.25)
    assert p.cautious
    assert p.reserve() >= 90.0  # must wait out the pause


def test_pause_grows_with_consecutive_blocks():
    p, clock = make(pause=90.0)
    p.blocked("x")
    clock.t = p.resume_at + 1
    p.blocked("x")
    assert p.resume_at - clock.t >= 90.0 * 1.6


def test_retry_after_is_honoured():
    p, clock = make(pause=10.0)
    p.blocked("HTTP 429", retry_after=300.0)
    assert p.resume_at - clock.t >= 300.0


def test_success_speeds_up_but_not_below_min():
    p, _ = make(interval=1.0, min_interval=0.8)
    for _ in range(50 * 10):
        p.success()
    assert p.interval == pytest.approx(0.8)


def test_cautious_mode_speeds_up_more_slowly():
    p, clock = make(interval=1.0, min_interval=0.1)
    p.blocked("x")
    slowed = p.interval
    for _ in range(149):
        p.success()
    assert p.interval == slowed  # no speed-up before 150 successes once cautious
    p.success()
    assert p.interval < slowed


def test_repeated_blocks_trigger_long_rest_then_abort():
    p, clock = make(max_strikes=3, long_rest=1800.0, max_long_rests=1)
    for _ in range(3):
        clock.t = p.resume_at + 1
        p.blocked("x")
    assert p.resume_at - clock.t == pytest.approx(1800.0)
    with pytest.raises(CrawlAborted):
        for _ in range(3):
            clock.t = p.resume_at + 1
            p.blocked("x")


def test_block_during_rest_is_not_double_counted():
    p, clock = make()
    p.blocked("x")
    assert p.blocked("x") == ""
    assert p.n_blocks == 1


def test_endpoints_have_independent_pacers(tmp_path):
    from vbr.data.crawl import Client, endpoint_of

    assert endpoint_of("https://tiki.vn/api/personalish/v1/blocks/listings") == "listings"
    assert endpoint_of("https://tiki.vn/api/v2/reviews") == "reviews"
    assert endpoint_of("https://tiki.vn/api/v2/products/123") == "products"
    assert endpoint_of("https://tiki.vn/api/v2/categories") == "other"
    c = Client(state_dir=tmp_path)
    before = c.pacer("reviews").interval
    c.pacer("listings").blocked("HTTP 200 non-JSON")
    assert c.pacer("reviews").interval == before
    assert c.pacer("listings").interval > before
    assert (tmp_path / "pacing_listings.json").exists() and c.n_blocks == 1


def test_gather_limited_cancels_siblings_on_abort():
    import asyncio

    from vbr.data.crawl import gather_limited

    ran: list[int] = []

    async def ok(i: int) -> None:
        await asyncio.sleep(0.01 * i)
        ran.append(i)

    async def boom() -> None:
        raise CrawlAborted("blocked")

    with pytest.raises(CrawlAborted):
        asyncio.run(gather_limited([boom(), *(ok(i) for i in range(1, 6))], 2))
    assert len(ran) < 5


def test_listing_pacer_aborts_without_long_rest(tmp_path):
    from vbr.data.crawl import Client

    c = Client(state_dir=tmp_path, pacer_overrides={"listings": {"max_strikes": 3, "max_long_rests": 0}})
    p = c.pacer("listings")
    p.blocked("x")
    p.resume_at = 0
    p.blocked("x")
    p.resume_at = 0
    with pytest.raises(CrawlAborted):
        p.blocked("x")


def test_reviews_stop_starting_books_after_deadline(tmp_path, monkeypatch):
    import asyncio
    import time

    import vbr.data.crawl as crawl

    monkeypatch.setattr(crawl, "OUT_DIR", tmp_path)

    class FakeClient:
        def pacer(self, endpoint):
            return crawl.Pacer()

        async def get(self, url, params=None):
            return {"data": [{"id": params["product_id"]}], "paging": {"last_page": 1}}

    counts = {1: 5, 2: 4, 3: 3}
    assert not asyncio.run(crawl.stage_reviews(FakeClient(), counts, 3, 20, deadline=time.monotonic() - 1))
    assert not (tmp_path / "reviews.done").exists()
    assert asyncio.run(crawl.stage_reviews(FakeClient(), counts, 3, 20, deadline=time.monotonic() + 60))
    assert sorted(crawl.read_done(tmp_path / "reviews.done")) == ["1", "2", "3"]
