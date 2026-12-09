"""Item semantic profiles with a fake generator and encoder: verifies static-only metadata,
boilerplate stripping, cache resumption, and prompt-based cache versioning."""

import numpy as np
import pandas as pd

from vbr.features import profiles as pr


def items() -> pd.DataFrame:
    return pd.DataFrame({
        "product_id": [1, 2, 3],
        "name": ["Sách A", "Sách B", "Sách C"],
        "authors": ["Tác giả X", None, "Y"],
        "category_path": ["Nhà Sách Tiki > Sách tiếng Việt > Sách văn học > Tiểu Thuyết", "Root", None],
        "description": ["Truyện về biển. " + BOILER, "x" * 5000, None],
        "short_description": ["ngắn", "ngắn", "chỉ có mô tả ngắn"],
        "price": [123456, 1, 2], "rating_average": [4.7, 1.0, 2.0], "quantity_sold": [98765, 0, 0],
    })


BOILER = "Giá sản phẩm trên Tiki đã bao gồm thuế theo luật hiện hành."


def test_prompt_uses_static_metadata_only():
    it = items()
    chat = pr.item_chat(it.iloc[0])
    user = chat[1]["content"]
    assert "Truyện về biển." in user and "Giá sản phẩm" not in user  # boilerplate cut
    assert "Sách văn học > Tiểu Thuyết" in user and "Nhà Sách Tiki" not in user
    for leaked in ("123456", "4.7", "98765"):
        assert leaked not in user
    assert len(pr.clean_description(it.iloc[1])) == pr.DESCRIPTION_CHARS
    assert pr.clean_description(it.iloc[2]) == "chỉ có mô tả ngắn"
    assert "Tác giả: không rõ" in pr.item_chat(it.iloc[1])[1]["content"]


def fake_generator(calls):
    def gen(chats):
        calls.append(len(chats))
        return [(f"hồ sơ {len(c[1]['content'])}", 100, 7, True) for c in chats]

    return gen


def test_generation_resumes_from_cache(tmp_path):
    calls = []
    first = pr.generate_item_profiles(items().iloc[:2], tmp_path, batch_size=1, generator=fake_generator(calls),
                                      log=lambda s: None)
    assert first["profile"].notna().all() and sum(calls) == 2
    allp = pr.generate_item_profiles(items(), tmp_path, batch_size=2, generator=fake_generator(calls), log=lambda s: None)
    assert sum(calls) == 3  # only the new book was generated
    assert list(allp["product_id"]) == [1, 2, 3] and allp.loc[:1, "profile"].tolist() == first["profile"].tolist()


def test_cache_version_follows_the_prompt(monkeypatch):
    v = pr.profile_version()
    monkeypatch.setattr(pr, "USER_PROMPT", pr.USER_PROMPT + " ")
    assert pr.profile_version() != v


def test_embeddings_are_cached_per_text(tmp_path):
    seen = []

    def enc(texts):
        seen.extend(texts)
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)

    e1 = pr.embed_review_texts(pd.Series(["Hay quá", " hay quá ", "Giao nhanh"]), tmp_path, enc)
    assert len(seen) == 2 and np.allclose(e1[0], e1[1])  # same normalised text embedded once
    e2 = pr.embed_review_texts(pd.Series(["Giao nhanh", "Sách đẹp"]), tmp_path, enc)
    assert seen[-1] == "Sách đẹp" and len(seen) == 3 and np.allclose(e2[0], e1[2])
