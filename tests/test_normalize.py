import math

from vbr.data.normalize import hash_user, parse_local_dt, product_row, review_row

SALT = b"test-salt"


def raw_review(**kw):
    base = {
        "id": 1,
        "_product_id": 10,
        "customer_id": 555,
        "rating": 5,
        "title": "Cực kì hài lòng",
        "content": "Sách <b>hay</b>&nbsp;lắm",
        "created_at": 1700000000,
        "created_by": {"id": 555, "name": "Real Name", "purchased": True, "purchased_at": 1699000000},
        "timeline": {"delivery_date": "2023-11-10 08:00:00", "content": "Đã dùng 7 giờ"},
        "delivery_rating": [{"question": "Thời gian giao hàng?", "option": "Giao đúng hẹn"}],
        "attributes": ["Mua từ nhà bán Tiki Trading"],
    }
    base.update(kw)
    return base


def test_review_row_keeps_original_fields_and_hashes_user():
    row = review_row(raw_review(), SALT)
    assert row["purchased_at"] == 1699000000
    assert row["purchase_time_source"] == "created_by.purchased_at"
    assert row["user"] == hash_user(555, SALT) and "555" not in row["user"]
    assert "Real Name" not in str(row)
    assert row["content"] == "Sách hay lắm"
    assert row["seller"] == "Tiki Trading"
    assert row["n_delivery_answers"] == 1
    assert row["suggestions"] is None and row["n_suggestions"] == 0


def test_review_row_reads_seller_object_and_tags_without_comment_text():
    raw = raw_review(seller={"id": 1, "name": "Nhà sách X"}, suggestions=["Giao hàng nhanh", "Đóng gói tốt"],
                     comment_count=1, comments=[{"fullname": "Tiki Care", "content": "Cảm ơn anh Nam"}],
                     product_attributes=["Phiên bản: Bản thường"])
    row = review_row(raw, SALT)
    assert row["seller"] == "Nhà sách X" and row["seller_id"] == 1
    assert row["n_suggestions"] == 2 and "Giao hàng nhanh" in row["suggestions"]
    assert row["edition"] == "Phiên bản: Bản thường" and row["n_comments"] == 1
    assert "anh Nam" not in str(row) and "Tiki Care" not in str(row)


def test_missing_purchase_time_is_not_imputed():
    row = review_row(raw_review(created_by={"id": 555}), SALT)
    assert math.isnan(row["purchased_at"])
    assert row["purchase_time_source"] == "missing"
    assert row["is_purchased"] is None


def test_vietnam_local_time_converted_to_utc_epoch():
    assert parse_local_dt("1970-01-01 07:00:00") == 0.0
    assert math.isnan(parse_local_dt(""))


def test_product_row_reads_specifications_without_defaults():
    p = {
        "id": 7,
        "name": "Nhà Giả Kim",
        "authors": [{"name": "Paulo Coelho"}],
        "specifications": [{"attributes": [{"code": "publisher_vn", "value": "Nhã Nam"},
                                           {"code": "number_of_page", "value": "228"}]}],
        "breadcrumbs": [{"name": "Nhà Sách Tiki"}, {"name": "Sách tiếng Việt"}, {"name": "Nhà Giả Kim"}],
    }
    row = product_row(p)
    assert row["authors"] == "Paulo Coelho" and row["publisher"] == "Nhã Nam" and row["n_pages"] == 228
    assert row["translator"] is None and row["description"] is None
    assert row["category_path"] == "Nhà Sách Tiki > Sách tiếng Việt"
