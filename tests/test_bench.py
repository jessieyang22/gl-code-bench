import sys
import pathlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import bench  # noqa: E402


def frame(rows):
    df = pd.DataFrame(rows, columns=["vendor", "department_code", "purchase_order", "sub_object_code", "amt"])
    df["vendor_key"] = bench.normalize_vendor(df.vendor)
    df["is_po"] = df.purchase_order.ne("Direct Payments")
    return df


def test_normalize_vendor_strips_suffixes_and_punctuation():
    s = pd.Series(["Acme, Inc.", "ACME INC", "The Acme Co", "acme llc"])
    assert bench.normalize_vendor(s).nunique() == 1


def test_lookup_majority_and_share():
    tr = frame([("A", "D1", "Direct Payments", "x", 1)] * 3 + [("A", "D1", "Direct Payments", "y", 1)])
    t = bench.Lookup(tr, ["vendor_key", "department_code"])
    p = t.predict(frame([("A", "D1", "Direct Payments", "?", 1)]))
    assert p.pred.iloc[0] == "x"
    assert abs(p.share.iloc[0] - 0.75) < 1e-9


def test_backoff_prefers_specific_then_falls_back():
    tr = frame([("A", "D1", "Direct Payments", "x", 1), ("A", "D2", "Direct Payments", "y", 1),
                ("A", "D2", "Direct Payments", "y", 1), ("B", "D1", "Direct Payments", "z", 1)])
    te = frame([("A", "D1", "Direct Payments", "?", 1),   # vendor+dept hit -> x
                ("A", "D9", "Direct Payments", "?", 1),   # vendor only -> y (2 of 3)
                ("C", "D1", "Direct Payments", "?", 1),   # dept only -> x or z (tie, alphabetical x)
                ("C", "D9", "Direct Payments", "?", 1)])  # nothing -> fallback
    tables = [("vd", bench.Lookup(tr, ["vendor_key", "department_code"])),
              ("v", bench.Lookup(tr, ["vendor_key"])), ("d", bench.Lookup(tr, ["department_code"]))]
    out = bench.backoff(te, tables, "FALLBACK")
    assert list(out.pred) == ["x", "y", "x", "FALLBACK"]
    assert list(out.level) == ["vd", "v", "d", "global"]


def test_coverage_curve_auto_posts_confident_lines_first():
    ok = np.array([1, 1, 1, 0, 0], dtype=bool)
    conf = np.array([0.9, 0.99, 0.95, 0.5, 0.4])
    amt = np.ones(5)
    c = bench.coverage_curve(ok, conf, amt, targets=(0.97,))
    assert abs(c["97%"]["auto_post_share_lines"] - 0.6) < 1e-9


def test_score_dollar_weighting():
    te = frame([("A", "D", "Direct Payments", "x", 90), ("B", "D", "Direct Payments", "y", 10)])
    s = bench.score(te, pd.Series(["x", "wrong"], index=te.index))
    assert s["line_acc"] == 0.5 and abs(s["dollar_acc"] - 0.9) < 1e-9
