"""GL-coding benchmark on real AP lines (SF Controller vendor payment vouchers).

Task: given what an AP clerk sees when an invoice arrives (vendor, receiving
department, PO number or "Direct Payments"), predict the GL account
(sub_object_code, 600+ accounts) that the City actually booked.

Out-of-time split: learn from FY2025 + FY2026 (Jul 2024 to Jun 2026),
score on FY2027 to date (Jul 2026 onward). Every method only sees training rows.
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

LABEL = "sub_object_code"
# Lines that come from a vendor invoice. Refunds, aid payments, tax remittances,
# debt service and similar non-invoice payments are excluded by default.
INVOICE_CHARACTERS = {"MTL_SUPP", "NON_PERS_SVCS", "CAP_OUTLAY"}
COARSE = "object_code"


def load(years, invoice_only: bool = True) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(DATA / f"vouchers_fy{y}.csv", dtype=str) for y in years], ignore_index=True)
    df["amt"] = df.vouchers_paid.astype(float)
    df = df[df.amt > 0].copy()  # drop reversals and zero lines
    if invoice_only:
        df = df[df.character_code.isin(INVOICE_CHARACTERS)].copy()
    df["vendor_key"] = normalize_vendor(df.vendor)
    df["is_po"] = df.purchase_order.ne("Direct Payments")
    return df


def normalize_vendor(s: pd.Series) -> pd.Series:
    """Upper-case, strip punctuation and common legal suffixes so 'Acme, Inc.' == 'ACME INC'."""
    out = s.fillna("").str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True)
    out = out.str.replace(r"\b(INC|LLC|LLP|LP|CORP|CORPORATION|CO|COMPANY|LTD|THE|DBA)\b", " ", regex=True)
    return out.str.split().str.join(" ")


class Lookup:
    """Majority-vote table keyed on some columns, with the winning share as confidence."""

    def __init__(self, train: pd.DataFrame, keys: list[str], label: str = LABEL):
        g = train.groupby(keys + [label]).size().rename("n").reset_index()
        tot = g.groupby(keys).n.transform("sum")
        g["share"] = g.n / tot
        g["tot"] = tot
        best = g.sort_values(["n", label], ascending=[False, True]).drop_duplicates(keys)
        self.keys = keys
        self.table = best.set_index(keys)[[label, "share", "tot"]]
        self.label = label

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        j = df[self.keys].join(self.table, on=self.keys)
        return j[[self.label, "share", "tot"]].rename(columns={self.label: "pred"})


def backoff(df: pd.DataFrame, tables: list[tuple[str, Lookup]], fallback: str) -> pd.DataFrame:
    """Use the most specific table that has seen this key; record which level answered."""
    pred = pd.Series(pd.NA, index=df.index, dtype=object)
    conf = pd.Series(np.nan, index=df.index)
    level = pd.Series("global", index=df.index, dtype=object)
    for name, t in tables:
        p = t.predict(df)
        hit = pred.isna() & p.pred.notna()
        pred[hit] = p.pred[hit]
        conf[hit] = p.share[hit]
        level[hit] = name
    pred = pred.fillna(fallback)
    conf = conf.fillna(0.0)
    return pd.DataFrame({"pred": pred, "conf": conf, "level": level})


def text_model(train: pd.DataFrame):
    """Vendor-name + department classifier for vendors never seen before.

    Trained on unique (vendor, dept, account) rows weighted by log line count,
    so a vendor with 5,000 lines does not drown the long tail.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from scipy.sparse import hstack
    from sklearn.preprocessing import OneHotEncoder

    agg = train.groupby(["vendor_key", "department_code", LABEL]).size().rename("n").reset_index()
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    ohe = OneHotEncoder(handle_unknown="ignore")
    X = hstack([vec_c.fit_transform(agg.vendor_key), vec_w.fit_transform(agg.vendor_key),
                ohe.fit_transform(agg[["department_code"]])]).tocsr()
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=None, random_state=0)
    clf.fit(X, agg[LABEL], sample_weight=1 + np.log(agg.n))

    def predict(df: pd.DataFrame):
        Xt = hstack([vec_c.transform(df.vendor_key), vec_w.transform(df.vendor_key),
                     ohe.transform(df[["department_code"]])]).tocsr()
        proba = clf.predict_proba(Xt)
        i = proba.argmax(1)
        return pd.DataFrame({"pred": clf.classes_[i], "conf": proba[np.arange(len(i)), i]}, index=df.index)

    return predict


def segment(test: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    seen_po = set(train.purchase_order[train.is_po])
    vend_accts = train.groupby("vendor_key")[LABEL].nunique()
    seg = pd.Series("", index=test.index, dtype=object)
    known = test.vendor_key.isin(vend_accts.index)
    n_acct = test.vendor_key.map(vend_accts)
    seg[test.is_po & test.purchase_order.isin(seen_po)] = "PO line, PO seen before"
    rest = seg.eq("")
    seg[rest & test.is_po & ~known] = "PO line, new PO, new vendor"
    seg[rest & test.is_po & known] = "PO line, new PO, known vendor"
    seg[~test.is_po & known & n_acct.eq(1)] = "Non-PO, vendor always 1 account"
    seg[~test.is_po & known & n_acct.gt(1)] = "Non-PO, vendor used 2+ accounts"
    seg[~test.is_po & ~known] = "Non-PO, new vendor"
    return seg


def score(test: pd.DataFrame, pred: pd.Series, label: str = LABEL) -> dict:
    ok = pred.values == test[label].values
    return {"lines": int(len(test)), "line_acc": float(ok.mean()) if len(test) else float("nan"),
            "dollar_acc": float((ok * test.amt.values).sum() / test.amt.sum()) if len(test) else float("nan")}


def ok_full(test: pd.DataFrame, pred: pd.Series) -> pd.Series:
    return pd.Series(pred.values == test[LABEL].values, index=test.index)


def coverage_curve(ok: np.ndarray, conf: np.ndarray, amt: np.ndarray, targets=(0.95, 0.97, 0.99)):
    """Auto-post the most confident lines first. For each accuracy target, how many lines can be auto-posted?"""
    order = np.argsort(-conf, kind="stable")
    cum_ok = np.cumsum(ok[order])
    n = np.arange(1, len(ok) + 1)
    acc = cum_ok / n
    out = {}
    for t in targets:
        good = np.where(acc >= t)[0]
        k = int(good.max()) + 1 if len(good) else 0
        out[f"{t:.0%}"] = {"auto_post_share_lines": k / len(ok),
                           "auto_post_share_dollars": float(amt[order][:k].sum() / amt.sum()),
                           "conf_threshold": float(conf[order][k - 1]) if k else None}
    return out


def run(train_years=(2025, 2026), test_years=(2027,), invoice_only: bool = True, with_text: bool = True) -> dict:
    train, test = load(train_years, invoice_only), load(test_years, invoice_only)
    fallback = train[LABEL].mode()[0]
    po_t = Lookup(train[train.is_po], ["purchase_order"])
    vd_t = Lookup(train, ["vendor_key", "department_code"])
    v_t = Lookup(train, ["vendor_key"])
    d_t = Lookup(train, ["department_code"])

    methods = {}
    methods["1 global majority"] = pd.Series(fallback, index=test.index)
    methods["2 dept majority"] = backoff(test, [("dept", d_t)], fallback).pred
    methods["3 vendor majority"] = backoff(test, [("vendor", v_t), ("dept", d_t)], fallback).pred
    vd = backoff(test, [("vendor+dept", vd_t), ("vendor", v_t), ("dept", d_t)], fallback)
    methods["4 vendor+dept majority"] = vd.pred
    full = backoff(test, [("po", po_t), ("vendor+dept", vd_t), ("vendor", v_t), ("dept", d_t)], fallback)
    methods["5 PO history, then vendor+dept"] = full.pred

    new_vendor = ~test.vendor_key.isin(set(train.vendor_key))
    hyb = full.copy()
    if with_text and new_vendor.any():
        tm = text_model(train)
        tp = tm(test[new_vendor & ~full.level.eq("po")])
        hyb.loc[tp.index, "pred"] = tp.pred
        hyb.loc[tp.index, "conf"] = tp.conf
        hyb.loc[tp.index, "level"] = "text model"
    methods["6 method 5 + name model for new vendors"] = hyb.pred

    seg = segment(test, train)
    res = {"train_years": list(train_years), "test_years": list(test_years),
           "train_lines": int(len(train)), "test_lines": int(len(test)),
           "n_accounts_train": int(train[LABEL].nunique()),
           "test_accounts_unseen_in_train": int((~test[LABEL].isin(set(train[LABEL]))).sum()),
           "methods": {}, "segments": {}, "coverage": {}, "coarse": {}}
    for name, p in methods.items():
        res["methods"][name] = score(test, p)
    best = methods["6 method 5 + name model for new vendors"]

    # coarse level (object_code): map predicted sub_object -> object via training table
    sub2obj = train.drop_duplicates(LABEL).set_index(LABEL)[COARSE]
    res["coarse"] = score(test, best.map(sub2obj), COARSE)

    for s in sorted(seg.unique()):
        m = seg.eq(s)
        res["segments"][s] = {"share_lines": float(m.mean()), "share_dollars": float(test.amt[m].sum() / test.amt.sum()),
                              **score(test[m], best[m])}

    ok = (best.values == test[LABEL].values)
    conf = hyb.conf.values.astype(float)
    res["coverage"]["all lines"] = coverage_curve(ok, conf, test.amt.values)
    np_mask = ~test.is_po.values
    res["coverage"]["non-PO lines"] = coverage_curve(ok[np_mask], conf[np_mask], test.amt.values[np_mask])

    # where the errors live: confusion between top account pairs (aggregate, accounts only)
    wrong = test[~ok].assign(pred=best[~ok])
    names = pd.concat([train, test]).drop_duplicates(LABEL).set_index(LABEL).sub_object
    pairs = wrong.groupby([LABEL, "pred"]).size().sort_values(ascending=False).head(12)
    res["top_confusions"] = [{"true": f"{t} {names.get(t, '')}", "pred": f"{p} {names.get(p, '')}", "lines": int(n)}
                             for (t, p), n in pairs.items()]
    # how ambiguous is the history itself? best possible accuracy for a vendor+dept lookup on TRAIN
    g = train.groupby(["vendor_key", "department_code", LABEL]).size()
    ceiling = g.groupby(level=[0, 1]).max().sum() / g.sum()
    res["in_sample_ceiling_vendor_dept"] = float(ceiling)
    gt = test.groupby(["vendor_key", "department_code", LABEL]).size()
    res["oracle_ceiling_on_test_vendor_dept"] = float(gt.groupby(level=[0, 1]).max().sum() / gt.sum())
    # sales/use tax split lines: same voucher carries an item line and a tax line for the same vendor
    tax = test[LABEL].isin(["552115"])
    res["sales_use_tax_lines"] = {"lines": int(tax.sum()), "share_of_misses": float((tax & ~ok_full(test, best)).sum() / max(1, (~ok_full(test, best)).sum()))}
    # vendors with 2+ accounts: how concentrated are their lines?
    res["test_share_lines_vendor_multi_account"] = float(seg.isin(["Non-PO, vendor used 2+ accounts", "PO line, new PO, known vendor", "PO line, PO seen before"]).mean())
    g2 = train.groupby(["vendor_key", "department_code", "program_code", "fund_code", LABEL]).size()
    res["in_sample_ceiling_vendor_dept_program_fund"] = float(g2.groupby(level=[0, 1, 2, 3]).max().sum() / g2.sum())
    return res


if __name__ == "__main__":
    import sys
    RESULTS.mkdir(exist_ok=True)
    out = run()
    # robustness: older split, FY2025 -> FY2026
    out["robustness_fy25_to_fy26"] = run((2025,), (2026,), with_text=False)["methods"]
    # all payment lines, including refunds, aid, and tax remittances
    out["all_payment_lines_fy27"] = run(invoice_only=False, with_text=False)["methods"]
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
