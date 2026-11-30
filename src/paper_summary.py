"""エア投票と記録の集計（数字だけ。個々の買い目は出さない）。週1回の見直し用。

使い方: python src/paper_summary.py
    data/paper/bets.csv・data/predictions/live_*.csv・data/odds_pre/pre_*.csv を読む（Actions では records.py restore のあと）。
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settle_live  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def roi_table(b, by):
    g = b.groupby(by, dropna=False)
    t = pd.DataFrame({"点数": g.size(), "的中": g["hit"].sum().astype(int), "返還": g["refunded"].sum().astype(int),
                      "回収率": g["return"].sum() / g["stake"].sum()})
    return t.round(3).to_string()


def main():
    b = settle_live.settle(include_pre_exhibit=True)
    b = b[b.settled].copy()
    for c in ["model", "buy_rule", "pre_exhibit"]:
        if c not in b:
            b[c] = ""
    b["model"] = b["model"].fillna("").replace("", "(記録なし)")
    b["buy_rule"] = b["buy_rule"].fillna("").replace("", "変更前")
    b["展示前"] = pd.to_numeric(b["pre_exhibit"], errors="coerce").fillna(0).astype(int)
    b["週"] = pd.to_datetime(b.date).dt.to_period("W-SUN").astype(str)
    print(f"[エア投票] 結果が出ている買い目 {len(b)}点（{b.date.min()}〜{b.date.max()}）")
    print("\n作戦・買い方・展示前(1)ごと\n" + roi_table(b, ["model", "buy_rule", "展示前"]))
    v2 = b[(b.model == "v2") & (b["展示前"] == 0)]
    print("\nv2（展示あり）の週ごと\n" + roi_table(v2, ["週"]))
    if len(v2):
        r = pd.to_numeric(v2[v2.hit]["return"]) / 100 / pd.to_numeric(v2[v2.hit]["odds_at_pick"])
        print(f"\n的中した買い目の 確定オッズ÷予想時オッズ: 中央値 {r.median():.2f}（{len(r)}点）")

    rows = []
    for f in sorted((ROOT / "data" / "predictions").glob("live_*.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        day = f.stem[-8:]
        pre = ROOT / "data" / "odds_pre" / f"pre_{day}.csv"
        n_pre = len(pd.read_csv(pre, dtype=str).drop_duplicates(["date", "venue_code", "race_no"])) if pre.exists() else 0
        d = d.drop_duplicates(["date", "venue_code", "race_no"], keep="last")
        m = d["model"] if "model" in d else pd.Series("", index=d.index)
        rows.append({"日": day, "予想したレース": len(d), "v2": int((m == "v2").sum()), "v1": int((m == "v1").sum()),
                     "買い目ありのレース": int((d["picks"] != "").sum()), "5分前オッズの保存": n_pre})
    t = pd.DataFrame(rows)
    print("\n[日ごとの記録]\n" + t.to_string(index=False))
    print(f"\n5分前オッズの合計: {t['5分前オッズの保存'].sum()}レース / v1の割合: "
          f"{t.v1.sum() / max(1, t['予想したレース'].sum()):.1%}")


if __name__ == "__main__":
    main()
