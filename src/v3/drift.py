"""回収率AI の部品: 「締切前のオッズ」から「確定オッズ」がいくらになるかを予想する（v3 拡張版）。

学ぶもの:
    y = log(確定オッズ ÷ 締切前のオッズ)（券種・各組ごと）
    → 予想確定オッズ = 締切前オッズ × exp(y_hat)

材料（リークなし・すべて締切前スナップショットと出走情報のみ）:
    1. 対象時刻(例: 5分前)のオッズ: log_pre, 人気順(rank), 市場確率(pm), 1番人気確率(top_p), エントロピー(entropy), 締切までの秒数(secs)
    2. 複数時刻のオッズ変動（15分前→10分前→5分前など）: dlog_{m}m, dpm_{m}m（すでに票が集中しているか）
    3. プール間のズレ（3連単 vs 他券種）: 5分前3連単の暗黙確率と対象券種オッズの比（単勝・2連複の急落予測に効く）
    4. AI とのズレ（任意・--model 指定時）: log(q_ai / pm), ev_pre = q_ai * pre（#12: お得に見える所ほど下がる）
    5. レース文脈: 場(venue), レース番号(race_no), 時刻(hour), 1着艇番(first)

データ:
    data_full/odds_snap/snap_YYYYMMDD.jsonl（15/10/5/2/1 分前・全券種）
    data_full/tables/odds3t.parquet, odds_other.parquet（確定オッズ）

使い方:
    python src/v3/drift.py report                           # 確定オッズとのペア集計（tables 更新後）
    python src/v3/drift.py report --vs-1m                   # 確定前でも 5分前→1分前 の変動を全券種で確認
    python src/v3/drift.py train --bet 3連単 --target-min 5 # 学習（3,000レース以上たまってから）
"""
import argparse
import json

import numpy as np
import pandas as pd

import paths  # noqa: F401
from itertools import combinations, permutations

from model import COMBOS, PERM, market_probs
from odds_pages import C2F, C2T, C3F
from paths import DATA, KEY, TABLES, WORK


def _bet_probs(q):
    """3連単120通りの確率 → 券種ごとの確率（value.py との循環参照を避ける）。"""
    n = len(q)
    t = np.zeros((n, 6, 6, 6))
    t[:, PERM[:, 0], PERM[:, 1], PERM[:, 2]] = q
    win = t.sum(axis=(2, 3))
    ex = t.sum(axis=3)
    out = {"3連単": q, "単勝": win}
    out["2連単"] = np.stack([ex[:, a - 1, b - 1] for a, b in permutations(range(1, 7), 2)], 1)
    out["2連複"] = np.stack([ex[:, a - 1, b - 1] + ex[:, b - 1, a - 1] for a, b in combinations(range(1, 7), 2)], 1)
    tri = []
    for a, b, c in combinations(range(1, 7), 3):
        s = 0
        for x, y, z in permutations((a, b, c)):
            s = s + t[:, x - 1, y - 1, z - 1]
        tri.append(s)
    out["3連複"] = np.stack(tri, 1)
    return out

SNAP = DATA / "odds_snap"
ALL_MINS = (15, 10, 5, 2, 1)
BETS = {
    "3連単": {"okey": None, "combos": COMBOS, "prefix": "o_", "table": "odds3t.parquet", "takeout": 0.75},
    "単勝": {"okey": "tan", "combos": [str(i) for i in range(1, 7)], "prefix": "tan_", "table": "odds_other.parquet", "takeout": 0.75},
    "2連単": {"okey": "t2", "combos": C2T, "prefix": "t2_", "table": "odds_other.parquet", "takeout": 0.75},
    "2連複": {"okey": "f2", "combos": C2F, "prefix": "f2_", "table": "odds_other.parquet", "takeout": 0.75},
    "3連複": {"okey": "f3", "combos": C3F, "prefix": "f3_", "table": "odds_other.parquet", "takeout": 0.75},
}

# 足りないあいだの代わり: #12（2026-11-11〜16、877レース）の「5分前の期待値の帯 → 確定までの下がり方（中央値）」
FALLBACK = [(0.0, 0.8, 0.94), (0.8, 0.9, 0.94), (0.9, 1.0, 0.88), (1.0, 1.1, 0.80), (1.1, 1.3, 0.64), (1.3, 99, 0.54)]


def fallback_factor(ev_pre):
    f = np.ones_like(ev_pre)
    for lo, hi, k in FALLBACK:
        f = np.where((ev_pre >= lo) & (ev_pre < hi), k, f)
    return f


def _extract_odds(rec, bet):
    okey = BETS[bet]["okey"]
    if okey is None:
        v = rec.get("odds")
    else:
        v = (rec.get("others") or {}).get(okey)
    if v is None or len(v) != len(BETS[bet]["combos"]):
        return None
    return [np.nan if x is None else float(x) for x in v]


def load_snaps(target_min=5, bet="3連単"):
    """指定の時刻・券種のスナップショットを読み込む（1レース1行、最新を残す）。"""
    rows = []
    for p in sorted(SNAP.glob("snap_*.jsonl")):
        for l in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("target_min") != target_min or not r.get("ok"):
                continue
            ov = _extract_odds(r, bet)
            if ov is None:
                continue
            o3 = _extract_odds(r, "3連単")
            tan = _extract_odds(r, "単勝")
            rows.append({
                "date": r["date"],
                "venue_code": r["venue_code"],
                "race_no": int(r["race_no"]),
                "fetched_at": r.get("fetched_at", ""),
                "seconds_before": r.get("seconds_before" if bet == "3連単" else "others_seconds_before", r.get("seconds_before")),
                "odds_bet": ov,
                "odds_3t": o3,
                "odds_tan": tan,
            })
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.sort_values("fetched_at").drop_duplicates(KEY, keep="last").reset_index(drop=True)


def _implied_probs(odds_arr, takeout=0.75):
    safe = np.where(np.isfinite(odds_arr) & (odds_arr > 0), odds_arr, 1.0)
    pm = np.where(np.isfinite(odds_arr) & (odds_arr > 0), takeout / safe, 0.0)
    s = pm.sum(axis=1, keepdims=True)
    return pm / np.where(s > 0, s, 1.0)


def pairs(target_min=5, bet="3連単", vs_1m=False):
    """締切前と確定（または1分前）のオッズの組 → (meta_df, pre (n,K), fin (n,K))。"""
    s = load_snaps(target_min, bet)
    if s.empty:
        return None
    if vs_1m:
        s1 = load_snaps(1, bet)
        if s1.empty:
            return None
        m = s.merge(s1[KEY + ["odds_bet"]].rename(columns={"odds_bet": "fin_bet"}), on=KEY, how="inner")
        if m.empty:
            return None
        pre = np.array(m["odds_bet"].tolist(), dtype=float)
        fin = np.array(m["fin_bet"].tolist(), dtype=float)
        return m, pre, fin
    spec = BETS[bet]
    tbl = TABLES / spec["table"]
    if not tbl.exists():
        return None
    o = pd.read_parquet(tbl).drop_duplicates(KEY)
    cols = [spec["prefix"] + c for c in spec["combos"]]
    if not all(c in o.columns for c in cols):
        return None
    m = s.merge(o[KEY + cols], on=KEY, how="inner")
    if m.empty:
        return None
    pre = np.array(m["odds_bet"].tolist(), dtype=float)
    fin = m[cols].to_numpy(dtype=float)
    return m, pre, fin


def build_features(meta_df, pre, bet="3連単", target_min=5, q_ai=None, prev_snaps=None):
    """リークなし特徴量 DataFrame（長さ n*K）を作る。"""
    spec = BETS[bet]
    combos = spec["combos"]
    n, K = pre.shape
    pm = _implied_probs(pre, spec["takeout"])
    rank = (-pm).argsort(1).argsort(1)
    top_p = pm.max(1)
    ent = -(np.where(pm > 0, pm * np.log(pm + 1e-12), 0.0)).sum(1)

    hours = pd.to_datetime(meta_df["fetched_at"], errors="coerce").dt.hour.fillna(-1).to_numpy(dtype=float)
    first_boat = np.array([int(c.split("-")[0]) for c in combos], dtype=float)

    X = {
        "log_pre": np.log(np.where(pre > 0, pre, np.nan)).ravel(),
        "rank": rank.ravel().astype(float),
        "pm": pm.ravel(),
        "top_p": np.repeat(top_p, K),
        "entropy": np.repeat(ent, K),
        "secs": np.repeat(meta_df["seconds_before"].to_numpy(dtype=float), K),
        "venue": np.repeat(meta_df["venue_code"].astype(int).to_numpy(dtype=float), K),
        "race_no": np.repeat(meta_df["race_no"].to_numpy(dtype=float), K),
        "hour": np.repeat(hours, K),
        "first": np.tile(first_boat, n),
    }

    # 1. 複数スナップの変動（target_min より前の時刻のみ使用）
    prev_mins = [m for m in ALL_MINS if m > target_min]
    if prev_snaps is None:
        prev_snaps = {m: load_snaps(m, bet) for m in prev_mins}
    for m in prev_mins:
        sp = prev_snaps.get(m)
        if sp is not None and not sp.empty:
            j = meta_df[KEY].merge(sp[KEY + ["odds_bet"]], on=KEY, how="left")
            prev_arr = np.array([x if isinstance(x, list) else [np.nan] * K for x in j["odds_bet"]], dtype=float)
            prev_pm = _implied_probs(prev_arr, spec["takeout"])
            valid = np.isfinite(prev_arr) & (prev_arr > 0) & np.isfinite(pre) & (pre > 0)
            safe_pre = np.where(valid, pre, 1.0)
            safe_prev = np.where(valid, prev_arr, 1.0)
            dlog = np.where(valid, np.log(safe_pre / safe_prev), np.nan)
            dpm = np.where(valid, pm - prev_pm, np.nan)
        else:
            dlog = np.full((n, K), np.nan)
            dpm = np.full((n, K), np.nan)
        X[f"dlog_{m}m"] = dlog.ravel()
        X[f"dpm_{m}m"] = dpm.ravel()

    # 2. プール間のズレ（同時刻の 3連単 vs 他券種）
    o3 = np.array([x if isinstance(x, list) else [np.nan] * 120 for x in meta_df["odds_3t"]], dtype=float)
    q3 = market_probs(o3)
    if bet != "3連単":
        p_3t = _bet_probs(q3)[bet]
        X["p_3t_implied"] = p_3t.ravel()
        X["log_cross_3t"] = (np.log(p_3t + 1e-9) - np.log(pm + 1e-9)).ravel()
        X["ev_cross_3t"] = (p_3t * pre).ravel()
    else:
        p3_win = _bet_probs(q3)["単勝"]  # (n, 6)
        otan = np.array([x if isinstance(x, list) else [np.nan] * 6 for x in meta_df["odds_tan"]], dtype=float)
        ptan = _implied_probs(otan, 0.75)
        has_tan = np.isfinite(otan).sum(1, keepdims=True) > 0
        f_idx = np.array([int(c[0]) - 1 for c in combos])
        cross_tan = np.where(has_tan, np.log(ptan[:, f_idx] + 1e-9) - np.log(p3_win[:, f_idx] + 1e-9), np.nan)
        X["log_cross_tan"] = cross_tan.ravel()

    # 3. AI とのズレ（任意）
    if q_ai is not None:
        X["log_ratio_ai"] = (np.log(q_ai + 1e-9) - np.log(pm + 1e-9)).ravel()
        X["ev_pre"] = (q_ai * pre).ravel()

    return pd.DataFrame(X)


def report(bets=None, vs_1m=False):
    bets = bets or list(BETS)
    mode = "1分前÷締切前" if vs_1m else "確定÷締切前"
    mins = (15, 10, 5, 2) if vs_1m else ALL_MINS
    for bet in bets:
        print(f"\n=== {bet} ({mode}) ===")
        for t in mins:
            p = pairs(t, bet=bet, vs_1m=vs_1m)
            if p is None:
                print(f"  {t:2d}分前: まだ記録なし")
                continue
            m, pre, fin = p
            r = fin / np.where(pre > 0, pre, np.nan)
            ok = np.isfinite(r) & (pre > 0) & (fin > 0)
            if not ok.any():
                print(f"  {t:2d}分前: {len(m)} レース（有効オッズなし）")
                continue
            print(f"  {t:2d}分前: {len(m):4d} レース  中央値={np.nanmedian(r[ok]):.3f}  "
                  f"10%={np.nanpercentile(r[ok], 10):.3f}  90%={np.nanpercentile(r[ok], 90):.3f}")


def train(bet="3連単", target_min=5, model_name=None, min_races=3000):
    import lightgbm as lgb

    p = pairs(target_min, bet=bet, vs_1m=False)
    n_races = 0 if p is None else len(p[0])
    if n_races < min_races:
        print(f"まだ足りません（{min_races}レース以上たまってから）: {bet} {target_min}分前 = {n_races} レース")
        return
    meta, pre, fin = p
    q_ai = None
    if model_name:
        pred_dir = WORK / model_name
        files = sorted(pred_dir.glob("pred_*.parquet"))
        if not files:
            raise FileNotFoundError(f"AI 予想が見つかりません: {pred_dir}")
        pr = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        m2 = meta[KEY].merge(pr, on=KEY, how="left")
        q120 = m2[COMBOS].to_numpy(dtype=float)
        ok = np.isfinite(q120).all(1)
        meta, pre, fin = meta[ok].reset_index(drop=True), pre[ok], fin[ok]
        q_ai = _bet_probs(q120[ok])[bet]
        if len(meta) < min_races:
            print(f"AI 予想と一致するレースが足りません: {len(meta)} < {min_races}")
            return

    K = len(BETS[bet]["combos"])
    X = build_features(meta, pre, bet=bet, target_min=target_min, q_ai=q_ai)
    y = np.log(np.where(fin > 0, fin, np.nan) / np.where(pre > 0, pre, np.nan)).ravel()
    good = np.isfinite(y) & np.isfinite(X["log_pre"].to_numpy())
    days = np.repeat(meta["date"].to_numpy(), K)[good]
    udays = np.sort(np.unique(days))
    if len(udays) < 5:
        print(f"日数が足りません（最低5日）: {len(udays)} 日")
        return
    cut = udays[int(len(udays) * 0.8)]
    tr, te = days < cut, days >= cut
    Xg, yg = X[good].reset_index(drop=True), y[good]

    params = dict(
        objective="regression",
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=max(50, min(500, int(tr.sum() // 200))),
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=5.0,
        verbose=-1,
    )
    b = lgb.train(
        params,
        lgb.Dataset(Xg[tr], yg[tr]),
        2000,
        valid_sets=[lgb.Dataset(Xg[te], yg[te])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    pred = b.predict(Xg[te])
    rmse_m = float(np.sqrt(np.mean((pred - yg[te]) ** 2)))
    rmse_0 = float(np.sqrt(np.mean(yg[te] ** 2)))
    mae_m = float(np.mean(np.abs(pred - yg[te])))
    print(f"[{bet} {target_min}分前] 学習 {len(np.unique(days[tr]))}日 / テスト {len(np.unique(days[te]))}日 ({len(meta)}レース)")
    print(f"  RMSE: モデル={rmse_m:.4f}  何もしない(0)={rmse_0:.4f}  MAE={mae_m:.4f}  木の数={b.best_iteration}")

    tag = f"drift_{bet}_{target_min}m" + (f"_{model_name}" if model_name else "")
    out_model = WORK / f"{tag}.txt"
    out_meta = WORK / f"{tag}.json"
    WORK.mkdir(parents=True, exist_ok=True)
    b.save_model(str(out_model))
    out_meta.write_text(json.dumps({
        "bet": bet,
        "target_min": target_min,
        "model_name": model_name,
        "features": list(X.columns),
        "n_races": int(len(meta)),
        "date_min": str(udays[0]),
        "date_max": str(udays[-1]),
        "cut_date": str(cut),
        "rmse_model": round(rmse_m, 5),
        "rmse_zero": round(rmse_0, 5),
        "mae_model": round(mae_m, 5),
        "best_iteration": int(b.best_iteration),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  保存しました: {out_model}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--bet", action="append", choices=list(BETS))
    p_rep.add_argument("--vs-1m", action="store_true")
    p_tr = sub.add_parser("train")
    p_tr.add_argument("--bet", default="3連単", choices=list(BETS))
    p_tr.add_argument("--target-min", type=int, default=5, choices=[15, 10, 5, 2, 1])
    p_tr.add_argument("--model", default=None, help="AI 予想ディレクトリ名（例: hit_off）")
    p_tr.add_argument("--min-races", type=int, default=3000)
    a = ap.parse_args()
    if a.cmd == "report":
        report(bets=a.bet, vs_1m=a.vs_1m)
    else:
        train(bet=a.bet, target_min=a.target_min, model_name=a.model, min_races=a.min_races)


if __name__ == "__main__":
    main()
