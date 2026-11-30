"""締切5分前の時点で「確定オッズがいくらになるか」を予想し、その予想オッズで期待値を計算し直す実験。

背景（docs/5分前オッズの検証_20261123.md）:
    AIが5分前に「お得」と見た買い目ほど、確定までにオッズが下がる。5分前オッズのままの期待値は約15%甘い。
やること:
    1. 買い目ごとに log(確定オッズ ÷ 5分前オッズ) を、5分前に分かる材料だけで予想する（LightGBM）
    2. 予想した確定オッズ × AIの確率 ＝「直した期待値」。これで買い目を選び、本当の確定オッズで払い戻して成績を見る
    3. 直した期待値が当たっているか（0.9と言った買い目は本当に90%戻るか）を表にする
検証の分け方: 日ごとにグループ分けした交差検証（その日の予想は、その日を見ていないモデルで出す）。

使い方（src フォルダで）:
    python exp_final_odds.py [記録フォルダ]
記録フォルダ（既定は data）の下に次が要る:
    odds_pre/pre_YYYYMMDD.csv      5分前オッズ（live.py が保存）
    predictions/live_YYYYMMDD.csv  そのときのAIの1着確率（p_win 列、model=v2 の行だけ使う）
結果は data/csv/races.csv、無ければ 記録フォルダ/paper/results_live.csv から。
確定オッズは data/odds/odds_YYYYMMDD.csv、無い日は BOATCAST から取って保存する。
出すのは集計した数字だけ（個々の買い目は出さない）。
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest import COMBOS, IDX
from exp_pre_odds import bets, load_pre, market
from experiments import ll_rows
from market_model import KEY, trifecta_probs

ROOT = Path(__file__).resolve().parent.parent
FEATS = ["lo", "rank", "first", "second", "third", "mw1", "m2", "m3", "edge", "edge1", "sec",
         "venue", "race_no", "over", "lo_min", "ent"]


def final_odds(dates, keys):
    """確定オッズ (レース×120)。data/odds に無い日は取りに行く。"""
    import download_bc as bc
    out_dir = ROOT / "data" / "odds"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for d in dates:
        p = out_dir / f"odds_{d.replace('-', '')}.csv"
        if not p.exists():
            ks = [k for k in keys if k[0] == d]
            with ThreadPoolExecutor(max_workers=bc.WORKERS) as ex:
                res = list(ex.map(lambda k: bc.fetch_race(k[0], k[1], int(k[2]))[0], ks))
            bc.write(p, [r for o in res for r in o], ["date", "venue_code", "race_no", "combo", "odds"])
            print(f"  確定オッズを取得 {d}: {sum(1 for o in res if o)}/{len(ks)}", flush=True)
        frames.append(pd.read_csv(p, dtype={"venue_code": str}))
    o = pd.concat(frames, ignore_index=True)
    o["odds"] = pd.to_numeric(o["odds"], errors="coerce")
    fin = o.pivot_table(index=KEY, columns="combo", values="odds").reindex(columns=COMBOS)
    return fin[fin.notna().all(axis=1)]


def load_pw(rec):
    """予想時のAIの1着確率（第2段階で直したあと）。同じレースが2回あれば新しいほう。"""
    rows = []
    for f in sorted((rec / "predictions").glob("live_*.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        if "model" not in d or "p_win" not in d:
            continue
        rows.append(d[d.model == "v2"][KEY + ["p_win"]])
    d = pd.concat(rows, ignore_index=True)
    d["race_no"] = d["race_no"].astype(int)
    d = d.drop_duplicates(KEY, keep="last")
    pw = np.array([np.array(s.split(), dtype=float) if len(s.split()) == 6 else np.full(6, np.nan) for s in d.p_win])
    out = pd.DataFrame(pw, index=pd.MultiIndex.from_frame(d[KEY]))
    out = out[out.notna().all(axis=1)]
    out = out.clip(lower=0.0005)          # 記録は小数3けた。0.000 は 0.0005 として扱う
    return out.div(out.sum(axis=1), axis=0)


def load_results(rec):
    frames = []
    p = ROOT / "data" / "csv" / "races.csv"
    if p.exists():
        frames.append(pd.read_csv(p, dtype={"venue_code": str})[KEY + ["trifecta"]])
    p = rec / "paper" / "results_live.csv"
    if p.exists():
        frames.append(pd.read_csv(p, dtype={"venue_code": str})[KEY + ["trifecta"]])
    r = pd.concat(frames, ignore_index=True)
    r = r[r.trifecta.isin(COMBOS)].drop_duplicates(KEY, keep="first")
    return r.set_index(KEY)["trifecta"]


def features(o_pre, pm_pre, q_pre, pw, mw, sec, index):
    n = len(o_pre)
    a, b, c = IDX[:, 0], IDX[:, 1], IDX[:, 2]
    lo = np.log(o_pre)
    f = {
        "lo": lo,
        "rank": np.argsort(np.argsort(o_pre, axis=1), axis=1) + 1,
        "first": np.tile(a + 1, (n, 1)), "second": np.tile(b + 1, (n, 1)), "third": np.tile(c + 1, (n, 1)),
        "mw1": mw[:, a], "m2": mw[:, b], "m3": mw[:, c],
        "edge": np.log(q_pre / pm_pre),                 # AIが市場より高く見ている度合い（買い目ごと）
        "edge1": np.log(pw / mw)[:, a],                 # 同じく、1着の艇について
        "sec": np.repeat(sec.to_numpy(float)[:, None], 120, axis=1),
        "venue": np.repeat(index.get_level_values("venue_code").astype(int).to_numpy()[:, None], 120, axis=1),
        "race_no": np.repeat(index.get_level_values("race_no").to_numpy()[:, None], 120, axis=1),
        "over": np.repeat((1 / o_pre).sum(axis=1)[:, None], 120, axis=1),
        "lo_min": np.repeat(lo.min(axis=1)[:, None], 120, axis=1),
        "ent": np.repeat(-(pm_pre * np.log(pm_pre)).sum(axis=1)[:, None], 120, axis=1),
    }
    return pd.DataFrame({k: v.ravel() for k, v in f.items()})[FEATS]


def calib(ev, o_seen, o_fin, hit, max_odds, label):
    """期待値の帯ごとに、実際の回収率（確定オッズで払い戻し）を出す。"""
    won = np.zeros_like(ev, dtype=bool)
    won[np.arange(len(hit)), hit] = True
    rows = []
    for lo, hi in [(0.0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 1.1), (1.1, 9)]:
        m = (ev > lo) & (ev <= hi) & (o_seen <= max_odds)
        if m.sum() == 0:
            continue
        rows.append({"期待値の帯": f"{lo}〜{hi}", "点数": int(m.sum()), "的中": int((m & won).sum()),
                     "見積もり平均": ev[m].mean(), "実際の回収率": o_fin[m & won].sum() / m.sum()})
    print(f"\n[{label}]")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main(rec):
    rec = Path(rec)
    conf = json.loads((ROOT / "models" / "market_model.json").read_text(encoding="utf-8"))
    pre, sec = load_pre(rec / "odds_pre")
    pre = pre[pre.index.get_level_values("date") > conf["trained_until"]]
    pwf = load_pw(rec)
    res = load_results(rec)
    common = pre.index.intersection(pwf.index).intersection(res.index)
    fin = final_odds(sorted(set(common.get_level_values("date"))), list(common))
    common = common.intersection(fin.index)
    pre, fin, pwf, sec = pre.loc[common], fin.loc[common], pwf.loc[common], sec.reindex(common)
    hit = np.array([COMBOS.index(t) for t in res.loc[common]])
    date = common.get_level_values("date").to_numpy()
    days = sorted(set(date))
    print(f"対象: {len(common)}レース（{days[0]}〜{days[-1]}、{len(days)}日）"
          f"  オッズを見た時刻: 締切の{sec.median():.0f}秒前（中央値）")

    o_pre, o_fin = pre.to_numpy(), fin.to_numpy()
    pm_pre, mw = market(pre)
    pm_fin, _ = market(fin)
    pw = pwf.to_numpy()
    q_pre = trifecta_probs(pm_pre, pw / mw, conf["a"], conf["b"], conf["c"])

    # 1. 確定オッズの予想（日ごとの交差検証）
    X = features(o_pre, pm_pre, q_pre, pw, mw, sec, common)
    y = np.clip(np.log(o_fin / o_pre), -2.5, 2.5).ravel()
    row_day = np.repeat(date, 120)
    k = min(5, len(days))
    fold_of = {d: i % k for i, d in enumerate(days)}
    fold = np.array([fold_of[d] for d in row_day])
    pred = np.zeros(len(y))
    gain = np.zeros(len(FEATS))
    for i in range(k):
        tr, te = fold != i, fold == i
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=300,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1)
        m.fit(X[tr], y[tr], categorical_feature=["venue"])
        pred[te] = m.predict(X[te])
        gain += m.booster_.feature_importance("gain")
    o_hat = o_pre * np.exp(pred.reshape(-1, 120))
    pm_hat = (1 / o_hat) / (1 / o_hat).sum(axis=1, keepdims=True)   # 予想した確定オッズが表す確率
    o_hat = 0.75 / pm_hat * (0.75 / pm_fin / o_fin).mean()           # 払戻率にそろえる（端数処理ぶんの平均補正つき）
    err0 = np.abs(np.log(o_fin / o_pre)).mean()
    err1 = np.abs(np.log(o_fin / o_hat)).mean()
    print(f"\n[確定オッズの予想] ずれの平均（対数）: 5分前オッズのまま {err0:.3f} → 予想オッズ {err1:.3f}")
    imp = pd.Series(gain / gain.sum(), index=FEATS).sort_values(ascending=False)
    print("  効いた材料:", ", ".join(f"{n} {v:.0%}" for n, v in imp.head(6).items()))

    # 2. 確率の正確さ
    base = ll_rows(pm_fin, hit)
    print("\n[当たりやすさ] 3連単の対数損失（小さいほど正確）。確定オッズとの差 ± 標準誤差")
    cands = [("確定オッズ（見えない）", pm_fin), ("5分前オッズ", pm_pre), ("AI（今の本番）", q_pre),
             ("予想した確定オッズ", pm_hat)]
    # AIの見立てを、予想した確定オッズの確率にどれだけ混ぜるか（w）。0=混ぜない
    for w in [0.25, 0.5, 1.0]:
        q = pm_hat * np.exp(w * (np.log(q_pre) - np.log(pm_pre)))
        cands.append((f"予想確定オッズ×AIの見立て{w}", q / q.sum(axis=1, keepdims=True)))
    for name, p in cands:
        d = ll_rows(p, hit) - base
        print(f"  {name:<20} 差 {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}")

    # 3. 期待値の当たり具合と回収率（払い戻しはすべて本当の確定オッズ）
    mo = conf["max_odds"]
    calib(q_pre * o_pre, o_pre, o_fin, hit, mo, "今の本番の期待値（AIの確率×5分前オッズ）")
    calib(q_pre * o_hat, o_pre, o_fin, hit, mo, "直した期待値A（AIの確率×予想した確定オッズ）")
    qb = cands[5][1]
    calib(qb * o_hat, o_pre, o_fin, hit, mo, "直した期待値B（予想確定オッズ×AIの見立て0.5 の確率×予想した確定オッズ）")

    rows = []
    for name, ev in [("今の本番 期待値>1.0", q_pre * o_pre), ("今の本番 ×0.85>1.0", q_pre * o_pre * 0.85),
                     ("直した期待値A >1.0", q_pre * o_hat), ("直した期待値A >0.95", q_pre * o_hat / 0.95),
                     ("直した期待値B >1.0", qb * o_hat), ("直した期待値B >0.95", qb * o_hat / 0.95)]:
        buy_q = np.where(o_pre <= mo, ev, 0.0)      # bets() は q×odds_seen で判定するので、odds_seen=1 として渡す
        r = bets(buy_q, np.ones_like(o_pre), o_fin, hit, date, 1.0, 1e9)
        r.pop("買った所のオッズの動き(中央値)")
        rows.append({"買い方": name, **r})
    print("\n[回収率] 5分前に決めて、確定オッズで払い戻し。95%幅は日ごとの並べ替えで計算")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"参考: 全120通りを買った場合 {o_fin[np.arange(len(hit)), hit].sum() / (len(hit) * 120):.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data")
