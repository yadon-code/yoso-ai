"""公式サイトのオッズのページ（単勝・複勝／2連単・2連複／拡連複／3連複）を読む。
3連単は download_odds.py と同じ。並び順は build_tables.py の表と同じ（組み合わせの辞書順）にそろえる。

ページの中の並び（2026-11 の公式サイトで、BOATCAST の確定オッズと突き合わせて確かめた）:
    oddstf  : 単勝 1〜6号艇、そのあと複勝（下限-上限）1〜6号艇
    odds2tf : 2連単30（表の行=2着の何番目、列=1着の艇）→ そのあと 2連複15（2着側の艇ごとに 1-2, 1-3, 2-3, 1-4 …）
    oddsk   : 拡連複15（2連複と同じ並び。下限-上限）
    odds3f  : 3連複20（真ん中の艇 b=2..5、大きい艇 c=b+1..6、小さい艇 a=1..b-1 の順）
"""
import re
from itertools import combinations, permutations

URL = "https://www.boatrace.jp/owpc/pc/race/{page}?rno={rno}&jcd={jcd}&hd={hd}"
PAGES = ["oddstf", "odds2tf", "oddsk", "odds3f"]
RE = re.compile(r'class="oddsPoint[^"]*">([^<]*)<')

C2T = [f"{a}-{b}" for a, b in permutations(range(1, 7), 2)]
C2F = [f"{a}-{b}" for a, b in combinations(range(1, 7), 2)]
C3F = [f"{a}-{b}-{c}" for a, b, c in combinations(range(1, 7), 3)]

PAGE_2T = [f"{first}-{[b for b in range(1, 7) if b != first][r]}" for r in range(5) for first in range(1, 7)]
PAGE_2F = [f"{a}-{b}" for b in range(2, 7) for a in range(1, b)]
PAGE_3F = [f"{a}-{b}-{c}" for b in range(2, 6) for c in range(b + 1, 7) for a in range(1, b)]


def num(v):
    try:
        return float(v.replace(",", ""))
    except ValueError:
        return None


def rng(v):
    m = re.match(r"^\s*([\d.,]+)\s*-\s*([\d.,]+)\s*$", v)
    return (num(m.group(1)), num(m.group(2))) if m else (None, None)


def parse(page, html):
    """ページ1枚 → {列名: 値のリスト}（取れなければ {}）。"""
    v = RE.findall(html or "")
    if page == "oddstf" and len(v) == 12:
        lo, hi = zip(*[rng(x) for x in v[6:]])
        return {"tan": [num(x) for x in v[:6]], "fuku_lo": list(lo), "fuku_hi": list(hi)}
    if page == "odds2tf" and len(v) == 45:
        t2 = dict(zip(PAGE_2T, v[:30]))
        f2 = dict(zip(PAGE_2F, v[30:]))
        return {"t2": [num(t2[c]) for c in C2T], "f2": [num(f2[c]) for c in C2F]}
    if page == "oddsk" and len(v) == 15:
        k = dict(zip(PAGE_2F, v))
        lo, hi = zip(*[rng(k[c]) for c in C2F])
        return {"k_lo": list(lo), "k_hi": list(hi)}
    if page == "odds3f" and len(v) == 20:
        f3 = dict(zip(PAGE_3F, v))
        return {"f3": [num(f3[c]) for c in C3F]}
    return {}
