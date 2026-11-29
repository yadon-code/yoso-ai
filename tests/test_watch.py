"""自動予想の見張り（src/watch.py）の判断の確かめ。

    python tests/test_watch.py     （pytest でも動く）

動いていない・レースが残っている昼間だけ呼び直すこと、同じ時間帯に2回呼ばないこと、
起動しなかった回を1回だけ知らせること、公式サイトの「本日のレース」の読み方を見る。
"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import watch as w  # noqa: E402

JST = w.JST


def at(hhmm, day=dt.date(2026, 11, 29)):
    h, m = map(int, hhmm.split(":"))
    return dt.datetime.combine(day, dt.time(h, m), JST)


def run(i, status="completed", conclusion="success", created="2026-11-29T03:01:19Z"):
    return {"id": i, "status": status, "conclusion": conclusion, "created_at": created,
            "html_url": f"https://github.com/x/y/actions/runs/{i}"}


# 11/29 の昼（12:22）の状況: 2つとも起動せず、何も動いていない
FAILED = [run(46218698123, conclusion="startup_failure", created="2026-11-29T03:04:43Z"),
          run(46218435500, conclusion="startup_failure", created="2026-11-29T03:01:19Z"),
          run(46193206547, created="2026-11-28T21:45:33Z")]


def test_1129_noon_redispatch_and_notify_once():
    d = w.decide(at("12:22"), FAILED, [], True)
    assert d["dispatch"]
    assert d["redispatch_key"] == "watch-redispatch-20261129-12"
    assert d["new_failures"] == [46218435500, 46218698123]  # 古い順
    assert "呼び直しました" in d["message"] and "起動しませんでした" in d["message"]
    assert "46218435500" in d["message"] and "46218698123" in d["message"]
    # 次の見張り（12:37）: 印が付いているので、呼ばない・知らせない
    keys = [d["redispatch_key"], d["notified_key"]]
    d2 = w.decide(at("12:37"), FAILED, keys, True)
    assert not d2["dispatch"] and d2["message"] == "" and d2["new_failures"] == []
    # 次の時間帯（13:07）でまだ何も動いていなければ、もう一度だけ呼ぶ（知らせは呼び直しの分だけ）
    d3 = w.decide(at("13:07"), FAILED, keys, True)
    assert d3["dispatch"] and "起動しませんでした" not in d3["message"]


def test_running_or_waiting_means_no_dispatch():
    for st in ("in_progress", "queued", "pending", "waiting", "requested"):
        d = w.decide(at("12:22"), [run(1, status=st, conclusion=None)] + FAILED, [], True)
        assert not d["dispatch"], st
        # 起動しなかった回は知らせる（呼び直しはしない）
        assert "起動しませんでした" in d["message"] and "動いているので" in d["message"]


def test_all_fine_says_nothing():
    d = w.decide(at("12:22"), [run(1, status="in_progress", conclusion=None)], [], True)
    assert not d["dispatch"] and d["message"] == "" and d["notified_key"] == ""


def test_no_dispatch_at_night_or_after_last_race():
    for t in ("00:30", "03:00", "07:29", "22:51", "23:30"):
        assert not w.decide(at(t), [], [], True)["dispatch"], t
    # 最終レースが終わったら（公式サイトで全場「最終Ｒ発売終了」）、昼間でも呼ばない
    d = w.decide(at("21:07"), FAILED, [], False)
    assert not d["dispatch"] and "残っていない" in d["message"]
    assert w.decide(at("07:30"), [], [], True)["dispatch"]
    assert w.decide(at("22:50"), [], [], True)["dispatch"]


def test_fallback_when_site_unreadable():
    assert w.decide(at("20:52"), [], [], None)["dispatch"]
    assert not w.decide(at("21:07"), [], [], None)["dispatch"]


def test_old_failures_are_ignored():
    old = [run(9, conclusion="startup_failure", created="2026-11-27T03:01:19Z")]
    d = w.decide(at("12:22"), old, [], True)
    assert d["new_failures"] == []


def test_cancelled_and_failure_are_not_startup_failure():
    # 予約がたまって取り消された回（cancelled）や、途中で落ちた回（live.yml 自身が知らせる）は、ここでは知らせない
    rs = [run(1, conclusion="cancelled"), run(2, conclusion="failure")]
    d = w.decide(at("12:22"), rs, [], True)
    assert d["new_failures"] == [] and d["dispatch"]  # 何も動いていないので呼び直しはする


def test_notified_ids_from_keys():
    assert w.notified_ids(["watch-notified-1_2", "watch-redispatch-20261129-12", "watch-notified-3"]) == {"1", "2", "3"}


def _tbody(name, cell):
    return (f'<tbody><tr><td><img alt="{name}" /></td><td>{cell}</td>'
            f'<td><a href="/owpc/pc/race/raceindex?jcd=01&amp;hd=20261129">x</a></td></tr></tbody>')


def test_races_left_from_index():
    finished = _tbody("桐生", "最終Ｒ発売終了")
    assert w.races_left_from_index(finished * 16) is False
    assert w.races_left_from_index(finished * 15 + _tbody("下関", "9R 21:25")) is True
    assert w.races_left_from_index(finished + _tbody("下関", "中止")) is False
    assert w.races_left_from_index("<html>メンテナンス中</html>") is None


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
