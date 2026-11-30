#!/bin/zsh
# 締切前のオッズの記録（src/v3/snap_odds.py）を毎日動かす。Mac で動かしっぱなし用。
#   nohup caffeinate -i zsh scripts/v3_snap.sh >> ~/Desktop/競艇AI/data_full/logs/snap.log 2>&1 &
# 止まったら（再起動・ふたを閉じた）もう一度動かせば、その日の残りから続ける。
# 全体を { } でくくって最初に全部読ませる（動いている最中にこのファイルを書き換えても壊れないように）
{
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/Desktop/競艇AI/venv/bin/python}"
while true; do
  echo "== $(date '+%F %T') 開始"
  "$PY" src/v3/snap_odds.py
  code=$?
  zsh scripts/v3_sync.sh
  # 番組表が取れなかった（ネットにつながっていない等）ときは、23時までは10分後にやり直す（ミッドナイトの最終締切は 22:45 ごろ）。それ以外は次の日の 7:00 まで待つ
  if [ $code -eq 2 ] && [ $(date +%H) -lt 23 ]; then
    sleep 600
    continue
  fi
  now=$(date +%s); next=$(date -v+1d -v7H -v0M -v0S +%s)
  sleep $(( next - now ))
done
exit
}
