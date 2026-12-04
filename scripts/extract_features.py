# -*- coding: utf-8 -*-
"""
=============================================================================
 1試技（1セット）の生データから特徴量ベクトルを抽出するスクリプト

 入力:
   - IMU CSV:   data/<S>/<SES>/imu/setNN_BAR.csv        （無ければ動画のみの試技として扱う）
   - 骨格:      data/<S>/<SES>/pose/setNN_yolo_keypoints.csv（YOLO26。無ければ骨格特徴なし）
                data/<S>/<SES>/pose/setNN_yolo_info.json    （動画の縦横サイズ。無ければ動画から読む）
   - meta.json: data/<S>/<SES>/meta.json
   - 被験者情報: data/subjects.json（身長・1RM。あれば %1RM と m/s 換算に使う）
   - IMU の校正: data/_calib/calibration_BAR.json（calibrate_imu.py --apply が保存する。あれば IMU の加速度に
                当てはめてから速度を計算し、imu_calibrated = true と書く。無ければ当てはめない）

 出力:
   - data/<S>/<SES>/features/setNN_features.json（1試技ぶんの特徴量）
     "_" で始まるキー（レップごとの詳細）は aggregate_features.py で CSV に入れない

 特徴量:
   imu_*   バー IMU（速度・加速度・レップ単位の MCV/MPV・速度低下率）
   pose_*  骨格（正面撮影用）: レップ分割、テンポ、深さ、肩の上下動から見たバー速度、
           膝の開き（膝の内側への入り）、腰の横ブレ、肩・腰の傾き、体幹の側方傾斜、
           1レップ目 → 最終レップの変化（疲労によるフォームの崩れ）
           距離は「立位の肩〜足首の高さ」= 1 BL（body length）で正規化する
           切っていない動画でも、しゃがんだ位置から決めたセットの区間だけで計算する
   sync_*  動画と IMU の時刻のずれ（波形の相互相関）。合えば IMU のレップは動画のレップ区間で取る
           （imu_rep_source = video）。合わなければ IMU だけで数える（= imu）

 使い方:
   python scripts\\extract_features.py                    # data/ 配下を全自動
   python scripts\\extract_features.py --subject S001
   python scripts\\extract_features.py --force            # 既存の JSON も作り直す
   python scripts\\extract_features.py --meta data\\S001\\SES004\\meta.json --set_no 1 \\
       --imu data\\S001\\SES004\\imu\\set01_BAR.csv --pose data\\S001\\SES004\\pose\\set01_yolo_keypoints.csv

 依存ライブラリ:
   pip install numpy pandas scipy opencv-python
=============================================================================
"""

import sys
import json
import argparse
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks


SCRIPT_DIR = Path(__file__).resolve().parent
# プロジェクトルート: scripts/ 配下にあれば親、直下にあれば自分
PROJECT_ROOT = SCRIPT_DIR.parent if (SCRIPT_DIR.parent / "data").is_dir() else SCRIPT_DIR
DATA_ROOT  = PROJECT_ROOT / "data"
SUBJECTS_JSON = DATA_ROOT / "subjects.json"
G = 9.80665   # 重力加速度 [m/s^2]

# 骨格
POSE_CONF_MIN = 0.3      # これ未満の信頼度のキーポイントは欠損扱い
POSE_LPF_HZ   = 6.0      # キーポイント軌跡のローパス
# 身長に対する「肩峰〜足関節」の高さの比（Drillis & Contini: 肩峰高 0.818H − 足関節高 0.039H）
SHOULDER_ANKLE_RATIO = 0.779


# ===========================================================================
# 信号処理ユーティリティ
# ===========================================================================
def lowpass(x, fs, fc=10.0, order=4):
    nyq = fs / 2.0
    b, a = butter(order, fc / nyq, btype="low")
    return filtfilt(b, a, x)


def highpass(x, fs, fc=0.3, order=2):
    """カットオフが低いと端の歪みが長く続くので、端を十分に（1/fc 秒ぶん）折り返して延長する"""
    nyq = fs / 2.0
    b, a = butter(order, fc / nyq, btype="high")
    return filtfilt(b, a, x, padtype="odd", padlen=min(len(x) - 1, int(fs / fc)))


def integrate_trapz(x, dt):
    """累積台形積分"""
    return np.concatenate([[0.0], np.cumsum((x[:-1] + x[1:]) / 2.0 * dt)])


def _r(x, nd=4):
    """JSON 用に丸める。NaN / None は None"""
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    if np.isnan(xf) or np.isinf(xf):
        return None
    return round(xf, nd)


def _nanmean(arrs):
    """複数配列の要素ごとの平均（片方だけ欠損ならもう片方を使う）"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.vstack(arrs), axis=0)


def _nanstat(fn, x):
    """
    NaN を除いて統計量を計算する（全部 NaN なら NaN）。
    以前は NaN を除かずに fn を呼んでいたため、検出の弱いフレームが 0.3 秒以上続いて
    NaN が 1 つでも残ると、体の大きさ（BL）や立位の高さが NaN になり、
    「body too small or not detected」で骨格特徴がまるごと欠損していた（2026-10-30 修正）。
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(fn(x))


# ===========================================================================
# IMU: レップ検出
# ===========================================================================
def detect_reps(v, fs, expected_reps=None):
    """
    鉛直速度 v から、スクワットのレップ（上昇局面）を検出する。

    単純に上向きピークを拾うと、ラックアウトの持ち上げ動作まで
    レップとして数えてしまう。スクワット1レップは必ず
    「下降 → ボトム → 上昇」の順に起きるため、
    上昇ピークの直前に有意な下降があるものだけを採用する。

    expected_reps を渡すと（meta.json の reps_completed など）、
    候補が多すぎる場合に上位 N 個だけを残す。
    """
    vmax = float(np.max(np.abs(v))) if len(v) else 0.0
    if vmax <= 0.05:
        return np.array([], dtype=int)

    up_thresh   = max(0.12, 0.30 * vmax)   # 上昇とみなす速度
    down_thresh = max(0.08, 0.20 * vmax)   # 下降とみなす速度
    look_back   = int(fs * 3.0)            # 直前3秒の範囲で下降を探す

    cand, _ = find_peaks(v, height=up_thresh, distance=int(fs * 0.6))

    reps = []
    for p in cand:
        lo = max(0, p - look_back)
        window = v[lo:p]
        if len(window) == 0:
            continue
        # 直前に十分な下降があるか（= しゃがんでから立ち上がったか）
        if float(np.min(window)) <= -down_thresh:
            reps.append(p)

    # 下降を伴うものが1つも無ければ、最大ピークだけ残す（ポーズ動作などの保険）
    if not reps and len(cand):
        reps = [int(cand[np.argmax(v[cand])])]

    reps = np.array(sorted(reps), dtype=int)

    # 実測レップ数が分かっている場合は、速度の大きい順に上位 N 個を残す
    if expected_reps and len(reps) > expected_reps:
        top = sorted(reps, key=lambda i: v[i], reverse=True)[:expected_reps]
        reps = np.array(sorted(top), dtype=int)

    return reps


def imu_vertical_velocity(imu_df: pd.DataFrame, fs: float, dt: float):
    """
    バーの鉛直加速度と速度を求める。

    1. 鉛直加速度 = 3軸合成加速度 − 重力の実測値
       重力は「加速度の揺れが小さく、ジャイロ（オフセット除去後）も小さい」静かな区間の中央値。
       → センサの向きの誤差や、静止時の値のずれ（SES004 では 1.05 g 前後）の影響を受けにくい
    2. 静止点を探す: 加速度が静かで重力の実測値に近く、ハイパス（0.15 Hz）後の速度もほぼ 0 の区間
       （一定速度の下降は加速度だけ見ると静止に見えるが、速度が大きいので選ばれない）
    3. 速度 = 生の積分 − 静止点どうしを直線でつないだドリフト（ZUPT）
       ハイパスの速度をそのまま使うと、遅いレップ（周期がカットオフに近い）の波形が削られて
       MCV を過小評価する（合成データの 8 レップ目で約 25% 低く出た）
       静止点が 2 つ未満のときだけ、ハイパスの速度を使う
    戻り値: (a_vert [m/s^2], v [m/s], 重力の実測値 [g], 生の積分, ハイパス後の速度, 静止点)
    """
    ax = imu_df["ax_g"].to_numpy(); ay = imu_df["ay_g"].to_numpy(); az = imu_df["az_g"].to_numpy()
    n = len(az)
    acc = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    gyr = imu_df[["gx_dps", "gy_dps", "gz_dps"]].to_numpy(dtype=float)
    gyr = np.linalg.norm(gyr - np.median(gyr, axis=0), axis=1)   # M5 のジャイロはオフセットが大きい
    long_enough = n > int(fs * 0.5)
    acc_lp = lowpass(acc, fs, fc=10.0) if long_enough else acc
    gyr_lp = lowpass(gyr, fs, fc=5.0) if long_enough else gyr

    acc_sd = pd.Series(acc_lp).rolling(max(3, int(0.2 * fs)), center=True, min_periods=3).std().to_numpy()
    quiet = (acc_sd < 0.02) & (gyr_lp < 10.0)
    g_ref = float(np.median(acc_lp[quiet])) if quiet.sum() > int(0.2 * fs) else float(np.median(acc_lp))

    a_vert = (acc_lp - g_ref) * G
    v_raw = integrate_trapz(a_vert, dt)
    v_hp = highpass(v_raw, fs, fc=0.15) if n > int(fs * 3) else v_raw - np.mean(v_raw)

    # 遅いレップの上昇中も加速度の揺れは小さいが、加速・減速の局面では重力からずれるので除ける
    still = quiet & (np.abs(acc_lp - g_ref) < 0.03) & (np.abs(v_hp) < 0.1)
    centers, anchors, i = [], [], 0
    min_len = max(3, int(0.1 * fs))
    while i < n:
        if still[i]:
            j = i
            while j + 1 < n and still[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                centers.append((i + j) / 2.0)
                anchors.append(float(np.mean(v_raw[i:j + 1])))
            i = j + 1
        else:
            i += 1
    if len(centers) >= 2:
        v = v_raw - np.interp(np.arange(n), centers, anchors)
    else:
        v = v_hp
    return a_vert, v, g_ref, v_raw, v_hp, [int(c) for c in centers]


REP_GAP_OK_S = 6.0       # セット内のレップ間隔として普通の長さ [s]（これを超える間隔は減点）
REP_GAP_PENALTY = 0.05   # 超えた 1 秒あたりの減点 [m]


def select_reps(v_hp, fs, dt, expected_reps=None, min_rom=0.15):
    """
    おおまかな速度 v_hp からスクワットのレップを選ぶ。
    戻り値: [(下降の始まり, 下降のピーク, 上昇のピーク), ...]（時刻順）

    1. 「直前に下降がある上昇ピーク」を候補にする。
    2. 同じ上昇区間（速度が正の区間）に入るピークは1つにまとめる。
       重いレップは上昇中の速度に山が2つできる（切り返し直後と、スティッキングポイントを越えた後）。
       まとめないと同じレップが2回数えられ、本物のレップが押し出される（2026-10-15 の SES005 で発生）。
    3. 下降と上昇の変位の小さい方（ROM）が min_rom [m] 以上のものだけ残す。
       ラックアウト・ラックイン・歩き出しは上下動が数 cm なので外れる。
       片側だけ大きいもの（ハイパスのドリフトで膨らんだ見かけの上下動）も外れやすい。
    4. レップ数が分かっていて候補が多いときは、時刻が連続する N 個の組のうち
       「ROM の合計 − 間隔が空きすぎた分の減点」が最大の組を選ぶ。
       セットのレップは続けて行うので、離れた位置の候補（ラックアウト前後の動きなど）は選ばれにくい。
    """
    n = len(v_hp)
    by_seg = {}
    for pk in detect_reps(v_hp, fs, expected_reps=None):
        pk = int(pk)
        lo = max(0, pk - int(3.0 * fs))
        dmin = lo + int(np.argmin(v_hp[lo:pk + 1]))
        ds = dmin
        while ds > 0 and v_hp[ds - 1] < -0.03:
            ds -= 1
        zb = dmin
        while zb < pk and v_hp[zb] <= 0:
            zb += 1
        ze = pk
        while ze < n - 1 and v_hp[ze + 1] > 0:
            ze += 1
        zd = zb - 1
        while zd > 0 and v_hp[zd - 1] < 0:
            zd -= 1
        up = float(np.sum(v_hp[zb:ze + 1]) * dt)
        down = float(-np.sum(v_hp[max(zd, 0):zb]) * dt)
        key = (zb, ze)
        # 同じ上昇区間のピークは、速度の高い方を代表にする（後で区間内の最大値を取り直す）
        if key not in by_seg or v_hp[pk] > v_hp[by_seg[key][2]]:
            by_seg[key] = (ds, dmin, pk, min(up, down))
    cands = sorted(c for c in by_seg.values() if c[3] >= min_rom)

    if expected_reps and len(cands) > expected_reps:
        N = int(expected_reps)
        best, best_score = None, -np.inf
        for i in range(len(cands) - N + 1):
            group = cands[i:i + N]
            gaps = [(group[k + 1][2] - group[k][2]) * dt for k in range(N - 1)]
            score = (sum(c[3] for c in group)
                     - REP_GAP_PENALTY * sum(max(0.0, g - REP_GAP_OK_S) for g in gaps))
            if score > best_score:
                best, best_score = group, score
        cands = best
    return [(ds, dmin, pk) for ds, dmin, pk, _ in cands]


LOCKOUT_POST_S = 1.5   # 動画のレップの終わりが分かるとき、ロックアウトは少なくともその何秒後まで探すか
                       # （修正の時点の実データ 146 レップでは、ロックアウトは動画のレップの終わりの 0.13〜1.43 秒後）


def solve_lockout(v_raw, a0, pk, fs, dt, limit=None, rep_end=None):
    """
    1レップ分のドリフトを解く。立位（a0: 速度 0）から始まり、ロックアウト T で
    「速度 0 かつ 変位 0（立位の高さに戻る）」になるように、一定のずれ（センサのバイアス）を引く。
    T は上昇ピークの後 2.5 秒の中で、変位の残りが最小に近い最初の時刻。
    limit（次のレップの下降の始まり）があれば、T はそれより後にしない（2026-11-06 修正）。
    それまでは、回と回の間が短いと（立ち上がってから次のしゃがみ始めまで 0.5〜0.6 秒）2.5 秒の中に次のレップの
    しゃがみが入り、そこで変位の残りが 0 を横切るので T を次のレップの中に取り違え、そのレップと次のレップの速度が
    崩れていた（11/6 の 80 kg×8 の 4 回目が IMU 0.083 m/s、動画 0.545 m/s）。
    limit が上昇ピークの直後より前にある（区切りがおかしい）ときは使わない。
    rep_end（動画のレップの終わり = 肩が沈み込みの 1 割まで戻った時刻、の位置）があれば、T はその SYNC_PAD_S 秒前より
    前にしない。探す範囲は、少なくともその LOCKOUT_POST_S 秒後までとる（2026-11-16 修正）。
    それまでは、いちばん速い所が上昇の前半にあり、その後で止まりかけるレップで、止まりかけた所を T に取り違える
    ことがあった（合成データ。実データにはまだ無い）:
      ・a0 が遠い（レップの前に長く静止していた）とき。T の速度を 0 に合わせる直線の補正が長い区間に掛かるので、
        止まりかけた所の小さな下向きの速度（−0.05 m/s ほど）が、残りの高さを打ち消す大きさの変位になる
      ・上昇が長く、ロックアウトがピークの 2.5 秒後までに来ないとき。範囲の中でいちばんましな所が選ばれる
    実データの 146 レップは、どれも T が動画のレップの終わりより後ろで、範囲も広がらないので、値は変わらない。
    戻り値: (T, 補正後の速度 v[a0:T+1])
    """
    lo, hi = pk + max(1, int(0.05 * fs)), min(len(v_raw) - 1, pk + int(2.5 * fs))
    if rep_end is not None:
        lo = max(lo, int(rep_end) - int(SYNC_PAD_S * fs))
        hi = max(hi, min(len(v_raw) - 1, int(rep_end) + int(LOCKOUT_POST_S * fs)))
    if limit is not None and int(limit) >= lo:
        hi = min(hi, int(limit))
    results = []
    for T in range(lo, hi + 1):
        seg = v_raw[a0:T + 1] - v_raw[a0]
        L = len(seg) - 1
        if L <= 0:
            continue
        vc = seg - (seg[-1] / L) * np.arange(L + 1)
        disp = float(np.sum((vc[:-1] + vc[1:]) / 2.0) * dt)
        results.append((abs(disp), T, vc))
    if not results:
        seg = v_raw[a0:pk + 1] - v_raw[a0]
        return pk, seg
    best = min(r[0] for r in results)
    T, vc = next((r[1], r[2]) for r in results if r[0] <= best + 0.005)
    return T, vc


RISE_DONE_FRAC = 0.9   # 上がり終わりにしてよい高さ: 底から「レップの中でいちばん高い所」までの、この割合。ここに届く前に
                       # 速度がしきい値を下回っても、上がる途中で止まりかけただけとみなす（骨格のレップの終わり =
                       # 沈み込みの 1 割まで戻った所: detect_pose_reps と同じ割合）
RISE_POST_S = 0.2      # 上昇の続きを探すのは、動画のレップの終わり（沈み込みの 1 割まで戻った時刻）のこの秒数後まで
                       # （compare_video_imu.PEAK_POST_S と同じ。その先は立ち上がりきった後の揺れ・歩き出しが入る）


def rise_end(v, z, b, p, thr, stop, limit):
    """
    上がり終わりの位置（v・z の番号）。IMU の特徴量（concentric_phase）にも、動画と IMU の比較
    （compare_video_imu.rep_metrics。横からの比較も）にも同じ決め方を当てる。
      v: 速度（上が正）、z: 位置（上が正。b からの差だけを使う）、b: 底、p: 上昇でいちばん速い所、thr: 速度のしきい値
      基本は、p のあとで速度が thr を下回る直前（速度が thr を超えている間は stop まで進む）。
      ただし、そこでの高さ（b から）が「b〜limit でいちばん高い所」の RISE_DONE_FRAC に届いていなければ、
      上がる途中で止まりかけただけとみなし、limit までに速度がもう一度 thr を超える所から続ける（2026-11-16 修正）。
      続きが limit までに無ければ、そこまでを上昇とする。
    それまでは基本の決め方だけだったので、いちばん速い所が上昇の前半にあり、その後で止まりかけるレップでは、
    止まりかけた所を上がり終わりと数えていた（修正の時点の実データ 146 レップには無い: どのレップもいちばん速い所は
    上昇時間の 67 % より後ろで、上がり終わりでの高さは 95 % 以上。RPE 9・10 のきついセットで起こりうる）。
    limit の手前で最後に thr を超えた所、とはしない: 立ち上がりきった後の小さな揺れ（IMU では、上がり終わりの
    0.18〜0.27 秒後に 0.05〜0.13 m/s の上向きの速度が 0.04〜0.18 秒。ロックアウトまでの範囲で 146 レップ中 28 レップ）
    まで上昇に数えてしまう。
    IMU のロックアウト（solve_lockout）そのものを止まりかけた所に取り違えると、limit がそこになり、ここでも上昇が切れる。
    合成データでは、レップの前の静止点からいちばん速い所まで 6.7 秒以上あると 8 通り中 4 通りで起きた（上昇 2.5〜3.5 秒の
    1 回目。4.7 秒以下では 40 レップ中 0。実データの 146 レップでは 7.9 秒が 1 レップ、ほかは 4.7 秒以下）。上昇が 4 秒以上
    のときは、静止の長さによらず起きた。動画のレップ区間があるときは、solve_lockout が取り違えないようにした（2026-11-16）。
    残っている弱点（未修正）: IMU だけでレップを数えるとき（時刻合わせが合わなかったセット）は、この取り違えが残る。
    """
    n = len(v)
    stop, limit = min(int(stop), n - 1), min(int(limit), n - 1)

    def run_end(i):
        while i < stop and v[i + 1] > thr:
            i += 1
        return i

    e = run_end(int(p))
    if limit <= e:
        return e
    top = float(np.nanmax(z[b:limit + 1]) - z[b])
    if not top > 0:
        return e
    while (z[e] - z[b]) < RISE_DONE_FRAC * top:
        j = e + 1
        while j <= limit and not v[j] > thr:
            j += 1
        if j > limit:
            break
        e = run_end(j)
    return e


def concentric_phase(v, a, p, b=None, limit=None):
    """
    レップの上昇ピーク p を含むコンセントリック区間 [s, e] と、推進局面の終わり pe を返す。
    しきい値 = ピークの 5%（最低 0.02 m/s）。0 を境にすると、残ったわずかなずれで静止中まで上昇に数えてしまう。
      s  : 底 b（いちばん低い位置）のあとで、速度が初めてしきい値を超えた所。
           b が無いときは、ピークからさかのぼってしきい値を超えて続く区間の始まり（以前の決め方）
      e  : 上がり終わり（rise_end）。ピークのあと、速度がしきい値を下回る直前。底 b とレップの終わり limit
           （上昇の続きを探す範囲の終わり）が分かっていれば、バーがいちばん高い所の 9 割に届く前に速度が落ちても
           終わりにせず、その先へ続ける。どちらかが無いときは、ピークのあとでしきい値を下回る直前（以前の決め方）
      pe : ピーク以降で加速度が −g を下回る直前（MPV の定義: 減速が重力より大きい局面を除く）
    2026-11-12 修正: 以前は s もピークからさかのぼって決めていたので、上がる途中で速度がしきい値まで落ちると、
    落ちた所より前が上昇から切れていた（11/10 set03 の 4 回目: 上がる途中でバーの端の IMU の速度が
    0.25 秒ほど −0.05 m/s まで落ち、上昇時間 0.93 秒・MCV 0.360。動画は 1.97 秒・0.306。
    落ちた原因は分かっていない: バーが左右に揺れたためかどうかは確かめられていない）。
    2026-11-16 修正: e も、止まりかけた所で切れないようにした（rise_end）。
    """
    n = len(v)
    thr = max(0.02, 0.05 * float(v[p]))
    if b is not None and 0 <= b <= p:
        s = int(b)
        while s < p and not v[s] > thr:
            s += 1
    else:
        s = p
        while s > 0 and v[s - 1] > thr:
            s -= 1
    if b is not None and 0 <= b <= p and limit is not None:
        b = int(b)
        z = np.cumsum(v[b:])            # 底からの高さ（割合だけを使うので、時間刻みは掛けない）
        e = b + rise_end(v[b:], z, 0, p - b, thr, n - 1 - b, int(limit) - b)
    else:
        e = p
        while e < n - 1 and v[e + 1] > thr:
            e += 1
    pe = e
    for i in range(p, e + 1):
        if a[i] < -G:
            pe = max(s, i - 1)
            break
    return s, e, pe


# ===========================================================================
# IMU 特徴量抽出
# ===========================================================================
IMU_COLS = ["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]


def imu_on_device_clock(imu_df: pd.DataFrame) -> pd.DataFrame:
    """
    IMU を M5 の時計（boot_ms）で等間隔に並べ直す（2026-10-31）。
    timestamp_ms の基準（SPACE からの PC の時刻）は変えない: boot_ms → 受信時刻を直線で対応づける。

    受信時刻は Wi-Fi でまとめて届くので間隔が揺れる（見かけ 85〜111 Hz）。その中央値を時間刻みにすると
    速度がセットごとに −15〜+11 % ずれていた。M5 は 10 ms ごとに測るが、2 秒ごとに約 45 ms 止まって
    1〜2 ms 間隔で追いつくので、boot_ms の時刻で等間隔の格子に線形補間する（送信の欠けも埋まる）。
    boot_ms が無い（合成データ）か単調に増えていない（途中で再起動）ときはそのまま返す。
    """
    if "boot_ms" not in imu_df.columns or len(imu_df) < 20:
        return imu_df
    b = imu_df["boot_ms"].to_numpy(dtype=float) / 1000.0
    if not np.all(np.diff(b) > 0):
        return imu_df
    tp = imu_df["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    slope, icpt = np.polyfit(b, tp, 1)
    if abs(slope - 1.0) > 0.01:     # 時計の進みの差は 0.1 % もない。外れたら受信が大きく止まった
        slope, icpt = 1.0, float(np.median(tp - b))
    dt = float(np.median(np.diff(b)))
    grid = np.arange(b[0], b[-1] + dt / 2, dt)
    out = pd.DataFrame({"timestamp_ms": (icpt + slope * grid) * 1000.0})
    for c in IMU_COLS:
        out[c] = np.interp(grid, b, imu_df[c].to_numpy(dtype=float))
    return out


# ---------------------------------------------------------------------------
# 加速度センサの校正（calibrate_imu.py。2026-11-16）
#   data/_calib/calibration_<デバイス>.json（calibrate_imu.py --apply が保存する）があれば、IMU を読むときに
#   本当の加速度 = (読み − ゼロ点のずれ) / 感度 を軸ごとに当てはめてから、速度を計算する。無ければ何もしない
#   （校正を入れる前と同じ計算）。当てはめるのは読み込んだ表だけで、元の CSV（imu/setNN_*.csv・raw_*.csv）は書き換えない。
#   当てはめる前は静止で 1.04〜1.05 g と出ていた（主に z のゼロ点のずれ +0.049 g。感度のずれは 0.2〜0.4 %）。
#   当てはめると静止時の値は 1.00 g 前後になる（S001 の 26 セットで 0.992〜1.002 g）。校正から計算した速度の倍率の違いは
#   0.2 % だが、実際のレップごとの MCV は平均 +0.6 %・SD 2.8 % 動いた（146 レップ。レップごとのドリフトの解き直しが
#   入力のわずかな違いに敏感なため）。動画との差のばらつきは 0.0179 → 0.0164 m/s と少し小さくなった（参考値）。
# ---------------------------------------------------------------------------
CALIB_DIR = "_calib"
ACC_COLS = ["ax_g", "ay_g", "az_g"]


def data_root_of(meta_json) -> Path:
    """meta.json（data/<被験者>/<セッション>/meta.json）から data/ の場所（校正のファイルを探す場所）"""
    p = Path(meta_json).resolve()
    return p.parents[2] if len(p.parents) > 2 else p.parent


def imu_device_of(imu_csv) -> str:
    """IMU の CSV の名前（set01_BAR.csv・raw_BAR.csv）からデバイス名（BAR）"""
    return Path(imu_csv).stem.split("_", 1)[-1]


def load_calibration(data_root, device: str) -> Optional[dict]:
    """
    解析に使う校正: <data_root>/_calib/calibration_<デバイス>.json。無ければ None（当てはめない）。
    ファイルはあるのに値が読めない・足りないときは止める（黙って当てはめずに進むと、気づかないまま数字が変わる）。
    戻り値: {"offset_g": [x, y, z], "sensitivity": [x, y, z], "sources": 元にした校正の記録, "path": ファイルの場所}
    """
    path = Path(data_root) / CALIB_DIR / f"calibration_{device}.json"
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        offset = [float(x) for x in d["offset_g"]]
        sens = [float(x) for x in d["sensitivity"]]
        if len(offset) != 3 or len(sens) != 3 or not all(0.5 < s < 2.0 for s in sens):
            raise ValueError("offset_g・sensitivity は 3 軸ぶん、感度は 1 前後の値")
    except Exception as e:
        raise ValueError(f"校正のファイルが読めません: {path}（{e}）。python scripts\\calibrate_imu.py --apply で作り直すか、"
                         f"data\\{CALIB_DIR}\\_archive\\ へ移してください") from e
    return {"offset_g": offset, "sensitivity": sens, "sources": d.get("sources"), "path": str(path)}


def apply_calibration(imu_df: pd.DataFrame, calib: Optional[dict]) -> pd.DataFrame:
    """
    加速度の 3 軸に校正を当てはめた表を返す: 本当の加速度 = (読み − ゼロ点のずれ) / 感度（軸ごと。単位 g）。
    ジャイロ・時刻と、元の表は変えない。calib が None なら表をそのまま返す。
    同じ表に 2 回当てはめないこと（CSV を読んだ直後に 1 回だけ: read_imu）
    """
    if not calib:
        return imu_df
    out = imu_df.copy()
    for c, b, s in zip(ACC_COLS, calib["offset_g"], calib["sensitivity"]):
        out[c] = (imu_df[c].to_numpy(dtype=float) - float(b)) / float(s)
    return out


def read_imu(imu_csv, data_root):
    """IMU の CSV を読み、解析に使う校正（あれば）を当てはめる。戻り値: (表, 使った校正 か None)"""
    calib = load_calibration(data_root, imu_device_of(imu_csv))
    return apply_calibration(pd.read_csv(imu_csv), calib), calib


def imu_recv_rate_hz(imu_df: pd.DataFrame) -> float:
    """受信レート [Hz] = 受け取ったサンプル数 / M5 の時計での長さ（送信の欠けがあると 100 Hz より下がる）"""
    if "boot_ms" in imu_df.columns and len(imu_df) >= 2:
        span = (float(imu_df["boot_ms"].iloc[-1]) - float(imu_df["boot_ms"].iloc[0])) / 1000.0
        if span > 0:
            return (len(imu_df) - 1) / span
    dt = float(np.median(np.diff(imu_df["timestamp_ms"].to_numpy() / 1000.0)))
    return 1.0 / dt if dt > 0 else float("nan")


def imu_rep_velocity(imu_df: pd.DataFrame, expected_reps=None, rep_windows=None) -> dict:
    """
    IMU の時刻・鉛直加速度・速度と、レップの上昇ピークの位置を返す
    （compute_imu_features と compare_video_imu.py で同じ速度を使うため）。

    速度はレップごとに「ロックアウトで速度0・変位0」でドリフトを解き直したもの
    （挙上の直後はすぐラックへ歩くので、ロックアウト後に静止区間が無いことが多い）。
    ロックアウトは次のレップの下降の始まりより前で探す（回と回の間が短いセット。solve_lockout、2026-11-06）。
    動画のレップ区間があれば、その終わりの SYNC_PAD_S 秒前より後ろで探す（上がる途中で止まりかけた所を
    ロックアウトに取り違えないため。2026-11-16）。
    rep_windows（動画のレップ区間を IMU の時刻に直したもの）があればその区間でレップを取り、
    無ければ IMU だけで数える。時刻は M5 の時計（imu_on_device_clock）。
    底（bottoms）は、下降の速度のピークから上昇のピークまでで位置がいちばん低い所（上昇は底から数える。2026-11-12）。
    速度ではなく位置で探すので、上がる途中で速度が 0 を下回っても、そこを底と取り違えない。
    上昇の続きを探す範囲の終わり（limits。rise_end に渡す。2026-11-16）は、ロックアウト。動画のレップ区間があれば、
    その終わりの RISE_POST_S 秒後とロックアウトの早い方（ロックアウトまでだと、立ち上がりきった後の揺れが入る）。
    戻り値: {"t", "fs", "dt", "a", "v", "g_ref", "peaks", "bottoms", "limits", "rep_source", "n_still"（静止区間の数）,
            "starts"（各レップの下降の始まり。IMU だけで区切ったレップの区間に使う。compare_video_imu。2026-12-04）}
    """
    imu_df = imu_on_device_clock(imu_df)
    t = imu_df["timestamp_ms"].to_numpy() / 1000.0   # [s]
    dt_med = float(np.median(np.diff(t)))
    fs = 1.0 / dt_med if dt_med > 0 else 100.0

    # 鉛直加速度（重力は静止区間で実測）と速度（静止点の間でドリフト補正）
    az_dyn_lp, v, g_ref, v_raw, v_hp, anchors = imu_vertical_velocity(imu_df, fs, dt_med)

    if rep_windows:
        rep_idx, rep_tes, rep_ends = reps_from_video(v_hp, t, rep_windows, fs)
        rep_source = "video"
    else:
        rep_idx = select_reps(v_hp, fs, dt_med, expected_reps=expected_reps)
        rep_tes = rep_ends = [None] * len(rep_idx)
        rep_source = "imu"
    v = v.copy()
    starts, peaks, bottoms, limits, prev_T = [], [], [], [], None
    for k, (ds, dmin, pk) in enumerate(rep_idx):
        before = [c for c in anchors if c <= ds]
        a0 = before[-1] if before else ds
        if prev_T is not None and prev_T > a0:
            a0 = prev_T
        nxt = rep_idx[k + 1][0] if k + 1 < len(rep_idx) else None   # 次のレップの下降の始まり（最後のレップは無し）
        T, vc = solve_lockout(v_raw, a0, pk, fs, dt_med, limit=nxt, rep_end=rep_tes[k])
        v[a0:T + 1] = vc
        prev_T = T
        p_new = int(dmin + np.argmax(v[dmin:T + 1]))
        # 同じレップを2回数えない（前のレップのピーク以前に戻るものは捨てる）
        if peaks and p_new <= peaks[-1]:
            continue
        starts.append(int(ds))
        peaks.append(p_new)
        bottoms.append(int(dmin + np.argmin(np.cumsum(v[dmin:p_new + 1]))))   # 位置がいちばん低い所
        limits.append(int(T) if rep_ends[k] is None else int(min(T, rep_ends[k])))
    return {"t": t, "fs": fs, "dt": dt_med, "a": az_dyn_lp, "v": v, "g_ref": g_ref,
            "starts": np.array(starts, dtype=int),
            "peaks": np.array(peaks, dtype=int), "bottoms": np.array(bottoms, dtype=int),
            "limits": np.array(limits, dtype=int), "rep_source": rep_source, "n_still": len(anchors)}


def compute_imu_features(imu_df: pd.DataFrame, expected_reps=None, rep_windows=None) -> dict:
    """
    IMU CSV (timestamp_ms, ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps)
    から特徴量を計算する。

    expected_reps: meta.json の reps_completed（分かっていれば検出を補正する）
    rep_windows  : 動画で数えたレップの区間を IMU の時刻に直したもの [(始まり, 底, 終わり) [s], ...]。
                   あれば IMU のレップはこの区間で取る（時刻合わせ: sync_video_imu）。無ければ IMU だけで数える
    注意: 3軸合成加速度を使うので向きの誤差には強いが、水平方向の加速度が大きいと誤差になる。
          roll/pitch はジャイロの単純積分で
          ドリフトを含むため、学習には使わない（train_rpe_model.py で除外）。
    """
    if len(imu_df) < 20:
        return {"imu_n_samples": len(imu_df), "imu_error": "too few samples"}

    n, recv_hz = len(imu_df), imu_recv_rate_hz(imu_df)
    imu_df = imu_on_device_clock(imu_df)
    m = imu_rep_velocity(imu_df, expected_reps=expected_reps, rep_windows=rep_windows)
    t, dt_med = m["t"], m["dt"]
    az_dyn_lp, v, g_ref, peaks, rep_source = m["a"], m["v"], m["g_ref"], m["peaks"], m["rep_source"]

    gx = imu_df["gx_dps"].to_numpy()
    gy = imu_df["gy_dps"].to_numpy()

    # 各種統計
    peak_v_up   = float(np.max(v))                # 上向きピーク速度
    peak_v_down = float(np.min(v))                # 下向きピーク速度
    mean_v_up   = float(np.mean(v[v > 0])) if np.any(v > 0) else 0.0
    mean_v_down = float(np.mean(v[v < 0])) if np.any(v < 0) else 0.0

    rms_a = float(np.sqrt(np.mean(az_dyn_lp ** 2)))
    peak_a = float(np.max(np.abs(az_dyn_lp)))

    # Jerk（加速度の時間微分）
    jerk = np.diff(az_dyn_lp) / dt_med            # [m/s^3]
    max_jerk = float(np.max(np.abs(jerk)))
    mean_jerk = float(np.mean(np.abs(jerk)))

    # コンセントリック相 / エキセントリック相の時間
    concentric_time = float(np.sum(v > 0.05) * dt_med)
    eccentric_time  = float(np.sum(v < -0.05) * dt_med)
    total_time = float(t[-1] - t[0])

    n_reps = int(len(peaks))

    # レップごとの指標（ピーク速度・MCV・MPV・コンセントリック時間）
    reps = []
    for p, b, lim in zip(peaks, m["bottoms"], m["limits"]):
        s, e, pe = concentric_phase(v, az_dyn_lp, int(p), int(b), int(lim))
        reps.append({
            "peak_t_s": float(t[p]),
            "start_t_s": float(t[s]),
            "end_t_s": float(t[e]),
            "peak_v": float(v[p]),
            "mcv": float(np.mean(v[s:e + 1])),
            "mpv": float(np.mean(v[s:pe + 1])),
            "concentric_s": float(t[e] - t[s]),
        })

    def first(key):
        return reps[0][key] if reps else float("nan")

    def last(key):
        return reps[-1][key] if reps else float("nan")

    def mean(key):
        return float(np.mean([r[key] for r in reps])) if reps else float("nan")

    # Velocity Loss (VL) = (最初のレップ − 最終レップ) / 最初のレップ
    # 1レップのセットでは定義できないため None にする
    def vloss(key):
        if n_reps >= 2 and first(key) > 0.01:
            return (first(key) - last(key)) / first(key) * 100.0
        return float("nan")

    # 水平方向ブレ（gx, gy 積分 → 角度変化。ドリフト込みなので参考値）
    roll  = integrate_trapz(gx, dt_med)
    pitch = integrate_trapz(gy, dt_med)

    return {
        "imu_n_samples":              int(n),
        "imu_fs_hz":                  round(recv_hz, 2),   # 受信レート（M5 の時計で数える）
        "imu_gravity_ref_g":          round(g_ref, 4),
        # 静止区間の数（0 = 担いでいる間ずっと揺れていて、重力・ドリフトの補正の足場がない。要確認）
        "imu_n_still":                int(m["n_still"]),
        # M5 の向きの確認用（画面が真上なら +1 g 前後）
        "imu_az_median_g":            round(float(np.median(imu_df["az_g"])), 3),
        "imu_total_time_s":           round(total_time, 3),
        "imu_concentric_time_s":      round(concentric_time, 3),
        "imu_eccentric_time_s":       round(eccentric_time, 3),

        "imu_peak_velocity_up_mps":   round(peak_v_up,   4),
        "imu_peak_velocity_down_mps": round(peak_v_down, 4),
        "imu_mean_velocity_up_mps":   round(mean_v_up,   4),
        "imu_mean_velocity_down_mps": round(mean_v_down, 4),

        "imu_n_reps_detected":         n_reps,
        "imu_rep_source":              rep_source,   # video = 動画のレップ区間で取った / imu = IMU だけで数えた
        "imu_first_rep_peak_v_mps":    _r(first("peak_v")),
        "imu_last_rep_peak_v_mps":     _r(last("peak_v")),
        "imu_mean_rep_peak_v_mps":     _r(mean("peak_v")),
        "imu_velocity_loss_pct":       _r(vloss("peak_v"), 2),

        # VBT の標準指標（レップ単位）
        "imu_first_rep_mcv_mps":       _r(first("mcv")),
        "imu_last_rep_mcv_mps":        _r(last("mcv")),
        "imu_mean_rep_mcv_mps":        _r(mean("mcv")),
        "imu_first_rep_mpv_mps":       _r(first("mpv")),
        "imu_mean_rep_mpv_mps":        _r(mean("mpv")),
        "imu_velocity_loss_mcv_pct":   _r(vloss("mcv"), 2),
        "imu_first_rep_concentric_s":  _r(first("concentric_s"), 3),
        "imu_mean_rep_concentric_s":   _r(mean("concentric_s"), 3),

        "imu_rms_accel_mps2":          round(rms_a, 4),
        "imu_peak_accel_mps2":         round(peak_a, 4),
        "imu_max_jerk_mps3":           round(max_jerk, 2),
        "imu_mean_jerk_mps3":          round(mean_jerk, 2),

        "imu_bar_roll_range_deg":      round(float(np.max(roll) - np.min(roll)), 2),
        "imu_bar_pitch_range_deg":     round(float(np.max(pitch) - np.min(pitch)), 2),

        "_imu_reps": [{k: round(val, 4) for k, val in r.items()} for r in reps],
    }


# ===========================================================================
# 動画と IMU の時刻合わせ（波形の相互相関）
#   動画（肩の上下の速度）と IMU（バーの上下の速度）の波形を重ねて、ずれを求める。
#   ファイルの撮影日時や、動画をどこで切ったかには依らない（LINE で保存した動画でもよい）。
#   合えば、動画で数えたレップの区間で IMU のレップを取る（IMU だけだと、ラックアウト直後の
#   1 回目を取りこぼしたり、ラックインを 1 回と数えることがある。2026-10-20 set02・10-29 set01）。
# ===========================================================================
SYNC_RATE_HZ = 50.0      # 重ねるときの時間の刻み [Hz]
SYNC_MIN_OVERLAP = 0.6   # 重なりの最低割合（短い方の長さに対して）
SYNC_R_MIN = 0.6         # 相関がこれ未満なら合わなかったとみなし、IMU だけでレップを数える
SYNC_MARGIN_MIN = 0.05   # 1 秒以上離れた別のずれでの相関との差がこれ未満なら、1 レップずれの恐れがあるので使わない
SYNC_PAD_S = 0.3         # 動画のレップ区間を IMU に写すときの余裕 [s]


def _shoulder_up_velocity(kp_df, width, height, fs):
    """肩の上向きの速度（ピクセル/秒。倍率は相関に関係しない）。時刻は動画の先頭からの秒"""
    pts = _load_points(kp_df, width, height, fs)
    sh_y = pd.Series(_nanmean([pts["left_shoulder"][1], pts["right_shoulder"][1]]))
    sh_y = sh_y.interpolate(limit_direction="both").to_numpy()
    if np.all(np.isnan(sh_y)):
        return None, None
    return np.arange(len(sh_y)) / fs, -np.gradient(sh_y) * fs


def offset_curve(t_a, v_a, t_b, v_b, rate=SYNC_RATE_HZ, min_overlap=SYNC_MIN_OVERLAP):
    """
    波形 a（動画）を b（IMU）の上で滑らせたときの、ずれ [s]（b の時刻 = a の時刻 + ずれ）ごとの相関係数。
    戻り値: (ずれ の配列, 相関 の配列)。重ねられなければ (None, None)
    """
    ga = np.arange(t_a[0], t_a[-1], 1.0 / rate)
    gb = np.arange(t_b[0], t_b[-1], 1.0 / rate)
    if len(ga) < rate or len(gb) < rate:
        return None, None
    a, b = np.interp(ga, t_a, v_a), np.interp(gb, t_b, v_b)
    na, nb = len(a), len(b)
    m_min = max(int(rate), int(min_overlap * min(na, nb)))
    lags, rs = [], []
    for k in range(-(na - m_min), nb - m_min + 1):
        j0, j1 = max(0, -k), min(na, nb - k)
        if j1 - j0 < m_min:
            continue
        x, y = a[j0:j1], b[j0 + k:j1 + k]
        sx, sy = x.std(), y.std()
        if sx < 1e-9 or sy < 1e-9:
            continue
        lags.append(k)
        rs.append(float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)))
    if not rs:
        return None, None
    return gb[0] + np.array(lags) / rate - ga[0], np.array(rs)


def estimate_offset(t_a, v_a, t_b, v_b, rate=SYNC_RATE_HZ, min_overlap=SYNC_MIN_OVERLAP) -> dict:
    """
    波形 a（動画）を b（IMU）の上で滑らせ、相関がいちばん高いずれを返す。
      sync_offset_s : b の時刻 = a の時刻 + これ
      sync_r        : そのずれでの相関係数
      sync_margin   : 1 秒以上離れたずれでの最大の相関との差（小さいと 1 レップずれの恐れ）
    """
    shifts, rs = offset_curve(t_a, v_a, t_b, v_b, rate, min_overlap)
    if shifts is None:
        return {}
    i = int(np.argmax(rs))
    far = np.abs(shifts - shifts[i]) > 1.0 + 0.5 / rate   # 1 秒以上離れたずれ（刻みの丸めの分だけ余裕）
    second = float(np.max(rs[far])) if far.any() else -1.0
    return {"sync_offset_s": round(float(shifts[i]), 3),
            "sync_r": round(float(rs[i]), 3),
            "sync_margin": round(float(rs[i] - second), 3)}


def sync_video_imu(kp_df, width, height, fps, imu_df, t_range=None) -> dict:
    """
    動画と IMU のずれ（IMU の時刻 = 動画の時刻 + sync_offset_s）と、その確からしさ。
    t_range: 動画のうち使う区間 [s]（セットの区間。切っていない動画の歩き出し・ラックインを入れない）
    """
    if kp_df is None or len(kp_df) < 10 or not width or not height or imu_df is None or len(imu_df) < 20:
        return {}
    fs_v = _pose_fs(kp_df, fps)
    t_v, v_v = _shoulder_up_velocity(kp_df, width, height, fs_v)
    if t_v is None:
        return {}
    if t_range is not None and None not in t_range:
        sel = (t_v >= t_range[0]) & (t_v <= t_range[1])
        if sel.sum() >= 10:
            t_v, v_v = t_v[sel], v_v[sel]
    imu_df = imu_on_device_clock(imu_df)
    t_i = imu_df["timestamp_ms"].to_numpy() / 1000.0
    dt = float(np.median(np.diff(t_i)))
    _, _, _, _, v_hp, _ = imu_vertical_velocity(imu_df, 1.0 / dt if dt > 0 else 100.0, dt)
    return estimate_offset(t_v, v_v, t_i, v_hp)


def reps_from_video(v_hp, t, windows, fs):
    """
    動画のレップ区間（IMU の時刻に直した (始まり, 底, 終わり) [s]）から IMU のレップを取る。
    戻り値: (select_reps と同じ [(下降の始まり, 下降のピーク, 上昇のピーク), ...],
             レップごとの「動画のレップの終わり」の位置（ロックアウトをこれより大きく前にしない: solve_lockout）,
             レップごとの「動画のレップの終わりの RISE_POST_S 秒後」の位置 = 上昇の続きを探す範囲の終わり)。
    IMU の記録からはみ出すレップ（送信が途中で止まったなど）は入れない。
    """
    n, pad = len(t), max(1, int(SYNC_PAD_S * fs))
    out, tes, ends = [], [], []
    for ts, tb, te in windows:
        i_s, i_b, i_e = (int(np.searchsorted(t, x)) for x in (ts, tb, te))
        if i_s <= 0 or i_e >= n - 1:
            continue
        lo, mid, hi = max(0, i_s - pad), min(n - 1, i_b + pad), min(n - 1, i_e + pad)
        dmin = lo + int(np.argmin(v_hp[lo:mid + 1]))
        pk = dmin + int(np.argmax(v_hp[dmin:hi + 1]))
        ds = dmin
        while ds > lo and v_hp[ds - 1] < -0.03:
            ds -= 1
        out.append((ds, dmin, pk))
        tes.append(i_e)
        ends.append(min(n - 1, int(np.searchsorted(t, te + RISE_POST_S))))
    return out, tes, ends


# ===========================================================================
# 骨格: 前処理
# ===========================================================================
POSE_POINTS = ["left_shoulder", "right_shoulder", "left_hip", "right_hip",
               "left_knee", "right_knee", "left_ankle", "right_ankle"]
POSE_FILL_MAX_GAP_S = 0.3   # これ以下の欠損は直線でつなぐ（_fill_smooth。コマを並べ直すときも、これより空いた所は埋めない）


def _fill_smooth(sig, fs, max_gap_s=POSE_FILL_MAX_GAP_S):
    """
    max_gap_s 秒以下の欠損を直線でつなぎ、ローパスで平滑化する。それより長い欠損と、端の欠損は全部 NaN のまま残す。
    ローパスにかける前だけ、長い欠損も直線で仮につなぐ（平滑化の後で NaN に戻す）。直前の値のままで埋めると、
    欠損の終わりの段差が平滑化で直後のコマに漏れる（10/29 set01 の横切りの直後のコマで 3 px）。
    2026-10-31 修正: 以前は pandas の interpolate(limit=N) を使っていたが、これは「N コマ以下の欠損だけ埋める」ではなく
    「どの欠損も最初の N コマまで埋める」なので、長い欠損の前半が直線で埋まっていた（10/20 set02・10/29 set01 の横切りのコマ）。
    N も int(0.3 × fs) の切り捨てで、29.97 fps では 8 コマ（0.27 秒）だった。今は四捨五入で 9 コマ。
    """
    s = pd.Series(sig, dtype=float)
    line = s.interpolate(limit_direction="both").to_numpy()   # 欠損を全部直線で（端は端の値のまま）
    nan = s.isna().to_numpy()
    n, lim = len(nan), max(1, int(round(max_gap_s * fs)))
    edges = np.diff(np.r_[0, nan.astype(int), 0])
    empty = np.zeros(n, dtype=bool)                          # NaN のまま残すコマ
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if b - a > lim or a == 0 or b == n:
            empty[a:b] = True
    arr = np.where(empty, np.nan, line)
    if (~empty).sum() > max(15, int(fs * 0.5)) and fs > 2.5 * POSE_LPF_HZ:
        sm = lowpass(line, fs, fc=POSE_LPF_HZ)
        sm[empty] = np.nan
        return sm
    return arr


OTHER_JUMP_SW = 0.5        # 1 コマで肩・腰がこれ（肩幅の倍数）より大きく動いたら「瞬間移動」= 別の人に移った境目
OTHER_MOVE_SW_PER_S = 3.0  # 点が見えていなかったコマがあるときに足す、その間に動ける量 [肩幅/秒]（≒ 1.2 m/s）
OTHER_MAX_S = 1.0          # 瞬間移動で区切られたひと続きがこれより短ければ別の人（横切る人は 1 秒以内に通り過ぎる）


def _other_person_frames(kp_df, w, h, fs) -> np.ndarray:
    """
    骨格の追跡が挙上者から別の人（カメラの前を横切った人など）に移ったコマ（True）。2026-10-31 追加。

    pose_extract_yolo.py は「前のコマで選んだ人に最も近い人」を選ぶので、横切った人が挙上者を隠すと
    その人に移る（10/29 set01: 0.47 s、肩が 1 コマで 387 px = 肩幅の 2.8 倍 上へ跳んだ。10/20 set02 も 0.43 s）。
    1. 人は 1 コマ（1/30 s）で肩幅の半分も動けない（実データのふつうの動きは 1 コマで最大 0.13 倍）。
       肩・腰の 4 点のどれかが、前に見えた位置から 肩幅 × (OTHER_JUMP_SW + OTHER_MOVE_SW_PER_S × 見えなかった秒)
       より大きく動いたら「瞬間移動」として、そこで区切る。腰も見るのは、横切った人の肩が見えず腰だけ見える
       ことがあるため（10/20 set02。肩だけだと、戻ってきた本人を同じひと続きとみなした）。
       前の位置は左右の同じ部位（左肩と右肩など）の近い方と比べる。左右のラベルの取り違えは同じ人なので
       瞬間移動にしない（10/29 set04 に 1 コマの取り違えが 2 回。肩の高さはほぼ変わらない）。
    2. 区切られたひと続きのうち OTHER_MAX_S 秒より短いものを別の人とする（本人は長く続けて写っている）。
       全部が短いとき（検出がずっと不安定など）は何も弾かない。
    肩幅は渡したコマ全体の中央値（ほとんどのコマは本人なので、本人の肩幅になる）。
    4 点とも見えないコマは、直前のひと続きに含める（別の人の区間の中なら、その人の足首なども使わない）。
    「最初に見えた人を本人」とはしないので、背景の人から始まる切っていない動画でも本人を弾かない。
    動画全体で判定すること（セットの区間で切ると、区間の端の本人の続きが短く見えて弾かれうる）。
    """
    pt = {}
    for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
        x = kp_df[f"{k}_x"].to_numpy(dtype=float) * w
        y = kp_df[f"{k}_y"].to_numpy(dtype=float) * h
        bad = ~(kp_df[f"{k}_conf"].to_numpy(dtype=float) >= POSE_CONF_MIN)
        x[bad] = np.nan
        y[bad] = np.nan
        pt[k] = (x, y)
    n = len(kp_df)
    out = np.zeros(n, dtype=bool)
    unit = _nanstat(np.median, np.hypot(pt["left_shoulder"][0] - pt["right_shoulder"][0],
                                        pt["left_shoulder"][1] - pt["right_shoulder"][1]))
    if np.isnan(unit) or unit <= 0:
        return out
    # 1. 瞬間移動で区切る: seg[i] = そのコマが入るひと続きの番号
    pair = {k: tuple(f"{s}_{k.split('_', 1)[1]}" for s in ("left", "right")) for k in pt}
    seg = np.zeros(n, dtype=int)
    last, k_seg = {}, 0       # last: 点ごとの、前に見えたコマ (番号, x, y)

    def jumped(i, k, x, y):
        prev = [last[j] for j in pair[k] if j in last]
        return bool(prev) and all(np.hypot(x - px, y - py) / unit
                                  > OTHER_JUMP_SW + OTHER_MOVE_SW_PER_S * (i - f - 1) / fs for f, px, py in prev)

    for i in range(n):
        cur = {k: (pt[k][0][i], pt[k][1][i]) for k in pt if not np.isnan(pt[k][0][i])}
        if any(jumped(i, k, x, y) for k, (x, y) in cur.items()):
            k_seg += 1
        for k, (x, y) in cur.items():
            last[k] = (i, x, y)
        seg[i] = k_seg
    # 2. 短いひと続きを別の人とする
    durations = np.bincount(seg) / fs
    if durations.max() < OTHER_MAX_S:
        return out
    return durations[seg] < OTHER_MAX_S


def _load_points(kp_df, w, h, fs, other=None):
    """
    キーポイントをピクセル座標（縦横比を保った座標）に戻し、平滑化して返す。
    信頼度の低い点と、追跡が別の人に移ったコマ（_other_person_frames）の点は欠損として扱う（つなぎ方は _fill_smooth）。
    other: 動画全体で判定したものを切り出して渡す（None なら kp_df だけで判定）
    """
    if other is None:
        other = _other_person_frames(kp_df, w, h, fs)
    pts = {}
    for name in POSE_POINTS:
        x = kp_df[f"{name}_x"].to_numpy(dtype=float) * w
        y = kp_df[f"{name}_y"].to_numpy(dtype=float) * h
        c = kp_df[f"{name}_conf"].to_numpy(dtype=float)
        bad = ~(c >= POSE_CONF_MIN) | other
        x[bad] = np.nan
        y[bad] = np.nan
        pts[name] = (_fill_smooth(x, fs), _fill_smooth(y, fs))
    return pts


def _tilt_deg(xl, yl, xr, yr):
    """左右2点を結ぶ線の水平からの傾き [deg]（右が下がると正）"""
    return np.degrees(np.arctan2(yr - yl, np.abs(xr - xl)))


# ===========================================================================
# 骨格: レップ分割
# ===========================================================================
SET_PRE_S = 4.0        # 1 回目の底より前に見る長さ [s]。しゃがみ始めを探すのも底からこの範囲まで
SET_POST_S = 5.0       # 最後の底より後に見る長さ [s]。立ち上がりを探すのも底からこの範囲まで
SET_CORE_PRE_S = 1.5   # 体の大きさ・立位の高さ・足元を測る区間: 1 回目の底のこの秒数前から
SET_CORE_POST_S = 2.0  # 〃: 最後の底のこの秒数後まで（レップの間のロックアウトで立位を測る）


def detect_pose_reps(depth, fs, expected_reps=None):
    """
    depth: 立位からの肩の下がり量 [BL]（下が正）
    戻り値: [(start, bottom, end), ...] フレーム番号

    ラックアウトの歩き出しでは肩はほとんど沈まないので、
    沈み込みの大きさ（prominence）でしゃがみ動作だけを拾う。
    申告より多く見つかったときは、時刻順に最初の N 回を残す
    （RPE 10 で潰れたレップ = 最後の余分な沈み込みを外す。2026-10-30 までは沈み込みの大きい順だった）。
    しゃがみ始め・立ち上がりは底の前 SET_PRE_S 秒・後 SET_POST_S 秒の中で探す
    （切っていない動画で、ラックアウト前の待ち時間まで 1 回目に入れないため。2026-10-24 set04 で 27 秒の「1 回目」になった）。
    立位（0）より上は基準にしない（ラックインで前に歩いて肩が高く写っても、ロックアウトで区切る）。
    """
    d = pd.Series(depth).interpolate(limit_direction="both").to_numpy()
    if np.all(np.isnan(d)):
        return []
    peaks, props = find_peaks(d, prominence=0.08, distance=max(1, int(fs * 0.8)))
    if len(peaks) == 0:
        return []
    prom = props["prominences"]
    keep = prom >= max(0.08, 0.5 * float(np.max(prom)))
    peaks, prom = peaks[keep], prom[keep]
    if expected_reps and len(peaks) > expected_reps:
        peaks = peaks[:int(expected_reps)]

    reps = []
    pre, post = int(SET_PRE_S * fs), int(SET_POST_S * fs)
    bounds = [0] + list(peaks) + [len(d) - 1]
    for k, b in enumerate(peaks):
        lo, hi = max(bounds[k], b - pre), min(bounds[k + 2], b + post)
        base_before = max(0.0, float(np.min(d[lo:b + 1])))
        base_after  = max(0.0, float(np.min(d[b:hi + 1])))
        thr_b = base_before + 0.1 * (d[b] - base_before)
        thr_a = base_after  + 0.1 * (d[b] - base_after)
        s = b
        while s > lo and d[s - 1] > thr_b:
            s -= 1
        e = b
        while e < hi and d[e + 1] > thr_a:
            e += 1
        reps.append((int(s), int(b), int(e)))
    return reps


# ===========================================================================
# 骨格特徴量
# ===========================================================================
POSE_MOTION_KEYS = [
    "pose_n_reps_detected",
    "pose_first_rep_mcv_bl", "pose_last_rep_mcv_bl", "pose_mean_rep_mcv_bl",
    "pose_first_rep_peak_v_bl", "pose_mean_rep_peak_v_bl", "pose_velocity_loss_pct",
    "pose_mean_descent_s", "pose_mean_ascent_s", "pose_mean_bottom_pause_s",
    "pose_ascent_time_ratio",
    "pose_mean_depth_bl", "pose_depth_change_bl", "pose_mean_hip_knee_dy_bl",
    "pose_mean_sticking_ratio",
    "pose_first_rep_mcv_mps_est", "pose_mean_rep_peak_v_mps_est",
]
POSE_FRONTAL_KEYS = [
    "pose_min_knee_ankle_ratio", "pose_knee_ankle_ratio_change",
    "pose_max_lateral_shift_bl", "pose_lateral_shift_change_bl",
    "pose_max_shoulder_tilt_deg", "pose_shoulder_tilt_change_deg",
    "pose_max_hip_tilt_deg", "pose_max_trunk_side_lean_deg",
]
# レップの中で肩（速度の元）が続けて取れなかった最長の時間 [s] と、そのレップ（1 始まり。欠けが無ければ None）。
# 品質の確認用で、学習には使わない（2026-11-28 追加）
POSE_GAP_KEYS = ["pose_max_gap_in_rep_s", "pose_max_gap_rep"]


def _pose_empty(reason, n_frames=0):
    d = {"pose_available": False, "pose_n_frames": int(n_frames), "pose_error": reason}
    for k in POSE_MOTION_KEYS + POSE_FRONTAL_KEYS + POSE_GAP_KEYS:
        d[k] = None
    return d


def _longest_nan_run(a) -> int:
    """配列の中で NaN が続く最長のコマ数（NaN が無ければ 0）"""
    nan = np.isnan(np.asarray(a, dtype=float))
    if not nan.any():
        return 0
    edges = np.diff(np.r_[0, nan.astype(int), 0])
    return int((np.where(edges == -1)[0] - np.where(edges == 1)[0]).max())


def _pose_fs(kp_df, fps) -> float:
    """動画のフレームレート（info に無ければ time_s の間隔から）"""
    if fps and fps > 0:
        return float(fps)
    t = kp_df["time_s"].to_numpy() if "time_s" in kp_df else np.array([])
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    return 1.0 / dt if dt > 0 else 30.0


def _set_region(kp_df, width, height, fs, expected_reps=None):
    """
    セットの区間をフレーム番号で返す: (i0, i1, c0, c1)
      [i0, i1) レップの区切りを探す区間: 1 回目の底の SET_PRE_S 秒前 〜 最後の底の SET_POST_S 秒後
      [c0, c1) 体の大きさ・立位の高さ・足元を測る区間: 1 回目の底の SET_CORE_PRE_S 秒前 〜 最後の底の SET_CORE_POST_S 秒後
    切っていない動画（協力者・切り忘れ）で、ラックアウト前・ラックイン後（ラックの近くでカメラに近く、
    大きく写る）を入れないため。底が見つからなければ動画全体。本人の切った動画ではほぼ動画全体になる。
    """
    n = len(kp_df)
    whole = (0, n, 0, n)
    pts = _load_points(kp_df, width, height, fs)
    sh_y = _nanmean([pts["left_shoulder"][1], pts["right_shoulder"][1]])
    an_y = _nanmean([pts["left_ankle"][1], pts["right_ankle"][1]])
    body_len = _nanstat(lambda a: np.percentile(a, 95), an_y - sh_y)
    if np.isnan(body_len) or body_len < 50:
        return whole
    depth = (sh_y - _nanstat(lambda a: np.percentile(a, 5), sh_y)) / body_len
    reps = detect_pose_reps(depth, fs, expected_reps=expected_reps)
    if not reps:
        return whole
    b0, b1 = reps[0][1], reps[-1][1]
    return (max(0, b0 - int(SET_PRE_S * fs)), min(n, b1 + int(SET_POST_S * fs) + 1),
            max(0, b0 - int(SET_CORE_PRE_S * fs)), min(n, b1 + int(SET_CORE_POST_S * fs) + 1))


def compute_pose_features(kp_df: Optional[pd.DataFrame], width=None, height=None, fps=None,
                          view="front", expected_reps=None, height_cm=None) -> dict:
    """
    骨格キーポイント（setNN_yolo_keypoints.csv）から運動特徴を計算する。

    view      : "front"（正面）なら膝の開き・横ブレ・傾きも出す。それ以外は共通の特徴のみ
    height_cm : 身長が分かれば BL/s を m/s に換算した推定値も出す
    まず動画全体でしゃがんだ位置（底）を探してセットの区間を決め、その区間だけで計算する（_set_region）。
    レップの時刻（_pose_reps）は動画の先頭からの秒。
    """
    if kp_df is None or len(kp_df) == 0:
        return _pose_empty("no keypoints")
    n = len(kp_df)
    if not width or not height:
        return _pose_empty("video size unknown", n)
    fs = _pose_fs(kp_df, fps)
    i0, i1, c0, c1 = _set_region(kp_df, width, height, fs, expected_reps)
    other = _other_person_frames(kp_df, width, height, fs)
    out = _pose_core(kp_df.iloc[i0:i1].reset_index(drop=True), width, height, fs, view=view,
                     expected_reps=expected_reps, height_cm=height_cm, t0=i0 / fs, core=(c0 - i0, c1 - i0),
                     other=other[i0:i1])
    out["pose_n_frames"] = int(n)
    out["pose_set_start_s"] = _r(i0 / fs, 3)
    out["pose_set_end_s"] = _r(i1 / fs, 3)
    return out


def _pose_core(kp_df: pd.DataFrame, width, height, fs, view="front", expected_reps=None,
               height_cm=None, t0=0.0, core=None, other=None) -> dict:
    """
    compute_pose_features の本体。kp_df はセットの区間だけ、t0 はその始まりの動画上の時刻 [s]、
    core は体の大きさ・立位の高さ・足元を測る区間（kp_df の中のフレーム番号 (始まり, 終わり)）、
    other は追跡が別の人に移ったコマ（動画全体で判定したものの、この区間の分）
    """
    n = len(kp_df)

    # 品質（足元の確認はセットの芯の区間だけ。ラックの近くで大きく写る時間を入れない）
    cs = slice(*core) if core else slice(None)
    # 追跡が別の人に移ったコマ。足元の確認にも入れない（横切った人の足首が画面の下端にあり、
    # 10/20 set02 が「足元切れ」と誤判定されていた: 99 % 点 0.974、除くと 0.753。2026-10-31）
    if other is None:
        other = _other_person_frames(kp_df, width, height, fs)
    valid = kp_df["left_hip_x"].notna().to_numpy()
    conf = np.vstack([kp_df[f"{p}_conf"].to_numpy(dtype=float) for p in POSE_POINTS])
    vis = conf.mean(axis=0)[valid]
    quality = {
        "pose_available":           True,
        "pose_n_frames":            int(n),
        "pose_nan_ratio":           _r(1.0 - valid.mean()),
        "pose_key_visibility_mean": _r(vis.mean() if len(vis) else np.nan),
        "pose_key_visibility_min":  _r(vis.min() if len(vis) else np.nan),
        # 追跡が別の人に移って使わなかったコマ数（セットの区間の中。要確認）
        "pose_other_person_frames": int(other.sum()),
        # 全身が画面に収まっているか（足首・頭が画面端で切れていない）
        "pose_ankle_y_max_norm":    _r(np.nanpercentile(
            kp_df[["left_ankle_y", "right_ankle_y"]].to_numpy(dtype=float)[cs][~other[cs]], 99)
            if (valid[cs] & ~other[cs]).any() else np.nan),
    }

    pts = _load_points(kp_df, width, height, fs, other)
    lsx, lsy = pts["left_shoulder"];  rsx, rsy = pts["right_shoulder"]
    lhx, lhy = pts["left_hip"];       rhx, rhy = pts["right_hip"]
    lkx, lky = pts["left_knee"];      rkx, rky = pts["right_knee"]
    lax, lay = pts["left_ankle"];     rax, ray = pts["right_ankle"]

    sh_x, sh_y = _nanmean([lsx, rsx]), _nanmean([lsy, rsy])
    hip_x, hip_y = _nanmean([lhx, rhx]), _nanmean([lhy, rhy])
    kn_y = _nanmean([lky, rky])
    an_x, an_y = _nanmean([lax, rax]), _nanmean([lay, ray])

    # 体の大きさ: 立位の肩〜足首の高さ（ピクセル）= 1 BL（セットの芯の区間で測る）
    body_len = _nanstat(lambda a: np.percentile(a, 95), (an_y - sh_y)[cs])
    quality["pose_body_len_px"] = _r(body_len, 1)
    # 肩幅 / 体の高さ: 正面なら 0.2 以上、真横なら 0.1 未満になる（撮影方向の確認用）
    quality["pose_shoulder_width_bl"] = _r(_nanstat(np.median, np.abs(lsx - rsx)[cs]) / body_len
                                           if body_len and not np.isnan(body_len) else np.nan, 3)
    if np.isnan(body_len) or body_len < 50:
        d = _pose_empty("body too small or not detected", n)
        d.update(quality)
        d["pose_available"] = False
        return d

    # 肩の沈み込み（≒バーの鉛直位置）と上向き速度（立位の高さもセットの芯の区間で測る）
    stand_y = _nanstat(lambda a: np.percentile(a, 5), sh_y[cs])
    depth = (sh_y - stand_y) / body_len                 # [BL] 下が正
    v_up = -np.gradient(depth) * fs                     # [BL/s] 上が正

    reps_idx = detect_pose_reps(depth, fs, expected_reps=expected_reps)

    # 正面用の時系列
    frontal = (view == "front")
    knee_ankle = np.abs(lkx - rkx) / np.abs(lax - rax)  # 膝の開き / 足首の開き（小さいほど膝が内側）
    lateral = (hip_x - an_x) / body_len                 # 腰の横位置（足首中点基準）
    sh_tilt = _tilt_deg(lsx, lsy, rsx, rsy)
    hip_tilt = _tilt_deg(lhx, lhy, rhx, rhy)
    trunk_side = np.degrees(np.arctan2(sh_x - hip_x, hip_y - sh_y))

    def rel_absmax(sig, s, e):
        """レップ開始時点を基準にした変化量の絶対値の最大（カメラの傾きを打ち消す）"""
        seg = sig[s:e + 1]
        ref = _nanstat(np.median, sig[s:min(e, s + max(2, int(0.2 * fs))) + 1])
        return _nanstat(np.max, np.abs(seg - ref))

    reps = []
    for s, b, e in reps_idx:
        seg_v = v_up[b:e + 1]
        exc = depth[b] - _nanstat(np.min, depth[s:b + 1])
        # ボトムでの停止時間: 沈み込みが最深の 95% 以上の区間
        thr = depth[b] - 0.05 * exc
        l, r = b, b
        while l > s and depth[l - 1] >= thr:
            l -= 1
        while r < e and depth[r + 1] >= thr:
            r += 1
        # スティッキングポイント: 上昇中に速度が一度落ち込む度合い（最小/最大）
        sv = np.nan_to_num(seg_v, nan=0.0)
        vp, _ = find_peaks(sv, prominence=0.03)
        sticking = (float(np.min(sv[vp[0]:vp[-1] + 1]) / np.max(sv))
                    if len(vp) >= 2 and np.max(sv) > 0 else 1.0)
        rep = {
            "start_t_s": t0 + s / fs, "bottom_t_s": t0 + b / fs, "end_t_s": t0 + e / fs,
            "descent_s": (b - s) / fs, "ascent_s": (e - b) / fs, "pause_s": (r - l) / fs,
            "mcv_bl": _nanstat(np.mean, seg_v), "peak_v_bl": _nanstat(np.max, seg_v),
            "depth_bl": float(depth[b]),
            "hip_knee_dy_bl": float((hip_y[b] - kn_y[b]) / body_len),   # 正: 腰が膝より下
            "sticking_ratio": sticking,
            # 肩が続けて取れなかった最長の時間 [s]（0.3 秒以下の欠けは _fill_smooth でつないであるので、
            # 残っているのはそれより長い欠け）。その間のコマは速度・深さの計算に入っていない
            "gap_s": _longest_nan_run(depth[s:e + 1]) / fs,
        }
        if frontal:
            rep.update({
                "knee_ankle_min": _nanstat(np.min, knee_ankle[b:e + 1]),
                "lateral_shift_bl": rel_absmax(lateral, s, e),
                "shoulder_tilt_deg": rel_absmax(sh_tilt, s, e),
                "hip_tilt_deg": rel_absmax(hip_tilt, s, e),
                "trunk_side_lean_deg": rel_absmax(trunk_side, s, e),
            })
        reps.append(rep)

    nr = len(reps)

    def col(k):
        return np.array([r.get(k, np.nan) for r in reps], dtype=float)

    def first(k):
        return col(k)[0] if nr else np.nan

    def last(k):
        return col(k)[-1] if nr else np.nan

    def mean(k):
        return _nanstat(np.mean, col(k)) if nr else np.nan

    def change(k):
        return last(k) - first(k) if nr >= 2 else np.nan

    m_per_bl = SHOULDER_ANKLE_RATIO * float(height_cm) / 100.0 if height_cm else np.nan
    vl = ((first("mcv_bl") - last("mcv_bl")) / first("mcv_bl") * 100.0
          if nr >= 2 and first("mcv_bl") > 0.01 else np.nan)

    feat = {
        "pose_n_reps_detected":        nr,
        "pose_first_rep_mcv_bl":       _r(first("mcv_bl")),
        "pose_last_rep_mcv_bl":        _r(last("mcv_bl")),
        "pose_mean_rep_mcv_bl":        _r(mean("mcv_bl")),
        "pose_first_rep_peak_v_bl":    _r(first("peak_v_bl")),
        "pose_mean_rep_peak_v_bl":     _r(mean("peak_v_bl")),
        "pose_velocity_loss_pct":      _r(vl, 2),
        "pose_mean_descent_s":         _r(mean("descent_s"), 3),
        "pose_mean_ascent_s":          _r(mean("ascent_s"), 3),
        "pose_mean_bottom_pause_s":    _r(mean("pause_s"), 3),
        "pose_ascent_time_ratio":      _r(last("ascent_s") / first("ascent_s")
                                          if nr >= 2 and first("ascent_s") > 0 else np.nan, 3),
        "pose_mean_depth_bl":          _r(mean("depth_bl")),
        "pose_depth_change_bl":        _r(change("depth_bl")),
        "pose_mean_hip_knee_dy_bl":    _r(mean("hip_knee_dy_bl")),
        "pose_mean_sticking_ratio":    _r(mean("sticking_ratio"), 3),
        "pose_first_rep_mcv_mps_est":  _r(first("mcv_bl") * m_per_bl),
        "pose_mean_rep_peak_v_mps_est": _r(mean("peak_v_bl") * m_per_bl),
    }
    if frontal:
        feat.update({
            "pose_min_knee_ankle_ratio":     _r(_nanstat(np.min, col("knee_ankle_min")) if nr else np.nan),
            "pose_knee_ankle_ratio_change":  _r(change("knee_ankle_min")),
            "pose_max_lateral_shift_bl":     _r(_nanstat(np.max, col("lateral_shift_bl")) if nr else np.nan),
            "pose_lateral_shift_change_bl":  _r(change("lateral_shift_bl")),
            "pose_max_shoulder_tilt_deg":    _r(_nanstat(np.max, col("shoulder_tilt_deg")) if nr else np.nan, 2),
            "pose_shoulder_tilt_change_deg": _r(change("shoulder_tilt_deg"), 2),
            "pose_max_hip_tilt_deg":         _r(_nanstat(np.max, col("hip_tilt_deg")) if nr else np.nan, 2),
            "pose_max_trunk_side_lean_deg":  _r(_nanstat(np.max, col("trunk_side_lean_deg")) if nr else np.nan, 2),
        })
    else:
        feat.update({k: None for k in POSE_FRONTAL_KEYS})

    # レップの中の長い欠け（品質の確認用。2026-11-28）
    gaps = col("gap_s")
    feat["pose_max_gap_in_rep_s"] = _r(float(np.max(gaps)) if nr else np.nan, 3)
    feat["pose_max_gap_rep"] = int(np.argmax(gaps)) + 1 if nr and np.max(gaps) > 0 else None

    feat["_pose_reps"] = [{k: _r(val, 4) for k, val in r.items()} for r in reps]
    return {**quality, **feat}


# ===========================================================================
# 補助: meta / 被験者情報 / 動画サイズ
# ===========================================================================
def find_set_meta(meta: dict, set_no: int) -> dict:
    for s in meta.get("sets", []):
        if int(s.get("set_no", -1)) == int(set_no):
            return s
    return {}


def load_subject_profile(subject_id: Optional[str]) -> dict:
    """data/subjects.json から被験者のプロフィール（身長・1RM など）を読む"""
    if not subject_id or not SUBJECTS_JSON.exists():
        return {}
    try:
        subs = json.loads(SUBJECTS_JSON.read_text(encoding="utf-8")).get("subjects", {})
        return subs.get(subject_id, {}).get("profile", {}) or {}
    except Exception:
        return {}


def load_video_info(kp_csv: Optional[Path], video: Optional[Path]):
    """(width, height, fps)。pose_extract_yolo.py の info JSON → 無ければ動画から読む"""
    if kp_csv is not None:
        info = kp_csv.with_name(kp_csv.name.replace("_yolo_keypoints.csv", "_yolo_info.json"))
        if info.exists():
            d = json.loads(info.read_text(encoding="utf-8"))
            return d.get("width"), d.get("height"), d.get("fps")
    if video is not None and video.exists():
        import cv2
        cap = cv2.VideoCapture(str(video))
        w, h, fps = cap.get(3), cap.get(4), cap.get(5)
        cap.release()
        if w and h:
            return int(w), int(h), float(fps) if fps else None
    return None, None, None


# ===========================================================================
# コマの間隔が一定でない動画（Android に多い。CLAUDE.md §7 の 15）。2026-11-28 追加
#   骨格の計算は「コマ番号 ÷ フレームレート」を時刻にしている（コマの間隔が一定の前提）。間隔が一定でない動画では
#   OpenCV のフレームレートは平均になり、その前提だと速く撮れた所の速度は遅く、遅く撮れた所は速く出る。
#   pose_extract_yolo.py は各コマの再生時刻（pts_s）も CSV に書く（古い CSV には --add-frame-times で足せる）。
# ===========================================================================
FRAME_DT_TOL = 0.1               # コマの間隔が中央値から 1 割以上ずれたら「ずれた間隔」
FRAME_IRREGULAR_MAX_PCT = 1.0    # ずれた間隔が 2 か所以上あり、全体のこの割合 [%] を超えたら並べ直す
FRAME_JUMP_MAX = 2.5             # 中央値のこの倍より長い間隔（2 コマ以上続けて抜けた）が 1 か所でもあれば並べ直す
# 今の iPhone → LINE の動画 36 本（2026-11-28 に確認）は、ずれた間隔が 1 本に 0〜1 か所（31 本は最初の間隔）、
# 長さは中央値の最大 2.0 倍、ずれた間隔の割合は最大 0.69 % で、どれも並べ直さない（特徴量は前と同じ）


def read_frame_times(video) -> np.ndarray:
    """動画の各コマの再生時刻 [s]。OpenCV の CAP_PROP_POS_MSEC（grab / read した直後は、今のコマの時刻。
    OpenCV 4.13 で、ffprobe の時刻と 0.01 ms 以内で一致することを確かめた。2026-11-28）"""
    import cv2
    cap = cv2.VideoCapture(str(video))
    ts = []
    while cap.grab():
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    return np.array(ts, dtype=float)


def regularize_frame_times(kp_df, fps):
    """
    骨格の CSV にコマの再生時刻（pts_s）があれば、コマの間隔を調べ、一定でなければ等間隔のコマに並べ直す。
      並べ直すのは: 中央値から 1 割以上ずれた間隔が 2 か所以上あり全体の 1 % を超える、
                    または中央値の 2.5 倍より長い間隔がある（2 コマ以上続けて抜けた。抜けた分の時間が縮むのを防ぐ）とき。
      並べ直し方: 中央値の間隔で等間隔に時刻を取り、前後のコマから直線で座標・信頼度を出す。
                  元のコマの間が 0.3 秒（_fill_smooth でつなぐ長さ）より空いている所は欠損のまま残す（欠けとして知らせる）。
    それ以外（間隔がほぼ一定・pts_s の無い古い CSV）は何も変えない（kp_df と fps をそのまま返す）。
    戻り値: (kp_df, fps, info)。info は特徴量に残す 3 つ:
      pose_frame_irregular_pct  ずれた間隔の割合 [%]（時刻が戻った・同じ時刻のコマも数える）
      pose_frame_max_interval_s いちばん長い間隔 [s]
      pose_frame_resampled      並べ直したか（pts_s が無ければ 3 つとも None）
    """
    info = {"pose_frame_irregular_pct": None, "pose_frame_max_interval_s": None, "pose_frame_resampled": None}
    if kp_df is None or "pts_s" not in kp_df.columns:
        return kp_df, fps, info
    pts_all = pd.to_numeric(kp_df["pts_s"], errors="coerce").to_numpy(dtype=float)
    # 時刻が読めないコマと、それまでのコマより進んでいないコマ（時刻が戻った・重複）は使わない
    filled = np.where(np.isnan(pts_all), -np.inf, pts_all)
    use = ~np.isnan(pts_all) & (pts_all > np.maximum.accumulate(np.r_[-np.inf, filled[:-1]]))
    if use.sum() < 3:
        return kp_df, fps, info
    pts = pts_all[use]
    dt = np.diff(pts)
    med = float(np.median(dt))
    n_bad = int(np.sum(np.abs(dt - med) > FRAME_DT_TOL * med)) + int((~use).sum())
    pct = 100.0 * n_bad / max(len(kp_df) - 1, 1)
    info["pose_frame_irregular_pct"] = _r(pct, 3)
    info["pose_frame_max_interval_s"] = _r(float(dt.max()), 4)
    if not (dt.max() > FRAME_JUMP_MAX * med or (n_bad >= 2 and pct > FRAME_IRREGULAR_MAX_PCT)):
        info["pose_frame_resampled"] = False
        return kp_df, fps, info

    d = kp_df[use].reset_index(drop=True)
    fs = 1.0 / med
    rel = pts - pts[0]
    tg = np.arange(int(np.floor(rel[-1] * fs + 1e-6)) + 1) / fs        # 等間隔の時刻（最初のコマが 0）
    i = np.clip(np.searchsorted(rel, tg, side="right") - 1, 0, len(rel) - 2)
    span = rel[i + 1] - rel[i]
    w = np.clip((tg - rel[i]) / span, 0.0, 1.0)
    at_a, at_b = w <= 1e-6, w >= 1 - 1e-6                               # 元のコマとちょうど同じ時刻
    hole = (span > POSE_FILL_MAX_GAP_S) & ~at_a & ~at_b
    out = {"frame": np.arange(len(tg)), "time_s": np.round(tg, 4), "pts_s": np.round(pts[0] + tg, 5)}
    for c in d.columns:
        if c in out:
            continue
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
        a, b = v[i], v[i + 1]
        val = np.where(at_a, a, np.where(at_b, b, a + (b - a) * w))
        val[hole] = np.nan
        out[c] = val
    info["pose_frame_resampled"] = True
    return pd.DataFrame(out), fs, info


def read_pose(kp_csv, video=None):
    """
    骨格の CSV（pose_extract_yolo.py の出力）と動画の大きさ・フレームレートを読む: (kp_df, width, height, fps, frames)。
    コマの間隔が一定でない動画は、並べ直した kp_df とそのフレームレートを返す（regularize_frame_times。frames はその info）。
    特徴量（extract_one_trial）・正面の比較（compare_video_imu.py）・時刻合わせの確認図（plot_sync.py）で同じ読み方にする。
    """
    kp_csv = Path(kp_csv) if kp_csv is not None else None
    kp_df = None
    if kp_csv is not None and kp_csv.exists():
        try:
            kp_df = pd.read_csv(kp_csv)
        except Exception:
            kp_df = None
    w, h, fps = load_video_info(kp_csv, video)
    kp_df, fps, frames = regularize_frame_times(kp_df, fps)
    return kp_df, w, h, fps, frames


# ===========================================================================
# 1試技ぶんの特徴量を計算
# ===========================================================================
def extract_one_trial(imu_csv: Optional[Path], kp_csv: Optional[Path],
                      meta_json: Path, set_no: int, video: Optional[Path] = None) -> dict:
    with open(meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    set_meta = find_set_meta(meta, set_no)
    profile = load_subject_profile(meta.get("subject_id"))

    expected_reps = set_meta.get("reps_completed") or set_meta.get("reps_planned")
    try:
        expected_reps = int(expected_reps) if expected_reps else None
    except (TypeError, ValueError):
        expected_reps = None

    # 骨格（あれば）を先に計算する（IMU のレップを動画のレップ区間で取るため）
    view = set_meta.get("camera_view") or meta.get("camera_view") or "front"
    # コマの間隔が一定でない動画は、ここで並べ直す（時刻合わせ・IMU のレップ区間もこの時刻で）
    kp_df, w, h, fps, frames = read_pose(kp_csv, video)
    pose_feat = compute_pose_features(kp_df, w, h, fps, view=view,
                                      expected_reps=expected_reps,
                                      height_cm=profile.get("height_cm"))
    pose_feat.update(frames)

    # IMU（あれば）: 動画の回数が申告どおりで、時刻が合えば、動画のレップ区間で IMU のレップを取る
    imu_feat = {}
    if imu_csv is not None and imu_csv.exists():
        # 解析に使う校正（data/_calib。あれば）を当てはめてから、時刻合わせ・速度の計算に渡す
        imu_df, calib = read_imu(imu_csv, data_root_of(meta_json))
        sync, windows = {}, None
        pose_reps = pose_feat.get("_pose_reps") or []
        if pose_feat.get("pose_available") and pose_reps and (not expected_reps or len(pose_reps) == expected_reps):
            sync = sync_video_imu(kp_df, w, h, fps, imu_df,
                                  t_range=(pose_feat.get("pose_set_start_s"), pose_feat.get("pose_set_end_s")))
            if (sync.get("sync_r") or 0) >= SYNC_R_MIN and (sync.get("sync_margin") or 0) >= SYNC_MARGIN_MIN:
                off = sync["sync_offset_s"]
                windows = [(r["start_t_s"] + off, r["bottom_t_s"] + off, r["end_t_s"] + off) for r in pose_reps]
        imu_feat = compute_imu_features(imu_df, expected_reps=expected_reps, rep_windows=windows)
        imu_feat.update(sync)
        # 校正を当てはめたか（当てはめると imu_gravity_ref_g は 1.00 g 前後、当てはめないと 1.04〜1.05 g）と、使った値
        imu_feat["imu_calibrated"] = calib is not None
        imu_feat["_imu_calibration"] = ({k: calib[k] for k in ("offset_g", "sensitivity", "sources")}
                                        if calib else None)

    weight = set_meta.get("weight_kg")
    one_rm = profile.get("squat_1rm_kg")
    pct_1rm = (float(weight) / float(one_rm) * 100.0) if weight and one_rm else None

    meta_feat = {
        "subject_id":      meta.get("subject_id"),
        "session_id":      meta.get("session_id"),
        "date":            meta.get("date"),
        "set_no":          int(set_no),
        "modality":        "imu+video" if imu_feat else "video",
        "camera_view":     view,
        "exercise":        set_meta.get("exercise", meta.get("exercise")),
        "weight_kg":       weight,
        "pct_1rm":         _r(pct_1rm, 2),
        "reps_planned":    set_meta.get("reps_planned"),
        "reps_completed":  set_meta.get("reps_completed"),
        "rpe":             set_meta.get("rpe"),
        "rest_before_sec": set_meta.get("rest_before_sec"),
        "set_notes":       set_meta.get("notes"),
    }
    return {**meta_feat, **imu_feat, **pose_feat}


# ===========================================================================
# data/ 配下を走査して全試技を抽出
# ===========================================================================
def find_pose_keypoints(pose_dir: Path, vid_name: Optional[str], set_no: int) -> Optional[Path]:
    """pose/ から setNN に対応する YOLO の keypoints CSV を探す"""
    if not pose_dir.is_dir():
        return None
    stems = []
    if vid_name:
        stems.append(Path(vid_name).stem)
    stems.append(f"set{int(set_no):02d}")
    for stem in stems:
        cand = pose_dir / f"{stem}_yolo_keypoints.csv"
        if cand.exists():
            return cand
    return None


def find_trials(filter_subject: Optional[str] = None):
    """戻り値: [(imu_csv or None, kp_csv or None, video or None, meta_json, set_no, out_json), ...]"""
    results = []
    if not DATA_ROOT.exists():
        return results
    for meta_json in sorted(DATA_ROOT.rglob("meta.json")):
        parts = meta_json.relative_to(DATA_ROOT).parts
        if len(parts) != 3 or parts[0].startswith("_"):
            continue
        subj, sess = parts[0], parts[1]
        if filter_subject and subj != filter_subject:
            continue
        try:
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        sess_dir = DATA_ROOT / subj / sess
        for s in meta.get("sets", []):
            set_no = s.get("set_no")
            if set_no is None:
                continue
            csv_name = s.get("csv_filename")
            vid_name = s.get("video_filename")
            imu_csv = sess_dir / "imu" / csv_name if csv_name else None
            video = sess_dir / "videos" / vid_name if vid_name else None
            kp_csv = find_pose_keypoints(sess_dir / "pose", vid_name, set_no)
            out_json = sess_dir / "features" / f"set{int(set_no):02d}_features.json"
            results.append((imu_csv, kp_csv, video, meta_json, int(set_no), out_json))
    return results


# ===========================================================================
# メイン
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="1試技ごとの特徴量を抽出する")
    ap.add_argument("--imu", type=str, default=None, help="単一試技: IMU CSV")
    ap.add_argument("--pose", type=str, default=None, help="単一試技: setNN_yolo_keypoints.csv")
    ap.add_argument("--meta", type=str, default=None, help="単一試技: meta.json")
    ap.add_argument("--set_no", type=int, default=None, help="単一試技: セット番号")
    ap.add_argument("--subject", type=str, default=None, help="例: S001")
    ap.add_argument("--force", action="store_true", help="既存の JSON も作り直す")
    args = ap.parse_args()

    # 単一試技モード
    if args.meta:
        if args.set_no is None:
            sys.exit("[ERROR] --meta のときは --set_no が必要")
        imu_csv = Path(args.imu).resolve() if args.imu else None
        kp_csv = Path(args.pose).resolve() if args.pose else None
        feat = extract_one_trial(imu_csv, kp_csv, Path(args.meta).resolve(), args.set_no)
        print(json.dumps(feat, indent=2, ensure_ascii=False))
        return

    # バッチモード
    print(f"[BATCH] scanning {DATA_ROOT}")
    trials = find_trials(filter_subject=args.subject)
    if not trials:
        print("[INFO] 試技が見つかりません")
        print(f"  想定: {DATA_ROOT}/<被験者>/<セッション>/meta.json")
        return

    pending, skipped = [], 0
    for tr in trials:
        imu_csv, kp_csv, video, meta_json, set_no, out_json = tr
        if (not args.force) and out_json.exists():
            skipped += 1
            continue
        has_imu = imu_csv is not None and imu_csv.exists()
        if not has_imu and kp_csv is None:
            print(f"  [SKIP] IMU も骨格もありません: {meta_json.parent.name} set{set_no:02d}"
                  f"（先に pose_extract_yolo.py を実行）")
            continue
        pending.append(tr)

    print(f"[INFO] 処理対象: {len(pending)} 試技 (処理済みでスキップ: {skipped})")
    for imu_csv, kp_csv, video, meta_json, set_no, out_json in pending:
        rel = out_json.parent.parent.relative_to(DATA_ROOT)
        print(f"\n[RUN] {rel} set{set_no:02d}")
        try:
            feat = extract_one_trial(imu_csv, kp_csv, meta_json, set_no, video=video)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(feat, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  RPE={feat.get('rpe')}  重量={feat.get('weight_kg')}  "
                  f"レップ(IMU/骨格/申告)={feat.get('imu_n_reps_detected', '-')}/"
                  f"{feat.get('pose_n_reps_detected', '-')}/{feat.get('reps_completed')}  "
                  f"MCV(IMU)={feat.get('imu_first_rep_mcv_mps', '-')}  "
                  f"MCV(骨格,BL/s)={feat.get('pose_first_rep_mcv_bl', '-')}")
        except Exception as e:
            print(f"  [ERROR] {e}")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
