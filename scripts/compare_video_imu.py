# -*- coding: utf-8 -*-
"""
=============================================================================
 動画（肩の上下動）と IMU（バー）のレップ単位の一致度（RQ2: 動画のバー速度の妥当性）

 時刻合わせ（extract_features.sync_video_imu）が合ったセットで、動画のレップ i と IMU のレップ i を
 同じ時間軸に置き、両方の速度の波形に「同じ定義」を当てて比べる。
   上昇区間 : 底のあとで速度が初めてピークの 5 %（最低 0.02 m/s）を超えた所から、ピークのあとでそれを
              下回る直前まで（extract_features.concentric_phase と同じ。上がる途中で速度が落ちても底から数える。2026-11-12）。
              バーがいちばん高い所の 9 割に届く前に速度が落ちたときは、そこで終わりにしない（extract_features.rise_end。2026-11-16）
   MCV      : 上昇区間の平均速度 [m/s]
   ピーク   : 上昇区間の最大速度 [m/s]
   上昇の変位: 上昇区間の終わりの位置 − 始まりの位置 [cm]（MCV ≒ 上昇の変位 / 上昇時間）
   深さ     : しゃがみ始めの直前 0.3 s の位置の中央値 − 底（区間の 1 パーセンタイル）[cm]
              （1 フレームのキーポイントの跳びに引きずられないよう、最大・最小は使わない）
 動画の速度・位置は 肩の上下 [px] → m（身長 × 0.779 = 立位の肩〜足首、を体の大きさ BL [px] で割った倍率）。
 IMU は extract_features と同じ速度（レップごとにロックアウトで速度 0・変位 0 に補正）を使い、位置はその積分。
 加速度センサの校正（data/_calib/calibration_BAR.json。calibrate_imu.py --apply）があれば、特徴量と同じく当てはめる。
 特徴量 JSON の値（_imu_reps / _pose_reps）は区間の決め方が両者で少し違うので、比較には使わず参考列として残す。

 対象: features_all.csv のうち、imu_rep_source = video（時刻合わせが合った）で、
       quality_checks.exclusion_reasons で IMU・動画のどちらも学習から外れていないセット

 出力（outputs/）:
   rep_compare_video_imu.csv          1 行 = 1 レップ（IMU と動画の値、差）
   rep_compare_video_imu_summary.csv  指標ごとの n・平均・差（バイアス）・SD・95 % 一致限界・r・倍率、
                                      繰り返し測定の一致限界（n_sets・sd_within・sd_between・sd_rm・loa_low_rm・loa_high_rm）、
                                      ずれの平均と倍率の 95 % 信頼区間（bias_ci_low/high・ratio_ci_low/high。セットを単位にした
                                      ブートストラップ 5000 回・乱数の種 0。分析計画 §6・§12 の 2。2026-12-04）
   rep_compare_video_imu_imuonly*.csv IMU だけでレップを区切ったときの比較（2026-12-04）。上の比較は動画のレップの区間を IMU にも
                                      当てるので、区切りを共有する分だけ一致が良く出ている可能性がある。ここでは IMU の速度と
                                      レップの区間を IMU だけで決め（取り込みで IMU だけで数えるときと同じ）、底の時刻が 0.5 秒以内の
                                      レップどうしを組にして比べる。_summary = 指標ごとの一致（上と同じ列）、_sets = セットごとの
                                      レップの数（動画・IMU だけ・組にできた数・申告の回数）
   rep_compare_video_imu_sets.csv     1 行 = 1 セット（MCV の倍率、セット内の差の SD、速度低下の一致）
   fig_bland_altman_video_imu.png     Bland–Altman（上昇時間・MCV・ピーク・上昇の変位・深さ）
   fig_identity_video_imu.png         IMU と動画の散布図（y = x の線つき）
 注意: 1 人・1 セットの中の複数レップは独立ではないので、レップを独立とみなす一致限界（loa_low・loa_high）は
       セットが少ないとやや狭めに出る。同じセットのレップが似ることを考えた一致限界（Bland & Altman 2007 の繰り返し測定の方法。
       *_rm の列、図の点線）も出す（2026-11-28。正面の 35 セットでは、ふつうの計算と小数第 3 位まで同じだった）。どちらも参考値。

 使い方:
   python scripts\\compare_video_imu.py                  # 全被験者
   python scripts\\compare_video_imu.py --subject S001
   python scripts\\compare_video_imu.py --to 2027-01-10                                 # 中間審査の締めの日まで
   python scripts\\compare_video_imu.py --subject S001 --from 2026-12-14 --to 2027-01-10 # 確かめに使う日だけ（分析計画 §6・§12 の 3）
   ※ --from / --to（その日を含む）で絞ったときは、出力の名前の後ろに人と日の範囲が付く（例: _S001_20261214-20270110）。
     全部の日の出力を上書きしないため（2026-12-04）

 依存: numpy pandas scipy matplotlib（extract_features.py・quality_checks.py を使う）
=============================================================================
"""

import sys
import json
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import extract_features as ef                      # noqa: E402
from quality_checks import exclusion_reasons       # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]

# プロジェクトルート: scripts/ 配下にあれば親、直下にあれば自分
PROJECT_ROOT = SCRIPT_DIR.parent if (SCRIPT_DIR.parent / "data").is_dir() else SCRIPT_DIR
FEATURES_CSV = PROJECT_ROOT / "outputs" / "features_all.csv"
OUT_DIR = PROJECT_ROOT / "outputs"

ASC_FRAC = 0.05      # 上昇区間のしきい値: ピークの速度のこの割合（extract_features.concentric_phase と同じ）
ASC_MIN = 0.02       # 〃 の下限 [m/s]
STAND_PRE_S = 0.3    # 深さの基準（立位）: レップの始まりの直前この秒数の位置の中央値
WIN_POST_S = 0.8     # 上昇の終わりを探す余裕: レップの終わりのこの秒数後まで
N_BOOT = 5000        # ずれの平均と倍率の 95 % 信頼区間: セットを単位に選び直す回数（分析計画 §6・§12 の 2。2026-12-04）
BOOT_SEED = 0        # 〃 の乱数の種（同じ種なら同じ区間）
MATCH_TOL_S = 0.5    # IMU だけで区切ったレップと動画のレップを、底の時刻の差がこの秒数以内なら同じレップとみなす（2026-12-04）
PEAK_POST_S = 0.2    # 上昇のピークを探すのは レップの終わりのこの秒数後まで（レップの中に限る）。
                     # 広くすると、切っていない動画のラックインでのキーポイントの跳び（S002 set01: 0.1 s で 24 cm、
                     # 2.9 m/s）をピークとして拾った（2026-10-30）

# 指標: (列名, 表示名, 単位, IMU と動画の値に掛ける倍率)
METRICS = [
    ("ascent_s", "上昇時間", "s", 1.0),
    ("mcv", "MCV", "m/s", 1.0),
    ("peak", "ピーク速度", "m/s", 1.0),
    ("rom", "上昇の変位", "cm", 100.0),
    ("depth", "深さ", "cm", 100.0),
]
# 図に書く説明（何の秒数・速さ・距離か）
METRIC_DESC = {
    "ascent_s": "いちばん下から立ち上がりきるまでの秒数",
    "mcv": "立ち上がる間の平均の速さ（上向き）",
    "peak": "立ち上がる間でいちばん速い瞬間の速さ",
    "rom": "立ち上がる間に上がった距離",
    "depth": "しゃがむ前の立った位置から、いちばん下までの距離",
}
FIG_NOTE = ("図の見方\n"
            "・1 点 = 1 レップ（1 回のしゃがみ）\n"
            "・同じレップを 2 通りで測った:\n"
            "    動画 = 肩の点の上下の動き（身長から m に換算）\n"
            "    IMU = バーにつけたセンサー（基準）\n"
            "・縦軸 = 動画 − IMU（+ なら動画の方が大きい）\n"
            "・横軸 = その値の大きさ（2 つの平均）\n"
            "・実線 = ずれの平均（0 から離れるほど、\n"
            "    動画がいつも同じ向きにずれている）\n"
            "・破線 = 95 % のレップが入る範囲\n"
            "    （1 レップごとの誤差の幅）\n"
            "・点線 = 同じ範囲を、同じセットのレップが\n"
            "    似ることを考えて計算し直したもの\n"
            "    （Bland & Altman 2007 の繰り返し測定の方法。\n"
            "    破線とほぼ同じ値なら重なって見えない）")


# ---------------------------------------------------------------------------
# 波形
# ---------------------------------------------------------------------------
def video_motion(kp_df, width, height, fps, height_cm, expected_reps=None):
    """
    動画の肩の上下の位置 z [m]（上が正、立位 = 0）と速度 v [m/s]。時刻 t は動画の先頭からの秒。
    体の大きさ BL と立位の高さは extract_features と同じく、セットの芯の区間で測る。
    """
    fs = ef._pose_fs(kp_df, fps)
    i0, i1, c0, c1 = ef._set_region(kp_df, width, height, fs, expected_reps)
    kp = kp_df.iloc[i0:i1].reset_index(drop=True)
    pts = ef._load_points(kp, width, height, fs, ef._other_person_frames(kp_df, width, height, fs)[i0:i1])
    sh_y = ef._nanmean([pts["left_shoulder"][1], pts["right_shoulder"][1]])
    an_y = ef._nanmean([pts["left_ankle"][1], pts["right_ankle"][1]])
    cs = slice(c0 - i0, c1 - i0)
    body_len = ef._nanstat(lambda a: np.percentile(a, 95), (an_y - sh_y)[cs])
    stand_y = ef._nanstat(lambda a: np.percentile(a, 5), sh_y[cs])
    if np.isnan(body_len) or body_len < 50 or not height_cm:
        return None
    m_per_px = ef.SHOULDER_ANKLE_RATIO * float(height_cm) / 100.0 / body_len
    z = pd.Series(-(sh_y - stand_y) * m_per_px).interpolate(limit_direction="both").to_numpy()
    return {"t": (i0 + np.arange(len(z))) / fs, "z": z, "v": np.gradient(z) * fs, "m_per_px": m_per_px}


def imu_motion(imu_df, windows):
    """IMU の速度 v [m/s]（extract_features と同じもの）と、その積分の位置 z [m]。時刻 t は IMU の秒"""
    m = ef.imu_rep_velocity(imu_df, rep_windows=windows)
    return {"t": m["t"], "z": ef.integrate_trapz(m["v"], m["dt"]), "v": m["v"]}


def rep_metrics(t, z, v, ts, te):
    """
    1 レップ（区間 [ts, te]、その波形の時刻）の上昇時間・MCV・ピーク・深さ。動画にも IMU にも同じ定義で当てる。
    区間が波形の外なら None。
    上がり始めは、底 b のあとで速度が初めてしきい値を超えた所（2026-11-12 修正）。以前はピークからさかのぼって
    決めていたので、上がる途中で速度がしきい値まで落ちると、そこより前が切れていた（11/10 set03 の 4 回目の IMU:
    上昇時間 0.93 秒、動画 1.97 秒）。
    上がり終わりは extract_features.rise_end（2026-11-16 修正）: ピークのあと速度がしきい値を下回る直前。ただし、
    バーが「底から、レップの中（レップの終わりの PEAK_POST_S 秒後まで）でいちばん高い所まで」の 9 割に届く前に
    速度が落ちても終わりにせず、その先へ続ける（いちばん速い所が上昇の前半にあり、その後で止まりかけるレップ）。
    """
    n = len(t)
    lo, hi = int(np.searchsorted(t, ts - STAND_PRE_S)), int(np.searchsorted(t, te + WIN_POST_S))
    i_s, i_e = int(np.searchsorted(t, ts)), int(np.searchsorted(t, te))
    if t[0] > ts or t[-1] < te or i_e - i_s < 3:
        return None
    hi = min(hi, n)
    hp = min(hi, int(np.searchsorted(t, te + PEAK_POST_S)))
    b = i_s + int(np.nanargmin(z[i_s:i_e + 1]))                 # 底
    if hp - b < 3:
        return None
    p = b + int(np.nanargmax(v[b:hp]))                          # 上昇のピーク（レップの中）
    thr = max(ASC_MIN, ASC_FRAC * float(v[p]))
    s = b
    while s < p and not v[s] > thr:
        s += 1
    e = ef.rise_end(v, z, b, p, thr, hi - 1, hp - 1)
    stand = float(np.nanmedian(z[lo:i_s + 1]))
    bottom = float(np.nanpercentile(z[i_s:i_e + 1], 1))
    return {"ascent_s": float(t[e] - t[s]), "mcv": float(np.nanmean(v[s:e + 1])),
            "peak": float(v[p]), "rom": float(z[e] - z[s]), "depth": stand - bottom,
            "bottom_t": float(t[b])}


def compare_set(feat: dict, kp_df, width, height, fps, imu_df, height_cm, expected_reps=None) -> list:
    """
    1 セットのレップごとの比較。feat は特徴量 JSON（sync_offset_s と _pose_reps を使う）。
    戻り値: [{rep, imu_*, vid_*, imu_*_json, vid_*_json}, ...]（比べられたレップだけ）
    """
    off = feat.get("sync_offset_s")
    pose_reps = feat.get("_pose_reps") or []
    if off is None or not pose_reps:
        return []
    vid = video_motion(kp_df, width, height, fps, height_cm, expected_reps)
    if vid is None:
        return []
    windows = [(r["start_t_s"] + off, r["bottom_t_s"] + off, r["end_t_s"] + off) for r in pose_reps]
    imu = imu_motion(imu_df, windows)
    imu_json = feat.get("_imu_reps") or []
    m_per_bl = ef.SHOULDER_ANKLE_RATIO * float(height_cm) / 100.0

    rows = []
    for i, r in enumerate(pose_reps):
        mv = rep_metrics(vid["t"], vid["z"], vid["v"], r["start_t_s"], r["end_t_s"])
        mi = rep_metrics(imu["t"], imu["z"], imu["v"], r["start_t_s"] + off, r["end_t_s"] + off)
        if mv is None or mi is None:
            continue
        row = {"rep": i + 1}
        for k, _, _, scale in METRICS:
            row[f"imu_{k}"] = mi[k] * scale
            row[f"vid_{k}"] = mv[k] * scale
            row[f"diff_{k}"] = (mv[k] - mi[k]) * scale
        row["bottom_gap_s"] = mi["bottom_t"] - off - mv["bottom_t"]   # 時刻合わせの確認（0 に近いはず）
        # 参考: 特徴量 JSON の値（区間の決め方が少し違う）
        row["vid_mcv_json"] = r.get("mcv_bl", np.nan) * m_per_bl if r.get("mcv_bl") is not None else np.nan
        row["imu_mcv_json"] = imu_json[i]["mcv"] if i < len(imu_json) and len(imu_json) == len(pose_reps) else np.nan
        rows.append(row)
    return rows


def match_reps(vid_bottoms, imu_bottoms, off, tol=MATCH_TOL_S) -> list:
    """動画のレップと、IMU だけで区切ったレップを組にする（2026-12-04）。底の時刻（動画の秒と、IMU の秒 − 時刻合わせのずれ off）
    の差が tol 秒以内の組のうち、差の小さい順に 1 対 1 で決める。底が取れなかったレップ（None）は飛ばす。
    戻り値: [(動画のレップの番号 i, IMU のレップの番号 j, 底の時刻の差 = IMU − 動画 [s]), ...]（i の順）"""
    cand = []
    for i, a in enumerate(vid_bottoms):
        for j, b in enumerate(imu_bottoms):
            if a is None or b is None:
                continue
            gap = b - off - a
            if abs(gap) <= tol:
                cand.append((abs(gap), i, j, gap))
    used_i, used_j, pairs = set(), set(), []
    for _, i, j, gap in sorted(cand):
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j, gap))
    return sorted(pairs)


def compare_set_imu_only(feat: dict, kp_df, width, height, fps, imu_df, height_cm, expected_reps=None):
    """
    1 セットで、IMU だけでレップを区切って動画と比べる（分析計画 §6・§12 の 2。2026-12-04）。
    compare_set は動画のレップの区間を IMU にもそのまま当てるので、区切りを共有する分だけ一致が良く出ている可能性がある。
    ここでは IMU の速度（レップごとのドリフトの補正を含む）とレップの区間（下降の始まり〜ロックアウト）を、動画の区間を
    使わずに IMU だけで決める（取り込みで時刻合わせが合わなかったときに IMU だけで数えるのと同じ。回数は申告の回数を手がかりにする）。
    動画は compare_set と同じ（動画のレップの区間）。指標の定義（rep_metrics）も同じ。レップどうしは match_reps で組にする。
    戻り値: (組にできたレップの行のリスト, {"n_video": 動画のレップ数, "n_imu": IMU だけで数えたレップ数, "n_matched": 組の数})。
    時刻合わせが無い・動画のレップが無いときは ([], None)
    """
    off = feat.get("sync_offset_s")
    pose_reps = feat.get("_pose_reps") or []
    if off is None or not pose_reps:
        return [], None
    vid = video_motion(kp_df, width, height, fps, height_cm, expected_reps)
    if vid is None:
        return [], None
    m = ef.imu_rep_velocity(imu_df, expected_reps=expected_reps)
    t = m["t"]
    imu = {"t": t, "z": ef.integrate_trapz(m["v"], m["dt"]), "v": m["v"]}
    vm = [rep_metrics(vid["t"], vid["z"], vid["v"], r["start_t_s"], r["end_t_s"]) for r in pose_reps]
    im = [rep_metrics(imu["t"], imu["z"], imu["v"], float(t[s]), float(t[e])) for s, e in zip(m["starts"], m["limits"])]
    pairs = match_reps([x["bottom_t"] if x else None for x in vm], [x["bottom_t"] if x else None for x in im], off)
    rows = []
    for i, j, gap in pairs:
        row = {"rep": i + 1, "imu_rep": j + 1}
        for k, _, _, scale in METRICS:
            row[f"imu_{k}"] = im[j][k] * scale
            row[f"vid_{k}"] = vm[i][k] * scale
            row[f"diff_{k}"] = (vm[i][k] - im[j][k]) * scale
        row["bottom_gap_s"] = gap
        rows.append(row)
    return rows, {"n_video": len(pose_reps), "n_imu": int(len(m["starts"])), "n_matched": len(rows)}


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def agreement(a, b) -> dict:
    """b − a のバイアス・SD・95 % 一致限界・相関（a = IMU = 基準、b = 動画）"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return {"n": int(len(a))}
    d = b - a
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"n": int(len(a)), "imu_mean": float(a.mean()), "vid_mean": float(b.mean()),
            "bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "r": r, "ratio": float(b.mean() / a.mean()) if a.mean() != 0 else float("nan")}


def set_boot_ci(reps: pd.DataFrame, k: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """ずれの平均（動画 − IMU）と倍率（動画の平均 ÷ IMU の平均）の 95 % 信頼区間（分析計画 §6・§12 の 2。2026-12-04）。
    同じセットのレップは似るので、セットを単位に選び直す: セットを戻しながら同じ数だけ選び、選んだセットのレップすべてで
    ずれの平均と倍率を計算し直すことを n_boot 回くり返し、真ん中の 95 %（2.5・97.5 パーセンタイル）を区間にする
    （レップを 1 つずつ選び直すと区間が狭く出る）。セットが 2 つ未満なら選び直せないので NaN"""
    out = {"bias_ci_low": np.nan, "bias_ci_high": np.nan, "ratio_ci_low": np.nan, "ratio_ci_high": np.nan}
    t = pd.DataFrame({"g": reps[[c for c in SET_KEY if c in reps]].astype(str).agg("/".join, axis=1),
                      "a": pd.to_numeric(reps[f"imu_{k}"], errors="coerce"),
                      "b": pd.to_numeric(reps[f"vid_{k}"], errors="coerce")}).dropna()
    grp = t.groupby("g").agg(sa=("a", "sum"), sb=("b", "sum"), c=("a", "size"))
    if len(grp) < 2:
        return out
    n = len(grp)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    sa, sb, c = (grp[x].to_numpy(float) for x in ("sa", "sb", "c"))
    with np.errstate(divide="ignore", invalid="ignore"):
        bias, ratio = (w @ (sb - sa)) / (w @ c), (w @ sb) / (w @ sa)
    out["bias_ci_low"], out["bias_ci_high"] = (float(x) for x in np.percentile(bias, [2.5, 97.5]))
    out["ratio_ci_low"], out["ratio_ci_high"] = (float(x) for x in np.percentile(ratio, [2.5, 97.5]))
    return out


def agreement_rm(d, sets) -> dict:
    """繰り返し測定の 95 % 一致限界（Bland & Altman 2007 の、本当の値が同じ人の中でも変わる場合の方法。2026-11-28）。
    d = レップごとの差（動画 − IMU）、sets = 各レップのセット。同じセットのレップは似るので、レップを独立とみなす
    agreement の一致限界は狭めに出る。差の分散を「セットの間の分散 ＋ セットの中の分散」として計算し直す:
      セットの中の平均平方 MS_w = Σ (d − セットの平均)² / (N − n)（どのセットも 1 レップなら 0）
      セットの間の平均平方 MS_b = Σ m_i (セット i の平均 − 全体の平均)² / (n − 1)
      セットの間の分散 = max(0, (MS_b − MS_w) / 割る数)、割る数 = (N² − Σ m_i²) / ((n − 1) N)
      一致限界 = 全体の平均 ± 1.96 √(セットの間の分散 ＋ MS_w)
    N = レップの数、n = セットの数、m_i = セット i のレップ数。差の平均（バイアス）は agreement と同じ。
    セットが 1 つだけならセットの間の分散が分からないので NaN"""
    t = pd.DataFrame({"d": np.asarray(d, float), "g": np.asarray(sets, dtype=object)})
    t = t[t["d"].notna() & t["g"].notna()]
    grp = t.groupby("g")["d"]
    m, mean_i = grp.size().to_numpy(float), grp.mean().to_numpy(float)
    N, n = len(t), len(m)
    out = {"n": int(N), "n_sets": int(n), "sd_within": np.nan, "sd_between": np.nan, "sd_rm": np.nan,
           "loa_low_rm": np.nan, "loa_high_rm": np.nan}
    if n < 2:
        return out
    dbar = float(t["d"].mean())
    ms_b = float(np.sum(m * (mean_i - dbar) ** 2) / (n - 1))
    ms_w = float(((t["d"] - grp.transform("mean")) ** 2).sum() / (N - n)) if N > n else 0.0
    var_b = max(0.0, (ms_b - ms_w) / ((N ** 2 - np.sum(m ** 2)) / ((n - 1) * N)))
    sd = float(np.sqrt(var_b + ms_w))
    out.update(sd_within=float(np.sqrt(ms_w)), sd_between=float(np.sqrt(var_b)), sd_rm=sd,
               loa_low_rm=dbar - 1.96 * sd, loa_high_rm=dbar + 1.96 * sd)
    return out


SET_KEY = ["subject_id", "session_id", "set_no"]     # 1 セットを決める列
CI_COLS = ["bias_ci_low", "bias_ci_high", "ratio_ci_low", "ratio_ci_high"]   # set_boot_ci の列


def summarize(reps: pd.DataFrame) -> pd.DataFrame:
    """指標ごとの一致度。レップを独立とみなす一致限界（loa_low・loa_high）の後ろに、同じセットのレップが似ることを
    考えた一致限界の列（agreement_rm: n_sets・sd_within・sd_between・sd_rm・loa_low_rm・loa_high_rm）を足す
    （2026-11-28。今までの列の値は変えない）。セットの列（session_id・set_no）が無い表では、足す列は NaN"""
    has_sets = all(c in reps for c in ("session_id", "set_no"))
    key = reps[[c for c in SET_KEY if c in reps]].astype(str).agg("/".join, axis=1) if has_sets else None
    rows = []
    for k, name, unit, _ in METRICS:
        a, b = reps[f"imu_{k}"], reps[f"vid_{k}"]
        rm = agreement_rm(b - a, key) if has_sets else agreement_rm([], [])
        rm.pop("n")                                    # レップの数は agreement の n と同じ
        if not has_sets:
            rm["n_sets"] = np.nan
        ci = set_boot_ci(reps, k) if has_sets else {c: np.nan for c in CI_COLS}   # 2026-12-04
        rows.append({"metric": k, "name": name, "unit": unit, **agreement(a, b), **rm, **ci})
    return pd.DataFrame(rows)


def per_set(reps: pd.DataFrame) -> pd.DataFrame:
    """セットごと: MCV の倍率（動画 / IMU）、セット内の差の SD、速度低下（1 回目 → 最後の MCV）の一致"""
    rows = []
    for key, g in reps.groupby(["subject_id", "session_id", "set_no"], sort=True):
        g = g.sort_values("rep")
        vl = lambda s: (s.iloc[0] - s.iloc[-1]) / s.iloc[0] * 100.0 if len(s) >= 2 and s.iloc[0] > 0 else np.nan
        rows.append({
            "subject_id": key[0], "session_id": key[1], "set_no": key[2], "date": g["date"].iloc[0],
            "rpe": g["rpe"].iloc[0], "n_reps": len(g),
            "mcv_ratio": g["vid_mcv"].mean() / g["imu_mcv"].mean(),
            "rom_ratio": g["vid_rom"].mean() / g["imu_rom"].mean(),
            "imu_rom_cm": g["imu_rom"].mean(), "vid_rom_cm": g["vid_rom"].mean(),
            "imu_depth_cm": g["imu_depth"].mean(), "vid_depth_cm": g["vid_depth"].mean(),
            "mcv_diff_mean": g["diff_mcv"].mean(),
            "mcv_diff_sd_within": g["diff_mcv"].std(ddof=1) if len(g) >= 2 else np.nan,
            "imu_vl_pct": vl(g["imu_mcv"]), "vid_vl_pct": vl(g["vid_mcv"]),
            "sync_r": g["sync_r"].iloc[0], "sync_margin": g["sync_margin"].iloc[0],
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["vl_diff_pt"] = out["vid_vl_pct"] - out["imu_vl_pct"]
    return out


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def _colors(reps):
    subs = sorted(reps["subject_id"].unique())
    return {s: f"C{i}" for i, s in enumerate(subs)}


def fig_bland_altman(reps, summ, out, title=None, note=FIG_NOTE, vid_name="動画"):
    """title・note・vid_name は compare_side_imu.py（横から撮った動画のプレート）が差し替える"""
    col = _colors(reps)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.02, 0.98, note, va="top", ha="left", fontsize=10, transform=axes.flat[-1].transAxes)
    for ax, (k, name, unit, _) in zip(axes.flat, METRICS):
        s = summ[summ["metric"] == k].iloc[0]
        for sid, g in reps.groupby("subject_id"):
            ax.scatter((g[f"imu_{k}"] + g[f"vid_{k}"]) / 2, g[f"diff_{k}"], s=16, alpha=0.75,
                       color=col[sid], label=sid)
        ax_title = f"{name} [{unit}]: {METRIC_DESC[k]}"      # 引数の title（図全体の題）とは別の名前にする
        if s.get("n", 0) >= 2:
            for y, ls in ((s["bias"], "-"), (s["loa_low"], "--"), (s["loa_high"], "--")):
                ax.axhline(y, color="k", lw=0.9, ls=ls)
            ax_title += (f"\nずれの平均 {s['bias']:+.3f} {unit}、95 % のレップは {s['loa_low']:+.3f}〜{s['loa_high']:+.3f}"
                         f"（n={int(s['n'])}）")
        # 同じセットのレップが似ることを考えた一致限界（点線。セットが分からない表では引かない。2026-11-28）
        if not np.isnan(s.get("loa_low_rm", np.nan)):
            for y in (s["loa_low_rm"], s["loa_high_rm"]):
                ax.axhline(y, color="k", lw=0.9, ls=":")
            ax_title += (f"\n同じセットのレップが似ることを考えると {s['loa_low_rm']:+.3f}〜{s['loa_high_rm']:+.3f}"
                         f"（{int(s['n_sets'])} セット）")
        ax.set_title(ax_title, fontsize=9)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xlabel(f"その値の大きさ（IMU と{vid_name}の平均）[{unit}]")
        ax.set_ylabel(f"{vid_name} − IMU [{unit}]")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(title or "動画（肩）と IMU（バー）のレップごとの一致（Bland–Altman 図、参考値）")
    plt.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_identity(reps, summ, out):
    col = _colors(reps)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes.flat[-1].axis("off")
    for ax, (k, name, unit, _) in zip(axes.flat, METRICS):
        s = summ[summ["metric"] == k].iloc[0]
        for sid, g in reps.groupby("subject_id"):
            ax.scatter(g[f"imu_{k}"], g[f"vid_{k}"], s=16, alpha=0.75, color=col[sid], label=sid)
        lo = np.nanmin(reps[[f"imu_{k}", f"vid_{k}"]].to_numpy())
        hi = np.nanmax(reps[[f"imu_{k}", f"vid_{k}"]].to_numpy())
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=0.8)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        r_txt = f"r = {s['r']:.2f}" if s.get("n", 0) >= 2 and not np.isnan(s.get("r", np.nan)) else ""
        ax.set_title(f"{name} [{unit}]  {r_txt}\n{METRIC_DESC[k]}", fontsize=10)
        ax.set_xlabel(f"IMU [{unit}]")
        ax.set_ylabel(f"動画 [{unit}]")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("IMU と動画（破線: y = x、参考値）")
    plt.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------
def print_rm(s):
    """summarize の 1 行（itertuples）の、同じセットのレップが似ることを考えた一致限界を 1 行で出す"""
    if not np.isnan(s.loa_low_rm):
        print(f"         同じセットのレップが似ることを考えると {s.loa_low_rm:+.3f}〜{s.loa_high_rm:+.3f}"
              f"（{int(s.n_sets)} セット。差の SD {s.sd:.3f} → {s.sd_rm:.3f}）")


def print_summary(summ: pd.DataFrame):
    """指標ごとの一致を画面に出す（ずれの平均と倍率の 95 % 信頼区間も。2026-12-04）"""
    for s in summ.itertuples():
        if s.n >= 2:
            print(f"  {s.name:<6} IMU {s.imu_mean:.3f} / 動画 {s.vid_mean:.3f} {s.unit}  差 {s.bias:+.3f}"
                  f"（95 % 一致限界 {s.loa_low:+.3f}〜{s.loa_high:+.3f}）  r {s.r:.2f}  倍率 {s.ratio:.2f}")
            print_rm(s)
            if not np.isnan(s.bias_ci_low):
                print(f"         95 % 信頼区間（セットを単位に選び直した）: 差 {s.bias_ci_low:+.3f}〜{s.bias_ci_high:+.3f}、"
                      f"倍率 {s.ratio_ci_low:.3f}〜{s.ratio_ci_high:.3f}")


def date_arg(s: str) -> str:
    """引数の日付（YYYY-MM-DD。features_all.csv の date 列と同じ書き方）"""
    try:
        return datetime.strptime(s, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"日付は YYYY-MM-DD で書いてください（例: 2026-11-30）: {s}")


def select_rows(df: pd.DataFrame, subject=None, date_from=None, date_to=None) -> pd.DataFrame:
    """人（subject）と日（date_from〜date_to、その日を含む）で絞る。日で絞るときは日付の無いセットを使わない
    （分析計画 §6 の「確かめに使う日だけの値」。2026-12-04）"""
    out = df
    if subject:
        out = out[out["subject_id"] == subject]
    if date_from or date_to:
        d = out["date"].fillna("").astype(str)
        keep = d != ""
        if date_from:
            keep &= d >= date_from
        if date_to:
            keep &= d <= date_to
        out = out[keep]
    return out


def out_suffix(subject=None, date_from=None, date_to=None) -> str:
    """日で絞ったときの出力の名前の後ろ（例: _S001_20261214-20270110）。絞らなければ ""（今までと同じ名前）"""
    if not (date_from or date_to):
        return ""
    day = lambda d, alt: d.replace("-", "") if d else alt          # noqa: E731
    return f"_{subject or 'all'}_{day(date_from, 'first')}-{day(date_to, 'last')}"


def eligible_rows(df: pd.DataFrame) -> pd.DataFrame:
    """時刻合わせが合い、IMU・動画のどちらも学習から外れていないセット"""
    keep = []
    for row in df.to_dict("records"):
        reasons = exclusion_reasons(row)
        keep.append(row.get("imu_rep_source") == "video" and not reasons["imu"] and not reasons["video"])
    return df[np.array(keep, dtype=bool)]


def main():
    ap = argparse.ArgumentParser(description="動画と IMU のレップ単位の一致度（RQ2）")
    ap.add_argument("--subject", type=str, default=None, help="例: S001（省略時は全員）")
    ap.add_argument("--input", type=str, default=str(FEATURES_CSV))
    ap.add_argument("--from", dest="date_from", type=date_arg, default=None,
                    help="この日から（YYYY-MM-DD、その日を含む。確かめに使う日だけの値は 2026-12-14。分析計画 §6・§12 の 3）")
    ap.add_argument("--to", dest="date_to", type=date_arg, default=None, help="この日まで（YYYY-MM-DD、その日を含む）")
    args = ap.parse_args()
    if args.date_from and args.date_to and args.date_from > args.date_to:
        sys.exit(f"[ERROR] --from（{args.date_from}）が --to（{args.date_to}）より後です")

    df = select_rows(pd.read_csv(args.input), args.subject, args.date_from, args.date_to)
    suffix = out_suffix(args.subject, args.date_from, args.date_to)
    if suffix:
        print(f"[日] {args.date_from or '最初'}〜{args.date_to or '最後'}（その日を含む）。出力の名前の後ろに {suffix}")
    use = eligible_rows(df)
    print(f"[対象] {len(use)} / {len(df)} セット（時刻合わせが合い、IMU・動画とも学習に使えるもの）")

    trials = {(m.parent.parent.name, m.parent.name, s): (imu, kp, vid, m, out)
              for imu, kp, vid, m, s, out in ef.find_trials(filter_subject=args.subject)}
    all_rows, n_calib, stale = [], 0, []
    io_rows, io_sets = [], []          # IMU だけで区切ったときの比較（2026-12-04）
    for row in use.to_dict("records"):
        key = (row["subject_id"], row["session_id"], int(row["set_no"]))
        if key not in trials:
            print(f"  [SKIP] ファイルが見つかりません: {key}")
            continue
        imu_csv, kp_csv, video, meta_json, out_json = trials[key]
        feat = json.loads(out_json.read_text(encoding="utf-8"))
        prof = ef.load_subject_profile(row["subject_id"])
        if not prof.get("height_cm"):
            print(f"  [SKIP] {key}: subjects.json に身長がありません")
            continue
        # 骨格も特徴量と同じ読み方（コマの間隔が一定でない動画は並べ直す）
        kp_df, w, h, fps, _ = ef.read_pose(kp_csv, video)
        # IMU は特徴量と同じ読み方（解析に使う校正があれば当てはめる）
        imu_df, calib = ef.read_imu(imu_csv, ef.data_root_of(meta_json))
        n_calib += calib is not None
        if bool(feat.get("imu_calibrated")) != (calib is not None):
            stale.append(key)
        rows = compare_set(feat, kp_df, w, h, fps, imu_df,
                           prof["height_cm"], expected_reps=row.get("reps_completed"))
        info = {"subject_id": key[0], "session_id": key[1], "set_no": key[2], "date": row.get("date"),
                "weight_kg": row.get("weight_kg"), "rpe": row.get("rpe"),
                "sync_r": row.get("sync_r"), "sync_margin": row.get("sync_margin")}
        for r in rows:
            r.update(info)
        io, io_n = compare_set_imu_only(feat, kp_df, w, h, fps, imu_df, prof["height_cm"],
                                        expected_reps=row.get("reps_completed"))
        for r in io:
            r.update(info)
        io_rows += io
        if io_n:
            io_sets.append({**{c: info[c] for c in ("subject_id", "session_id", "set_no", "date", "rpe")},
                            "reps_completed": row.get("reps_completed"), **io_n})
        io_note = f"、IMU だけで数えると {io_n['n_imu']}" if io_n else ""
        print(f"  {key[0]}/{key[1]} set{key[2]:02d}: {len(rows)} レップ（申告 {row.get('reps_completed')}{io_note}）")
        all_rows += rows

    if not all_rows:
        sys.exit("[ERROR] 比べられるレップがありません")
    print(f"[IMU の校正] {'当てはめた' if n_calib else 'なし'}（{n_calib} セット。data\\_calib\\calibration_<デバイス>.json）")
    if stale:
        print(f"[注意] {len(stale)} セットは、特徴量を作ったときと IMU の校正の有無が違います（校正を保存・移動したあと"
              "作り直していない）。python scripts\\run_pipeline.py --no-split --force-features で作り直してください")
    lead = ["subject_id", "session_id", "set_no", "rep", "date", "weight_kg", "rpe"]
    reps = pd.DataFrame(all_rows)
    reps = reps[lead + [c for c in reps.columns if c not in lead]]
    summ = summarize(reps)
    sets = per_set(reps)

    OUT_DIR.mkdir(exist_ok=True)
    reps.to_csv(OUT_DIR / f"rep_compare_video_imu{suffix}.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(OUT_DIR / f"rep_compare_video_imu_summary{suffix}.csv", index=False, encoding="utf-8-sig")
    sets.to_csv(OUT_DIR / f"rep_compare_video_imu_sets{suffix}.csv", index=False, encoding="utf-8-sig")
    fig_bland_altman(reps, summ, OUT_DIR / f"fig_bland_altman_video_imu{suffix}.png")
    fig_identity(reps, summ, OUT_DIR / f"fig_identity_video_imu{suffix}.png")

    print(f"\n[一致度] レップ {len(reps)}・セット {len(sets)}・被験者 {reps['subject_id'].nunique()} 人（参考値）")
    print_summary(summ)
    vl = sets.dropna(subset=["imu_vl_pct", "vid_vl_pct"])
    if len(sets):
        print(f"  MCV の倍率（セットごと）{sets['mcv_ratio'].min():.2f}〜{sets['mcv_ratio'].max():.2f}、"
              f"セット内の差の SD 中央値 {sets['mcv_diff_sd_within'].median():.3f} m/s")
    if len(vl) >= 2:
        a = agreement(vl["imu_vl_pct"], vl["vid_vl_pct"])
        print(f"  速度低下（{a['n']} セット）IMU {a['imu_mean']:.1f} / 動画 {a['vid_mean']:.1f} %  "
              f"差 {a['bias']:+.1f} ポイント（95 % 一致限界 {a['loa_low']:+.1f}〜{a['loa_high']:+.1f}）  r {a['r']:.2f}")
    print(f"  時刻合わせの確認: 底の時刻の差 中央値 {reps['bottom_gap_s'].median():+.3f} s"
          f"（{reps['bottom_gap_s'].min():+.2f}〜{reps['bottom_gap_s'].max():+.2f}）")
    # IMU だけで区切ったときの比較（2026-12-04。分析計画 §12 の 2）
    if io_rows:
        io = pd.DataFrame(io_rows)
        head = lead + ["imu_rep"]
        io = io[head + [c for c in io.columns if c not in head]]
        io_summ, io_s = summarize(io), pd.DataFrame(io_sets)
        io.to_csv(OUT_DIR / f"rep_compare_video_imu_imuonly{suffix}.csv", index=False, encoding="utf-8-sig")
        io_summ.to_csv(OUT_DIR / f"rep_compare_video_imu_imuonly_summary{suffix}.csv", index=False, encoding="utf-8-sig")
        io_s.to_csv(OUT_DIR / f"rep_compare_video_imu_imuonly_sets{suffix}.csv", index=False, encoding="utf-8-sig")
        same = int((io_s["n_imu"] == io_s["n_video"]).sum())
        print("\n[IMU だけで区切ったとき]（動画のレップの区間を IMU に当てずに、IMU の波形だけでレップを区切って比べ直した。参考値）")
        print(f"  IMU で数えたレップの数が動画と同じセット {same} / {len(io_s)}、組にできたレップ "
              f"{int(io_s['n_matched'].sum())} / {int(io_s['n_video'].sum())}（動画のレップのうち、底の時刻の差が "
              f"{MATCH_TOL_S:g} 秒以内）")
        print_summary(io_summ)
    print(f"\n[OK] {OUT_DIR / f'rep_compare_video_imu{suffix}.csv'} ほか（summary / sets / 図 2 枚 / imuonly）")


if __name__ == "__main__":
    main()
