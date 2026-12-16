# -*- coding: utf-8 -*-
"""
=============================================================================
 解析パイプラインのテスト（合成データ）

 実データ（SES004）は1レップのセットしかないので、複数レップのロジック
 （レップ分割・速度低下率・1レップ目→最終レップの変化）と、評価スクリプトが
 最後まで回ることを合成データで確かめる。

 使い方:
   pytest scripts\\test_pipeline.py -q
=============================================================================
"""

import sys
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import extract_features as ef          # noqa: E402
from ingest_remote import parse_label, parse_log_line   # noqa: E402
import ingest_remote as ir             # noqa: E402

G = 9.80665
COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"]


# ---------------------------------------------------------------------------
# 合成の挙上軌跡: 立位 → (下降 → 上昇) × n → 立位。上昇時間を段々長くする（疲労）
# ---------------------------------------------------------------------------
def squat_trajectory(fs, n_reps=5, depth=0.45, descent=1.2, ascent0=0.9, ascent_growth=0.15,
                     pause=0.2, rest=0.6, lead=2.0, tail=1.5):
    """戻り値: t, y（立位からの下がり量 [m]、下が正）, 各レップの上昇時間"""
    segs, ascents = [np.zeros(int(lead * fs))], []
    for i in range(n_reps):
        asc = ascent0 * (1 + ascent_growth * i)
        ascents.append(asc)
        td = np.linspace(0, np.pi, int(descent * fs), endpoint=False)
        ta = np.linspace(0, np.pi, int(asc * fs), endpoint=False)
        segs += [depth * (1 - np.cos(td)) / 2, np.full(int(pause * fs), depth),
                 depth * (1 + np.cos(ta)) / 2, np.zeros(int(rest * fs))]
    segs.append(np.zeros(int(tail * fs)))
    y = np.concatenate(segs)
    return np.arange(len(y)) / fs, y, ascents


def make_keypoints(fs=30.0, w=720, h=1280, n_reps=5, knee_cave=True, **kw):
    """正面から撮った人物の keypoints（0〜1 正規化）を作る。肩〜足首 = 0.45 h"""
    t, y, asc = squat_trajectory(fs, n_reps=n_reps, **kw)
    body = 0.45 * h
    rng = np.random.default_rng(0)
    n = len(t)
    cx = 0.5 * w
    rows = {"frame": np.arange(n), "time_s": t}
    drop = y / 0.45 * body * 0.9          # 肩の沈み込み [px]（depth 0.45 m ≒ 0.9 BL 相当に拡大）
    sh_y = 0.25 * h + drop
    hip_y = 0.50 * h + drop * 0.8
    knee_y = np.full(n, 0.60 * h)
    ank_y = np.full(n, 0.70 * h)
    # 膝の開き: レップが進むほどボトム付近で内側に入る
    rep_frac = np.clip(y / max(y.max(), 1e-9), 0, 1)
    progress = np.clip(t / t[-1], 0, 1)
    knee_half = 0.09 * w * (1 - (0.25 * progress * rep_frac if knee_cave else 0))
    pos = {
        "left_shoulder": (cx + 0.12 * w, sh_y), "right_shoulder": (cx - 0.12 * w, sh_y),
        "left_hip": (cx + 0.08 * w, hip_y), "right_hip": (cx - 0.08 * w, hip_y),
        "left_knee": (cx + knee_half, knee_y), "right_knee": (cx - knee_half, knee_y),
        "left_ankle": (cx + 0.09 * w, ank_y), "right_ankle": (cx - 0.09 * w, ank_y),
    }
    for name in COCO:
        x, yy = pos.get(name, (np.full(n, cx), sh_y - 0.08 * h))
        rows[f"{name}_x"] = (x + rng.normal(0, 1.0, n)) / w
        rows[f"{name}_y"] = (yy + rng.normal(0, 1.0, n)) / h
        rows[f"{name}_conf"] = np.full(n, 0.95)
    return pd.DataFrame(rows), asc


def make_imu(fs=100.0, n_reps=5, g_bias=1.05, **kw):
    """バーの鉛直位置から加速度を作り、M5 らしいオフセット・ノイズを載せる"""
    t, y, asc = squat_trajectory(fs, n_reps=n_reps, **kw)
    pos_up = -y
    v_true = np.gradient(pos_up, 1 / fs)
    a_true = np.gradient(v_true, 1 / fs)
    rng = np.random.default_rng(1)
    az = g_bias + a_true / G + rng.normal(0, 0.01, len(t))
    df = pd.DataFrame({
        "timestamp_ms": t * 1000.0,
        "ax_g": rng.normal(0, 0.01, len(t)), "ay_g": rng.normal(0, 0.01, len(t)), "az_g": az,
        "gx_dps": -3.8 + rng.normal(0, 1, len(t)), "gy_dps": -12.9 + rng.normal(0, 1, len(t)),
        "gz_dps": 16.0 + rng.normal(0, 1, len(t)),
    })
    return df, v_true, asc


# ---------------------------------------------------------------------------
# 骨格
# ---------------------------------------------------------------------------
def test_pose_detects_all_reps_and_fatigue():
    kp, asc = make_keypoints(n_reps=5)
    f = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front")
    assert f["pose_available"]
    assert f["pose_n_reps_detected"] == 5
    assert f["pose_velocity_loss_pct"] > 10            # 上昇が遅くなる → 速度低下
    assert f["pose_ascent_time_ratio"] > 1.3            # 最終レップの上昇時間 / 1レップ目
    assert f["pose_knee_ankle_ratio_change"] < 0        # 膝が内側に入っていく
    assert 0.2 < f["pose_shoulder_width_bl"] < 1.0      # 正面


def test_pose_survives_low_confidence_gap():
    """人の検出が弱いフレームが 1 秒続いても、骨格特徴がまるごと欠損しない（2026-10-30 の不具合）"""
    kp, _ = make_keypoints(n_reps=3)
    gap = (kp["time_s"] > 1.0) & (kp["time_s"] < 2.0)          # 立位の 1 秒間だけ信頼度を下げる
    for c in [c for c in kp.columns if c.endswith("_conf")]:
        kp.loc[gap, c] = 0.05
    f = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front")
    assert f["pose_available"] is True
    assert f["pose_n_reps_detected"] == 3
    assert f["pose_first_rep_mcv_bl"] is not None


def test_fill_smooth_leaves_long_gap_empty():
    """0.3 秒より長い欠損は全部空のまま（2026-10-31 まで、最初の 8 コマが直線で埋まっていた）"""
    sig = np.linspace(0.0, 100.0, 120)
    gap = sig.copy()
    gap[40:54] = np.nan                                   # 14 コマ = 0.47 秒（10/29 set01 の横切りと同じ長さ）
    out = ef._fill_smooth(gap, 29.97)
    assert np.isnan(out[40:54]).all()
    assert not np.isnan(out[:40]).any() and not np.isnan(out[54:]).any()


def test_fill_smooth_bridges_gap_up_to_0_3_s():
    """0.3 秒（29.97 fps で 9 コマ）までの欠損はつなぐ（2026-10-31 まで、切り捨てで 8 コマ = 0.27 秒までだった）"""
    sig = np.linspace(0.0, 100.0, 120)
    gap = sig.copy()
    gap[40:49] = np.nan
    out = ef._fill_smooth(gap, 29.97)
    assert not np.isnan(out).any()
    assert np.allclose(out[40:49], sig[40:49], atol=0.5)


def test_fill_smooth_no_step_after_long_gap():
    """長い欠損の直後のコマが、平滑化で欠損の前の値に引っ張られない（以前は一定の動きで 1 コマ分以上ずれた）"""
    sig = np.linspace(0.0, 100.0, 120)                    # 1 コマ 0.84 ずつ動く
    gap = sig.copy()
    gap[40:54] = np.nan
    out = ef._fill_smooth(gap, 29.97)
    assert abs(out[54] - sig[54]) < 0.3


def test_pose_rep_cap_by_reported_reps():
    kp, _ = make_keypoints(n_reps=5)
    f = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=3)
    assert f["pose_n_reps_detected"] == 3


def test_pose_side_view_leaves_frontal_features_empty():
    kp, _ = make_keypoints(n_reps=3)
    f = ef.compute_pose_features(kp, 720, 1280, 30.0, view="side")
    assert f["pose_n_reps_detected"] == 3
    assert f["pose_min_knee_ankle_ratio"] is None


def test_pose_missing_video_size():
    kp, _ = make_keypoints(n_reps=2)
    assert ef.compute_pose_features(kp, None, None, 30.0)["pose_available"] is False


# ---------------------------------------------------------------------------
# IMU
# ---------------------------------------------------------------------------
def test_imu_detects_reps_and_mcv_close_to_truth():
    imu, v_true, asc = make_imu(n_reps=5)
    f = ef.compute_imu_features(imu)
    assert f["imu_n_reps_detected"] == 5
    assert f["imu_velocity_loss_mcv_pct"] > 10
    # 1レップ目の MCV（真値: 上昇区間の平均速度）と 15% 以内で一致
    true_mcv = 0.45 / asc[0]
    assert abs(f["imu_first_rep_mcv_mps"] - true_mcv) / true_mcv < 0.15
    # 上昇時間も真値の ±20% 以内（0.3 Hz ハイパス時代は大きく短く出ていた）
    assert abs(f["imu_first_rep_concentric_s"] - asc[0]) / asc[0] < 0.2
    assert abs(f["imu_gravity_ref_g"] - 1.05) < 0.01


def make_imu_double_hump(fs=100.0, depths=(0.52, 0.55, 0.56), descent=1.0, ascent=1.4, rest=2.5,
                         lead=20.0, g_bias=1.05):
    """
    上昇中の速度に山が2つあるレップ（切り返し直後に小さい山 → スティッキングポイントで減速 → 大きい山）。
    2026-10-15 の実データ（SES005）では、この2つの山が別々のレップとして数えられ、
    深いレップが2回入って、いちばん浅いレップが落ちた。それを再現するため1レップ目だけ少し浅くする。
    """
    s = np.linspace(0, 1, int(ascent * fs), endpoint=False)
    v_shape = (0.35                                         # 谷でも上昇は続く（速度は正のまま）
               + 0.55 * np.exp(-((s - 0.2) / 0.1) ** 2)     # 切り返し直後の山
               + 1.00 * np.exp(-((s - 0.72) / 0.13) ** 2))  # スティッキングポイントを越えた後の山
    v_shape *= np.sin(np.pi * s)                            # 始まりと終わりは速度 0
    td = np.linspace(0, np.pi, int(descent * fs), endpoint=False)
    segs = [np.zeros(int(lead * fs))]
    for depth in depths:
        up = np.cumsum(v_shape)
        up = depth * up / up[-1]                            # 0 → depth まで上がる
        segs += [depth * (1 - np.cos(td)) / 2, np.full(int(0.2 * fs), depth),
                 depth - up, np.zeros(int(rest * fs))]
    y = np.concatenate(segs + [np.zeros(int(3.0 * fs))])   # 立位からの下がり量 [m]
    t = np.arange(len(y)) / fs
    a_true = np.gradient(np.gradient(-y, 1 / fs), 1 / fs)
    rng = np.random.default_rng(2)
    az = g_bias + a_true / G + rng.normal(0, 0.01, len(t))
    return pd.DataFrame({
        "timestamp_ms": t * 1000.0,
        "ax_g": rng.normal(0, 0.01, len(t)), "ay_g": rng.normal(0, 0.01, len(t)), "az_g": az,
        "gx_dps": -3.8 + rng.normal(0, 1, len(t)), "gy_dps": -12.9 + rng.normal(0, 1, len(t)),
        "gz_dps": 16.0 + rng.normal(0, 1, len(t)),
    })


def test_split_groups_receiver_folders_into_gym_visits():
    """受信フォルダは開始時刻が 3 時間以内に続けば同じ日（セッション）。日付をまたいでもよい"""
    import split_session as ss
    from datetime import datetime
    t = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M")
    items = [("a", t("2026-09-18 00:45")), ("b", t("2026-09-17 23:50")),
             ("c", t("2026-10-20 20:03")), ("d", t("2026-10-20 20:10")), ("e", t("2026-10-20 23:30"))]
    assert ss.group_visits(items, gap_hours=3) == [["b", "a"], ["c", "d"], ["e"]]


def test_split_finds_unimported_folders_and_next_number(tmp_path):
    import split_session as ss
    (tmp_path / "S001" / "SES001").mkdir(parents=True)
    (tmp_path / "S001" / "SES001" / "meta.json").write_text(
        json.dumps({"source_sessions": ["session_20261015_151052"]}), encoding="utf-8")
    (tmp_path / "S001" / "SES003").mkdir()
    assert ss.imported_folders(tmp_path) == {"session_20261015_151052"}
    assert ss.next_session_number("S001", tmp_path) == 4      # 抜けがあっても最後の番号の次
    assert ss.next_session_number("S009", tmp_path) == 1


def test_underscore_folders_are_skipped(tmp_path, monkeypatch):
    """data/_archive（外したセッション）・_sessions など _ で始まるフォルダは集計・骨格推定の対象にしない"""
    import aggregate_features as af
    for sub in ("S001/SES001", "_archive/split_1029/SES004"):
        (tmp_path / sub / "features").mkdir(parents=True)
        (tmp_path / sub / "features" / "set01_features.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(af, "DATA_ROOT", tmp_path)
    assert [p.relative_to(tmp_path).parts[0] for p in af.find_feature_jsons()] == ["S001"]

    pytest.importorskip("ultralytics")
    import pose_extract_yolo as px
    for sub in ("S001/SES001/videos", "_archive/split_1029/SES004/videos", "_sessions/session_x"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        (tmp_path / sub / "set01.mp4").write_bytes(b"")
    monkeypatch.setattr(px, "DATA_ROOT", tmp_path)
    assert [v.relative_to(tmp_path).parts[0] for v, _ in px.find_videos()] == ["S001"]
    assert [v.relative_to(tmp_path).parts[0] for v, _ in px.find_videos("_sessions")] == ["_sessions"]


def test_imu_double_hump_ascent_counts_each_rep_once():
    imu = make_imu_double_hump()
    f = ef.compute_imu_features(imu, expected_reps=3)
    peaks = [r["peak_t_s"] for r in f["_imu_reps"]]
    assert f["imu_n_reps_detected"] == 3
    assert len(set(peaks)) == 3                            # 同じレップが2回入らない
    assert min(np.diff(peaks)) > 2.5                       # 3つとも別のレップ（間隔 ≒ 5.1 s）


def sticking_stop_trajectory(fs=100.0, n_reps=3, depth=0.55, descent=1.0, ascent=2.0, rest=2.5, lead=20.0,
                             humps=(0.9, 1.0)):
    """
    上がる途中で一度止まり、少し下がってから上がりきるレップ（速度が最も遅い所 −0.06 m/s、0 未満が 0.24 秒）。
    11/10 set03 の 4 回目（RPE 8）では、上がる途中でバーの端の IMU の速度が 0.25 秒ほど −0.05 m/s まで落ちた
    （原因は分かっていない: バーが左右に揺れたためかどうかは確かめられていない）。
    humps: 切り返し直後の山と、止まった後の山の高さ。既定はいちばん速い所が止まった後（上昇の後半）にある。
           (1.6, 0.6) にすると、いちばん速い所が止まる前（上昇の前半）に来る
    戻り値: t, y（立位からの下がり量 [m]、下が正）, 各レップの区間 [(始まり, 底, 終わり) [s]], 底からの上がり量 [m]
    """
    s = np.linspace(0, 1, int(ascent * fs), endpoint=False)
    v_shape = (humps[0] * np.exp(-((s - 0.18) / 0.09) ** 2)  # 切り返し直後の山
               - 0.06 * np.exp(-((s - 0.42) / 0.06) ** 2)    # 止まって少し下がる
               + humps[1] * np.exp(-((s - 0.72) / 0.13) ** 2))   # 上がりきる
    v_shape *= np.sin(np.pi * s)                             # 始まりと終わりは速度 0
    up = np.cumsum(v_shape)
    up = depth * up / up[-1]                                 # 0 → depth まで上がる
    td = np.linspace(0, np.pi, int(descent * fs), endpoint=False)
    segs, windows, t0 = [np.zeros(int(lead * fs))], [], lead
    for _ in range(n_reps):
        segs += [depth * (1 - np.cos(td)) / 2, np.full(int(0.1 * fs), depth), depth - up, np.zeros(int(rest * fs))]
        windows.append((t0, t0 + descent + 0.05, t0 + descent + 0.1 + ascent))
        t0 += descent + 0.1 + ascent + rest
    y = np.concatenate(segs + [np.zeros(int(3.0 * fs))])
    return np.arange(len(y)) / fs, y, windows, up


def true_rise(up, fs):
    """合成の上昇の真の上昇時間 [s] と MCV [m/s]: 底のあと初めてピークの 5 % を超えてから、最後に超えている所まで"""
    vt = np.gradient(up) * fs
    above = np.where(vt > 0.05 * vt.max())[0]
    return (above[-1] - above[0]) / fs, float(vt[above[0]:above[-1] + 1].mean())


def test_imu_rise_counts_from_bottom_through_mid_rise_stop():
    """
    上がる途中で速度が 0 を下回っても、上昇は底から数える（2026-11-12 修正）。
    それまでは「速度のピークからさかのぼって、しきい値以下になった所」を上がり始めにしていたので、
    止まった所より前が切れていた（11/10 set03 の 4 回目: IMU の上昇時間 0.93 秒、動画 1.97 秒）。
    この合成データでは、真の 1.67 秒・0.325 m/s に対して 0.8 秒・0.47 m/s と出ていた。
    """
    fs = 100.0
    t, y, windows, up = sticking_stop_trajectory(fs)
    true_s, true_mcv = true_rise(up, fs)
    a_true = np.gradient(np.gradient(-y, 1 / fs), 1 / fs)
    rng = np.random.default_rng(3)
    imu = pd.DataFrame({
        "timestamp_ms": t * 1000.0,
        "ax_g": rng.normal(0, 0.01, len(t)), "ay_g": rng.normal(0, 0.01, len(t)),
        "az_g": 1.05 + a_true / G + rng.normal(0, 0.01, len(t)),
        "gx_dps": -3.8 + rng.normal(0, 1, len(t)), "gy_dps": -12.9 + rng.normal(0, 1, len(t)),
        "gz_dps": 16.0 + rng.normal(0, 1, len(t)),
    })
    f = ef.compute_imu_features(imu, expected_reps=3, rep_windows=windows)
    assert f["imu_n_reps_detected"] == 3
    for r in f["_imu_reps"]:
        assert abs(r["concentric_s"] - true_s) < 0.15
        assert abs(r["mcv"] - true_mcv) / true_mcv < 0.1


def test_compare_rep_metrics_counts_rise_from_bottom_through_mid_rise_stop():
    """動画と IMU の比較（compare_video_imu.rep_metrics。横からの比較も使う）も、上昇は底から数える（2026-11-12 修正）"""
    import compare_video_imu as cv
    fs = 100.0
    t, y, windows, up = sticking_stop_trajectory(fs)
    true_s, true_mcv = true_rise(up, fs)
    z = -y                                                   # 上が正
    v = np.gradient(z) * fs
    for ts, _, te in windows:
        m = cv.rep_metrics(t, z, v, ts, te)
        assert abs(m["ascent_s"] - true_s) < 0.05
        assert abs(m["mcv"] - true_mcv) / true_mcv < 0.03


def imu_of_vertical_motion(t, y, seed=3):
    """上下にだけ動くバーの IMU（y = 立位からの下がり量 [m]、下が正。静止で 1.05 g、センサの雑音つき）"""
    dt = float(t[1] - t[0])
    a_true = np.gradient(np.gradient(-y, dt), dt)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "timestamp_ms": t * 1000.0,
        "ax_g": rng.normal(0, 0.01, len(t)), "ay_g": rng.normal(0, 0.01, len(t)),
        "az_g": 1.05 + a_true / G + rng.normal(0, 0.01, len(t)),
        "gx_dps": -3.8 + rng.normal(0, 1, len(t)), "gy_dps": -12.9 + rng.normal(0, 1, len(t)),
        "gz_dps": 16.0 + rng.normal(0, 1, len(t)),
    })


def windows_ending_at_nine_tenths(windows, up, fs):
    """
    レップの終わりを、動画のレップの終わりと同じ「沈み込みの 1 割まで戻った時刻」にした区間（detect_pose_reps の決め方）。
    windows の終わりは立ち上がりきった時刻なので、そこから上昇の長さを引いて、9 割まで上がった時刻を足す
    """
    k90 = int(np.argmax(up >= 0.9 * up[-1]))
    return [(ts, tb, te - len(up) / fs + k90 / fs) for ts, tb, te in windows]


def test_rise_end_continues_through_stop_below_nine_tenths_of_the_height():
    """
    上がり終わりの決め方（extract_features.rise_end。IMU の特徴量にも、動画と IMU の比較にも同じものを使う）:
    バーが「底から、レップの中でいちばん高い所まで」の 9 割に届く前に速度がしきい値を下回っても、上がり終わりにしない。
    その先で速度がもう一度しきい値を超える所から続けて、9 割を超えたあとで下回る直前を上がり終わりにする。
    """
    fs = 100.0
    h1 = 0.9 * np.sin(np.pi * np.linspace(0, 1, 60, endpoint=False))        # 前半の山（いちばん速い。高さの約 6 割まで）
    h2 = 0.5 * np.sin(np.pi * np.linspace(0, 1, 80, endpoint=False))        # 止まりかけた後の山
    v = np.concatenate([np.zeros(10), h1, np.full(25, -0.02), h2, np.zeros(60)])
    z = np.cumsum(v) / fs
    b, p = 10, 10 + int(np.argmax(h1))
    thr = max(0.02, 0.05 * float(v[p]))
    first_end, second_end = 10 + 60 - 1, 10 + 60 + 25 + 80 - 1
    assert (z[first_end] - z[b]) / (z.max() - z[b]) < 0.7                   # 前半の山の終わりは、まだ高さの 7 割より下
    e = ef.rise_end(v, z, b, p, thr, stop=len(v) - 1, limit=len(v) - 1)
    assert second_end - 5 <= e <= second_end                                # 後ろの山の終わりまで数える
    # 続きを探すのは limit（レップの終わり）まで。その先にしか続きが無ければ、前半の山の終わりのまま
    e_cut = ef.rise_end(v, z, b, p, thr, stop=len(v) - 1, limit=first_end + 10)
    assert first_end - 5 <= e_cut <= first_end


def test_rise_end_does_not_run_on_to_a_bump_after_the_top():
    """
    立ち上がりきった後の小さな揺れは上昇に数えない。実データの IMU では、上がり終わりの 0.18〜0.27 秒後に
    0.05〜0.13 m/s の上向きの速度が 0.04〜0.18 秒続くレップが 146 レップ中 28 レップあった（2026-11-16、ロックアウトまでの範囲）。
    「レップの終わりの手前で、最後にしきい値を超えていた所」を上がり終わりにすると、そこまで延びてしまう。
    """
    fs = 100.0
    rise = 0.8 * np.sin(np.pi * np.linspace(0, 1, 120, endpoint=False))     # 1.2 秒の上昇
    bump = 0.10 * np.sin(np.pi * np.linspace(0, 1, 15, endpoint=False))     # 0.15 秒・0.10 m/s の揺れ
    v = np.concatenate([np.zeros(10), rise, np.zeros(20), bump, np.zeros(50)])
    z = np.cumsum(v) / fs
    b, p = 10, 10 + int(np.argmax(rise))
    thr = max(0.02, 0.05 * float(v[p]))
    e = ef.rise_end(v, z, b, p, thr, stop=len(v) - 1, limit=len(v) - 1)
    assert 10 + 110 <= e <= 10 + 119                                        # 上昇の山の終わり（揺れの手前）


def test_concentric_phase_counts_past_the_stop_only_when_rep_end_is_given():
    """
    concentric_phase は、底とレップの終わり（limit）が分かっているときに、止まりかけの先まで上昇を数える。
    limit が無いときは以前の決め方（いちばん速い所のあと、速度がしきい値を下回る直前）のまま
    """
    fs = 100.0
    h1 = 0.9 * np.sin(np.pi * np.linspace(0, 1, 60, endpoint=False))
    h2 = 0.5 * np.sin(np.pi * np.linspace(0, 1, 80, endpoint=False))
    v = np.concatenate([np.zeros(10), h1, np.full(25, -0.02), h2, np.zeros(60)])
    a = np.gradient(v) * fs
    b, p = 10, 10 + int(np.argmax(h1))
    first_end, second_end = 10 + 60 - 1, 10 + 60 + 25 + 80 - 1
    s, e, _ = ef.concentric_phase(v, a, p, b, limit=len(v) - 1)
    assert s <= b + 5 and second_end - 5 <= e <= second_end
    _, e_old, _ = ef.concentric_phase(v, a, p, b)
    assert first_end - 5 <= e_old <= first_end


def test_imu_rise_runs_to_the_top_when_fastest_point_comes_before_mid_rise_stop():
    """
    いちばん速い所が上昇の前半にあり、その後で止まりかけるレップでも、上昇は立ち上がりきるまで数える（2026-11-16 修正）。
    それまでは「いちばん速い所のあと、速度がしきい値を下回る直前」を上がり終わりにしていたので、止まりかけた所で
    上昇が終わったと数えていた（この合成データでは、真の 1.65 秒に対して 0.55 秒）。
    レップは動画の区切りで取る（実データの 29 セット中 28 セットと同じ）。IMU だけで数えるときは、上がる途中で速度が
    0 を下回るレップがあるとレップの数え方の方が先に崩れる（3 回が 2 回になる。別の弱点で、ここでは扱わない）
    """
    fs = 100.0
    t, y, windows, up = sticking_stop_trajectory(fs, humps=(1.6, 0.6))
    true_s, true_mcv = true_rise(up, fs)
    assert np.argmax(np.gradient(up)) < 0.3 * len(up)        # この合成データの前提: いちばん速い所は上昇の前半
    imu = imu_of_vertical_motion(t, y, seed=3)
    f = ef.compute_imu_features(imu, expected_reps=3, rep_windows=windows_ending_at_nine_tenths(windows, up, fs))
    assert f["imu_n_reps_detected"] == 3
    for i, r in enumerate(f["_imu_reps"]):
        assert abs(r["concentric_s"] - true_s) < 0.15, \
            f"{i + 1} 回目: 上昇時間 {r['concentric_s']:.2f} 秒（真値 {true_s:.2f}）"
        assert abs(r["mcv"] - true_mcv) / true_mcv < 0.1, f"{i + 1} 回目: MCV {r['mcv']:.3f} m/s（真値 {true_mcv:.3f}）"


@pytest.mark.parametrize("lead,ascent", [(20.0, 2.5), (20.0, 3.0), (20.0, 3.5), (10.0, 2.5), (3.0, 4.0), (3.0, 5.0)])
def test_imu_lockout_is_not_taken_at_mid_rise_stop(lead, ascent):
    """
    IMU のロックアウト（立ち上がりきって、速度 0・変位 0 とみなす時刻。ここで速度のずれを解く）を、上がる途中で
    止まりかけた所に取り違えない（2026-11-16 修正。動画のレップ区間があるとき）。それまでは、いちばん速い所が
    上昇の前半にあるレップで、次の 2 つのときに取り違えていた。
      ・レップの前に長く静止していたとき（lead 10〜20 秒の 1 回目: 上昇時間 2.06 秒 → 0.82〜0.99 秒 など）。
        速度のずれを解く区間が長いと、止まりかけた所の小さな下向きの速度が、残りの高さを打ち消す大きさの変位に化ける
      ・上昇が長く、ロックアウトが「いちばん速い所の 2.5 秒後」までに来ないとき（上昇 4〜5 秒: 3.29 秒 → 1.3〜1.6 秒 など）
    動画のレップの終わり（肩が沈み込みの 1 割まで戻った時刻）の 0.3 秒前より前はロックアウトにせず、
    探す範囲は少なくともその 1.5 秒後までとる。
    """
    fs = 100.0
    t, y, windows, up = sticking_stop_trajectory(fs, ascent=ascent, lead=lead, humps=(1.6, 0.6))
    true_s, true_mcv = true_rise(up, fs)
    imu = imu_of_vertical_motion(t, y, seed=3)
    f = ef.compute_imu_features(imu, expected_reps=3, rep_windows=windows_ending_at_nine_tenths(windows, up, fs))
    assert f["imu_n_reps_detected"] == 3
    for i, r in enumerate(f["_imu_reps"]):
        assert abs(r["concentric_s"] - true_s) / true_s < 0.08, \
            f"{i + 1} 回目: 上昇時間 {r['concentric_s']:.2f} 秒（真値 {true_s:.2f}）"
        assert abs(r["mcv"] - true_mcv) / true_mcv < 0.1, f"{i + 1} 回目: MCV {r['mcv']:.3f} m/s（真値 {true_mcv:.3f}）"


def test_compare_rep_metrics_runs_to_the_top_when_fastest_point_comes_before_mid_rise_stop():
    """動画と IMU の比較（compare_video_imu.rep_metrics。横からの比較も使う）も、立ち上がりきるまで数える（2026-11-16 修正）"""
    import compare_video_imu as cv
    fs = 100.0
    t, y, windows, up = sticking_stop_trajectory(fs, humps=(1.6, 0.6))
    true_s, true_mcv = true_rise(up, fs)
    z = -y                                                   # 上が正
    v = np.gradient(z) * fs
    for ts, _, te in windows_ending_at_nine_tenths(windows, up, fs):
        m = cv.rep_metrics(t, z, v, ts, te)
        assert abs(m["ascent_s"] - true_s) < 0.05, f"上昇時間 {m['ascent_s']:.2f} 秒（真値 {true_s:.2f}）"
        assert abs(m["mcv"] - true_mcv) / true_mcv < 0.03
        assert m["rom"] > 0.95 * m["depth"]                  # 上がった距離が深さとほぼ同じ（途中で切れていない）


def test_imu_single_rep_has_no_velocity_loss():
    imu, _, _ = make_imu(n_reps=1)
    f = ef.compute_imu_features(imu, expected_reps=1)
    assert f["imu_n_reps_detected"] == 1
    assert f["imu_velocity_loss_mcv_pct"] is None


def make_imu_short_rest(seed, rest=0.5, n_reps=8, fs=100.0, depth=0.45, descent=1.0, pause=0.1,
                        ascent0=0.7, growth=0.05, sway=0.03, lead=3.0, tail=2.0):
    """
    回と回の間が短いセットの IMU（立ち上がって rest 秒で次の回へ）。バーはしゃがむ途中で前後に sway [m] 動く。
    鉛直加速度は 3 軸の合成の大きさから出すので、横の加速度が小さな誤差になり、立位で「変位 0」がぴったりにはならない（実データと同じ）。
    戻り値: IMU, 各レップの区間 [(始まり, 底, 終わり) [s]]（動画のレップ区間を IMU の時刻に直したものに当たる）, 上昇時間, 深さ [m]
    """
    segs, windows, ascents, t0 = [np.zeros(int(lead * fs))], [], [], lead
    for i in range(n_reps):
        n_d, n_p, n_a, n_r = (int(x * fs) for x in (descent, pause, ascent0 * (1 + growth * i), rest))
        td = np.linspace(0, np.pi, n_d, endpoint=False)
        ta = np.linspace(0, np.pi, n_a, endpoint=False)
        segs += [depth * (1 - np.cos(td)) / 2, np.full(n_p, depth), depth * (1 + np.cos(ta)) / 2, np.zeros(n_r)]
        windows.append((t0, t0 + (n_d + n_p / 2) / fs, t0 + (n_d + n_p + n_a) / fs))
        ascents.append(n_a / fs)
        t0 += (n_d + n_p + n_a + n_r) / fs
    y = np.concatenate(segs + [np.zeros(int(tail * fs))])          # 立位からの下がり量 [m]
    t = np.arange(len(y)) / fs
    a_true = np.gradient(np.gradient(-y, 1 / fs), 1 / fs)
    x_h = sway * np.sin(np.pi * np.clip(y / depth, 0, 1)) ** 2     # 前後の動き（立位と底で 0、途中で sway）
    a_h = np.gradient(np.gradient(x_h, 1 / fs), 1 / fs)
    rng = np.random.default_rng(seed)
    imu = pd.DataFrame({
        "timestamp_ms": t * 1000.0,
        "ax_g": a_h / G + rng.normal(0, 0.01, len(t)), "ay_g": rng.normal(0, 0.01, len(t)),
        "az_g": 1.05 + a_true / G + rng.normal(0, 0.01, len(t)),
        "gx_dps": -3.8 + rng.normal(0, 1, len(t)), "gy_dps": -12.9 + rng.normal(0, 1, len(t)),
        "gz_dps": 16.0 + rng.normal(0, 1, len(t)),
    })
    return imu, windows, ascents, depth


@pytest.mark.parametrize("use_video_windows", [True, False])
def test_imu_mcv_stays_right_when_rest_between_reps_is_short(use_video_windows):
    """
    回と回の間が 0.5 秒のセットでも、どのレップの MCV も真値に近い（動画の区切りを使うときも、IMU だけで数えるときも）。
    ロックアウト（速度 0・変位 0 とみなす時刻）を上昇ピークの後 2.5 秒の中だけで探していたころは、次のレップのしゃがみの中に取り違え、
    そのレップと次のレップの速度が崩れていた（2026-11-06。11/6 の 80 kg×8 で IMU の 4 回目が 0.083 m/s、動画は 0.545 m/s）。
    種によって起きたり起きなかったりするので、10 通り回す。
    """
    for seed in range(10):
        imu, windows, asc, depth = make_imu_short_rest(seed)
        f = ef.compute_imu_features(imu, expected_reps=len(asc), rep_windows=windows if use_video_windows else None)
        assert f["imu_n_reps_detected"] == len(asc), f"種 {seed}"
        for i, (r, a) in enumerate(zip(f["_imu_reps"], asc)):
            true_mcv = depth / a
            assert abs(r["mcv"] - true_mcv) / true_mcv < 0.15, \
                f"種 {seed} の {i + 1} 回目: MCV {r['mcv']:.3f} m/s（真値 {true_mcv:.3f}）"


# ---------------------------------------------------------------------------
# 協力者のラベル
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("100kg_5rep_RPE8", {"weight_kg": 100, "reps": 5, "rpe": 8}),
    ("102.5kg 3回 RPE9.5", {"weight_kg": 102.5, "reps": 3, "rpe": 9.5}),
    ("100kgx5@8", {"weight_kg": 100, "reps": 5, "rpe": 8}),
    ("01_100㎏ 5回 ＲＰＥ８", {"weight_kg": 100, "reps": 5, "rpe": 8}),             # スマホで打った1行を貼った名前
    ("１０２．５ｋｇ　３回　ＲＰＥ９．５", {"weight_kg": 102.5, "reps": 3, "rpe": 9.5}),
    ("IMG_1234", {}),
])
def test_parse_label(name, expected):
    assert parse_label(name) == expected


def test_parse_log_line():
    assert parse_log_line("102.5 3 9.5") == {"weight_kg": 102.5, "reps": 3, "rpe": 9.5}
    assert parse_log_line("# メモ") is None


def test_read_profile_pasted_from_line(tmp_path):
    """LINE で送られた4行を貼ったプロフィール（全角の数字・空白が混ざっていても読める）"""
    (tmp_path / "プロフィール.txt").write_text("身長　１７５\n体重 80\n１ＲＭ　１５０\n歴 5\n", encoding="utf-8")
    assert ir.read_profile(tmp_path) == {"height_cm": 175, "body_mass_kg": 80, "squat_1rm_kg": 150,
                                         "training_years": 5}


# ---------------------------------------------------------------------------
# 協力者の取り込み（LINE で受け取った動画は、動画の中の日時が送った時刻になる）
# ---------------------------------------------------------------------------
def _remote_folder(tmp_path, monkeypatch, folder_name, sent):
    """data/_remote/協力者A/<folder_name>/ に空の動画を作る。sent = {ファイル名: 動画の中の日時 or None}"""
    data = tmp_path / "data"
    folder = data / "_remote" / "協力者A" / folder_name
    folder.mkdir(parents=True)
    for name in sent:
        (folder / name).write_bytes(b"")
    monkeypatch.setattr(ir, "DATA_ROOT", data)
    monkeypatch.setattr(ir, "probe_video", lambda p: {
        "created": datetime.fromisoformat(sent[p.name]) if sent[p.name] else None, "duration": 60.0})
    return data, folder


def test_ingest_line_videos_follow_number_prefix(tmp_path, monkeypatch):
    """番号付きの名前は番号の順。動画の中の日時（送った時刻）は順番・撮影時刻・休憩時間に使わない"""
    sent = {"02_105kg 5回 RPE8.5.mp4": "2026-11-06T10:00:05+00:00",    # 03 → 02 → 01 の順に送った
            "01_100kg_5rep_RPE8.mp4": "2026-11-06T10:00:09+00:00",
            "03_110kgx5@9.5.mp4": "2026-11-06T10:00:00+00:00"}
    data, folder = _remote_folder(tmp_path, monkeypatch, "20261105", sent)
    ses = ir.ingest_folder("S003", "協力者A", folder, dry_run=False, force=False)
    meta = json.loads((data / "S003" / ses / "meta.json").read_text(encoding="utf-8"))
    assert meta["date"] == "2026-11-05"
    assert [s["source_video"] for s in meta["sets"]] == sorted(sent)
    assert [(s["weight_kg"], s["reps_completed"], s["rpe"]) for s in meta["sets"]] == \
        [(100, 5, 8), (105, 5, 8.5), (110, 5, 9.5)]
    assert all(s["recorded_at"] is None and s["rest_before_sec"] is None for s in meta["sets"])


def test_ingest_number_gap_only_warns(tmp_path, monkeypatch, capsys):
    """番号が飛んでいても（02 の置き忘れなど）取り込む。ラベルは1本ずつ名前にあるので、注意を出すだけ"""
    sent = {"01_100kg 5回 RPE8.mp4": None, "03_110kg 5回 RPE9.mp4": None}
    data, folder = _remote_folder(tmp_path, monkeypatch, "20261105", sent)
    ses = ir.ingest_folder("S003", "協力者A", folder, dry_run=False, force=False)
    meta = json.loads((data / "S003" / ses / "meta.json").read_text(encoding="utf-8"))
    assert [s["rpe"] for s in meta["sets"]] == [8, 9]
    assert "[注意] 番号が 1 から順に続いていません（1, 3）" in capsys.readouterr().out


@pytest.mark.parametrize("folder_name,sent", [
    ("1回目", {"01_100kg 5回 RPE8.mp4": None, "02_105kg 5回 RPE9.mp4": None}),          # 日付が読めない
    ("20261105", {"01_100kg 5回 RPE8.mp4": None, "105kg 5回 RPE9.mp4": None}),        # 番号の無い動画が混ざる
    ("20261105", {"01_100kg 5回 RPE8.mp4": None, "01_105kg 5回 RPE9.mp4": None}),     # 番号が重なる
    ("20261105", {"815051398.929315.mp4": "2026-10-30T11:09:59+00:00"}),                # LINE の名前のまま
])
def test_ingest_rejects_unclear_order(tmp_path, monkeypatch, folder_name, sent):
    data, folder = _remote_folder(tmp_path, monkeypatch, folder_name, sent)
    assert ir.ingest_folder("S003", "協力者A", folder, dry_run=False, force=False) is None
    assert not (data / "S003").exists()


def test_ingest_without_numbers_keeps_recording_time_order(tmp_path, monkeypatch):
    """番号が無ければ今までどおり撮影日時の順（撮影日時の残った元の動画を受け取ったとき）"""
    sent = {"IMG_0002.MOV": "2026-11-05T18:05:00+00:00", "IMG_0001.MOV": "2026-11-05T18:10:00+00:00"}
    data, folder = _remote_folder(tmp_path, monkeypatch, "20261105", sent)
    (folder / "記録.txt").write_text("100 5 8\n105 5 9\n", encoding="utf-8")
    ses = ir.ingest_folder("S003", "協力者A", folder, dry_run=False, force=False)
    meta = json.loads((data / "S003" / ses / "meta.json").read_text(encoding="utf-8"))
    assert [s["source_video"] for s in meta["sets"]] == ["IMG_0002.MOV", "IMG_0001.MOV"]
    assert [s["weight_kg"] for s in meta["sets"]] == [100, 105]
    assert meta["sets"][1]["rest_before_sec"] == 240           # 5 分 − 1 本目の長さ 60 s


# ---------------------------------------------------------------------------
# 評価スクリプトが最後まで回る（本人 IMU+動画 12 セッション ＋ 協力者 6 人 × 4 セッション）
# ---------------------------------------------------------------------------
def synthetic_features(seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    subjects = {"S001": (12, True)} | {f"S{i:03d}": (4, False) for i in range(2, 8)}
    for sid, (n_sess, has_imu) in subjects.items():
        bias = rng.normal(0, 0.5)                  # 申告の癖（個人差）
        for s in range(1, n_sess + 1):
            for set_no in range(1, 8):
                pct = rng.uniform(65, 92)
                reps = int(rng.integers(1, 8))
                rpe = np.clip(np.round((4 + 0.06 * pct + 0.25 * reps + bias
                                        + rng.normal(0, 0.4)) * 2) / 2, 5, 10)
                mcv = 1.6 - 0.013 * pct - 0.06 * (rpe - 7) + rng.normal(0, 0.03)
                r = {"subject_id": sid, "session_id": f"SES{s:03d}", "date": f"2026-10-{s:02d}",
                     "set_no": set_no, "modality": "imu+video" if has_imu else "video",
                     "weight_kg": pct * 1.5, "pct_1rm": pct, "reps_completed": reps, "rpe": rpe,
                     "pose_first_rep_mcv_bl": mcv / 1.3 + rng.normal(0, 0.03),
                     "pose_velocity_loss_pct": (rpe - 5) * 5 + rng.normal(0, 3) if reps > 1 else np.nan,
                     "pose_mean_ascent_s": 0.5 / max(mcv, 0.1) + rng.normal(0, 0.05),
                     "pose_knee_ankle_ratio_change": -(rpe - 5) * 0.01 + rng.normal(0, 0.01) if reps > 1 else np.nan}
                for c in ef.__dict__.get("POSE_FRONTAL_KEYS", []):
                    r.setdefault(c, rng.normal(0, 1))
                if has_imu:
                    r.update({"imu_first_rep_mcv_mps": mcv, "imu_mean_rep_mcv_mps": mcv - 0.02,
                              "imu_velocity_loss_mcv_pct": (rpe - 5) * 6 if reps > 1 else np.nan,
                              "imu_first_rep_concentric_s": 0.5 / max(mcv, 0.1)})
                # 最後・平均のレップの速度は、1 回目の速度と速度低下から作る（乱数は使わないので、ほかの列の値は変わらない）
                vl = r["pose_velocity_loss_pct"] if reps > 1 else 0.0
                r["pose_last_rep_mcv_bl"] = r["pose_first_rep_mcv_bl"] * (1 - vl / 100)
                r["pose_mean_rep_mcv_bl"] = (r["pose_first_rep_mcv_bl"] + r["pose_last_rep_mcv_bl"]) / 2
                if has_imu:
                    vl = r["imu_velocity_loss_mcv_pct"] if reps > 1 else 0.0
                    r["imu_last_rep_mcv_mps"] = mcv * (1 - vl / 100)
                rows.append(r)
    return pd.DataFrame(rows)


def test_train_runs_end_to_end(tmp_path):
    csv = tmp_path / "features_all.csv"
    synthetic_features().to_csv(csv, index=False)
    r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                        "--output-dir", str(tmp_path / "models"), "--kmax", "3"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = next((tmp_path / "models").iterdir())
    res = pd.read_csv(out / "results.csv")
    assert {"A_within", "B_loso"} <= set(res["scheme"])
    assert (res["scheme"] == "B_loso").sum() > 0 and "imu_all" not in \
        set(res[res["scheme"] == "B_loso"]["condition"])          # IMU は本人だけ → 汎用評価なし
    curves = pd.read_csv(out / "curves.csv")
    assert {"C_general_plus_k", "D_personal_curve"} <= set(curves["scheme"])
    # 曲線は線形回帰（無ければリッジ）で描く（HGB は学習が 10 セット未満だと平均を答えるだけになる。2026-11-05）
    cm = curves.groupby("condition")["model"].first()
    assert (cm["context"], cm["video_velocity"], cm["video_vbt"], cm["video_all"], cm["imu+video"],
            cm["mean_rpe"]) == ("linear", "linear", "ridge", "ridge", "ridge", "mean")
    assert (out / "report.md").exists() and (out / "best.pkl").exists()
    # 同じセッションが学習とテストにまたがっていない（A: フォールド = 被験者/セッション）
    pred = pd.read_csv(out / "predictions.csv")
    a = pred[pred["scheme"] == "A_within"]
    assert (a["fold"] == a["subject_id"] + "/" + a["session_id"]).all()
    # 学習・評価の範囲は、入力の RPE にかかわらず両方作る（RPE 5 未満が無いこのデータでも。2026-12-16、監査 A4・D3）
    feats = synthetic_features()
    assert set(res["train_set"]) == {"all", "rpe>=5"}
    assert set(res["eval_set"]) == {"all", "rpe>=6"}
    # 比べる相手（2026-11-05）: 平均を答えるだけの基準、最後のレップの速度だけ、速度の指標一式 ＋ 回数
    new = {"mean_rpe", "imu_lrv", "imu_vbt", "video_lrv", "video_vbt"}
    assert new <= set(res[res["scheme"] == "A_within"]["condition"])
    b_conds = set(res[res["scheme"] == "B_loso"]["condition"])
    assert {"mean_rpe", "video_lrv", "video_vbt"} <= b_conds and not {"imu_lrv", "imu_vbt"} & b_conds
    # 基準の予測は、そのフォールドの学習データ（本人のほかのセッション）の RPE の平均
    base = a[(a["condition"] == "mean_rpe") & (a["fold"] == "S001/SES001") & (a["train_set"] == "rpe>=5")]
    expect = feats.loc[(feats["subject_id"] == "S001") & (feats["session_id"] != "SES001"), "rpe"].mean()
    assert len(base) == 7 and np.allclose(base["pred"], expect)
    # 合成データでは、速度の指標一式（速度低下を含む）の方が平均を答えるだけより当たる
    mae = res[(res["scheme"] == "A_within") & (res["eval_set"] == "all")
              & (res["train_set"] == "rpe>=5")].set_index("condition")["mae"]
    assert mae["video_vbt"] < mae["mean_rpe"] and mae["imu_vbt"] < mae["mean_rpe"]
    # 基準は最良モデルの候補にしない・保存もしない。条件の意味を report.md に書く
    import joblib
    assert joblib.load(out / "best.pkl")["condition"] != "mean_rpe"
    assert not (out / "mean_rpe__mean.pkl").exists() and (out / "video_vbt__ridge.pkl").exists()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## 条件の説明" in report and "最後のレップの速度だけ" in report
    # RPE 5 未満のセットが無いデータでも、主結果の学習は RPE 5 以上。保存するモデルの予測も 5〜10 に収める（2026-12-16、監査 A4）
    assert "主結果は「学習: RPE 5 以上／評価: RPE 6 以上」" in report
    best = joblib.load(out / "best.pkl")
    assert best["train_min_rpe"] == 5.0 and best["pred_range"] == [5.0, 10.0]
    # MAE と差の 95 % 信頼区間（日を単位にしたブートストラップ。2026-11-28）: 主結果の各条件（いちばん良いモデル）
    ci = pd.read_csv(out / "mae_ci.csv")
    a_ci = ci[ci["scheme"] == "A_within"].set_index("condition")
    main_a = res[(res["scheme"] == "A_within") & (res["eval_set"] == a_ci["eval_set"].iloc[0])
                 & (res["train_set"] == a_ci["train_set"].iloc[0])]
    best_m = main_a.sort_values("mae").groupby("condition").head(1).set_index("condition")
    assert set(a_ci.index) == set(best_m.index) and np.allclose(a_ci.loc[best_m.index, "mae"], best_m["mae"])
    assert (a_ci["ci_low"] < a_ci["ci_high"]).all()
    dci = pd.read_csv(out / "mae_diff_ci.csv")
    vb = dci[(dci["scheme"] == "A_within") & (dci["condition"] == "video_vbt")
             & (dci["ref_condition"] == "mean_rpe")].iloc[0]
    assert vb["diff"] < 0 and np.isclose(vb["diff"], vb["mae"] - vb["ref_mae"])
    assert "## MAE の 95 % 信頼区間" in report
    # 分析計画（docs/分析計画.md §3・§4）の、前回の申告から当てる P（prev_e1rm）と時系列に沿った評価（2026-12-01）
    t = res[res["scheme"] == "T_timeseries"]
    assert set(zip(t["condition"], t["model"])) == {("video_lrv", "linear"), ("prev_e1rm", "epley"),
                                                    ("mean_rpe", "mean"), ("context", "linear"),
                                                    ("video_all", "ridge"), ("imu_lrv", "linear")}
    assert not (pred[pred["scheme"] == "T_timeseries"]["session_id"] == "SES001").any()    # 1 日目は当てない
    assert "prev_e1rm" in set(a["condition"])                                               # A にも出す
    assert "prev_e1rm" not in set(pred[pred["scheme"] == "B_loso"]["condition"]) | set(curves["condition"])
    assert not (out / "prev_e1rm__epley.pkl").exists()                                      # 学習しないので保存しない
    pc = pd.read_csv(out / "plan_comparisons.csv")
    assert list(pc[pc["scheme"] == "T_timeseries"]["comparison"]) == ["I − V", "V − M", "V − C", "F − V", "V − P"]
    assert (pc["wins"] + pc["losses"] + pc["ties"] == pc["n_units"]).all()
    # 区間は t 分布（判定に使う）と前の版のブートストラップを並べる（分析計画 §5。2026-12-13）
    assert {"ci_low", "ci_high", "se", "t_crit", "boot_ci_low", "boot_ci_high", "boot_judgment"} <= set(pc.columns)
    assert "前の版の区間（ブートストラップ）" in report
    assert {"wins", "losses", "ties"} <= set(dci.columns)
    assert "## 分析計画の比べ方" in report and "## T. 時系列に沿った評価" in report
    # 主な問いは I − V（分析計画 §1。2026-12-09 に V − P から入れ替えた）。表の印も I − V に付ける
    assert "I − V（主な問い）" in report and "V − P（主な問い）" not in report


def test_train_mean_baseline_predicts_training_mean():
    """比べる基準（mean_rpe）は特徴を使わず、学習データの RPE の平均を答える"""
    import train_rpe_model as trm
    train = pd.DataFrame({"rpe": [6.0, 7.0, 8.0, 9.0]})
    test = pd.DataFrame({"rpe": [5.0, 10.0]})
    res, use = trm.fit_predict("mean", [], train, test)
    assert use == [] and np.allclose(res[0], 7.5)
    assert trm.fit_predict("linear", [], train, test)[0] is None      # 列の無いふつうのモデルは今までどおり学習しない
    conds = trm.build_conditions(synthetic_features(), with_context=True)
    assert {"mean_rpe", "imu_lrv", "imu_vbt", "video_lrv", "video_vbt"} <= set(conds)
    assert conds["mean_rpe"]["baseline"] and "mean_rpe+ctx" not in conds


def test_curve_model_avoids_hgb_on_small_training_sets():
    """学習曲線は線形回帰（無ければリッジ）で描く。HGB は学習が 10 セット未満だと分けられず、平均を答えるだけになるため"""
    import train_rpe_model as trm
    assert trm.curve_model(["linear", "hgb"]) == "linear"          # context
    assert trm.curve_model(["ridge", "rf", "hgb"]) == "ridge"      # 特徴すべて
    assert trm.curve_model(["ridge", "hgb"]) == "ridge"            # --with-context の *+ctx
    assert trm.curve_model(["mean"]) == "mean"
    # 8 セット（本人の 2 セッション分ほど）。速いほど RPE が低い
    train = pd.DataFrame({"v": np.linspace(0.30, 0.60, 8)})
    train["rpe"] = 10 - 10 * (train["v"] - 0.30)
    test = pd.DataFrame({"v": [0.32, 0.58], "rpe": [9.8, 7.2]})
    hgb = trm.fit_predict("hgb", ["v"], train, test)[0][0]
    assert np.allclose(hgb, train["rpe"].mean())                   # 分けられず平均を答える
    ridge = trm.fit_predict(trm.curve_model(["ridge", "rf", "hgb"]), ["v"], train, test)[0][0]
    assert ridge[0] > ridge[1] + 1                                 # 速さの違いを拾う


def test_selection_scheme_prefers_within_person():
    """いちばん良いモデル（best.pkl・散布図）と特徴量重要度は、本人専用の評価（A）があれば A の成績で選ぶ。
    汎用の評価（B）を先にしていたが、協力者が 1 日ずつのうちは、B で本人を当てるモデルの学習が他の人の数セットだけになり、
    選ぶ意味がない（2026-12-10。S003 を入れて被験者が 3 人になり、B が動いて選び方が切り替わった）"""
    import train_rpe_model as trm
    assert trm.selection_scheme({"A_within", "B_loso", "T_timeseries"}) == "A_within"
    assert trm.selection_scheme(["B_loso", "T_timeseries"]) == "B_loso"        # A が無ければ B
    assert trm.selection_scheme({"T_timeseries"}) is None                      # 時系列だけのときは選ばない（今までどおり）
    assert trm.selection_scheme([]) is None


def test_train_compares_training_rpe_range(tmp_path):
    """RPE 5 未満の軽いセットがあると「全 RPE」と「RPE 5 以上だけ」の2通りで学習し、同じテストで比べる"""
    df = synthetic_features(seed=1)
    rng = np.random.default_rng(3)
    light = rng.random(len(df)) < 0.15                      # 15% を軽いセット（RPE 3〜4.5）にする
    df.loc[light, "rpe"] = rng.choice([3.0, 3.5, 4.0, 4.5], light.sum())
    df.loc[light, "pct_1rm"] = rng.uniform(45, 60, light.sum())
    for c in ("pose_first_rep_mcv_bl", "imu_first_rep_mcv_mps"):
        df.loc[light & df[c].notna(), c] += 0.25            # 軽いので速い
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)
    import os
    # 画面への出力を UTF-8 で受け取る（何もしないと端末の文字コードで出るので、日本語の行を確かめられない）
    r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                        "--output-dir", str(tmp_path / "models"), "--kmax", "2"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = next((tmp_path / "models").iterdir())
    res = pd.read_csv(out / "results.csv")
    assert set(res["train_set"]) == {"all", "rpe>=5"}
    assert set(res["eval_set"]) == {"all", "rpe>=6"}
    # テストに使うセットは学習の範囲によらず同じ（n が一致する）
    key = ["scheme", "condition", "model", "eval_set"]
    n = res.pivot_table(index=key, columns="train_set", values="n")
    assert (n["all"] == n["rpe>=5"]).all()
    # RPE 5 以上だけで学習したモデルは 5 未満を予測しない
    pred = pd.read_csv(out / "predictions.csv")
    assert pred.loc[pred["train_set"] == "rpe>=5", "pred"].min() >= 5.0
    curves = pd.read_csv(out / "curves.csv")
    assert {"all", "rpe>=5"} <= set(curves["train_set"])
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "学習データの範囲の比較" in report
    # 主結果（表・図・保存するモデル）は「RPE 5 以上だけで学習」（2026-11-17 ユーザー決定。RPE 4 以下は目安で付けていて、
    # 数字の違いに意味がないので学習に使わない）。「全 RPE で学習」は比較用の表に残る
    assert "主結果は「学習: RPE 5 以上／評価: RPE 6 以上」" in report
    assert "主結果（学習: RPE 5 以上／評価: RPE 6 以上）" in r.stdout
    assert "（学習: RPE 5 以上／評価: RPE 6 以上）" in report.split("## B. 汎用")[1].splitlines()[0]   # 表の見出しにも範囲
    import joblib
    import train_rpe_model as trm
    best = joblib.load(out / "best.pkl")
    # いちばん良いモデルは、汎用の評価（B）があっても本人専用の評価（A）の成績で選ぶ（2026-12-10。それまでは B があれば B）。
    # 比べる基準と、学習しない P は候補にしない。散布図の節にも、どの評価で選んだかを書く
    main = res[(res["scheme"] == "A_within") & (res["train_set"] == "rpe>=5") & (res["eval_set"] == "rpe>=6")
               & ~res["condition"].isin(["mean_rpe", "prev_e1rm"])].sort_values("mae").iloc[0]
    assert (best["condition"], best["model_name"]) == (main["condition"], main["model"])
    assert "A. 本人専用" in report.split("## 最良モデルの予測")[1].split("\n## ")[0]
    # 保存するモデルも RPE 5 以上のセットだけで学習し、5 未満は予測しない
    assert best["train_min_rpe"] == 5.0 and best["pred_range"] == [5.0, 10.0]
    full = trm.mark_unusable(pd.read_csv(csv))
    elig = trm.eligible(full, trm.build_conditions(full, False)["video_vbt"])
    assert joblib.load(out / "video_vbt__ridge.pkl")["n_train"] == int((elig["rpe"] >= 5).sum()) < len(elig)


def test_predict_keeps_predictions_in_the_trained_range():
    """
    保存したモデルで予測するとき（predict_rpe.py）も、評価のときと同じ範囲に収める。RPE 5 以上だけで学習したモデルは
    5 未満を予測しない（5 と出たら「5 以下」の意味）。範囲を持たない古いモデルは今までどおり、そのまま返す
    """
    import predict_rpe as pr

    class Fixed:
        def predict(self, X):
            return np.array([3.2, 7.0, 11.5])[:len(X)]

    df = pd.DataFrame({"v": [0.9, 0.5, 0.1], "rpe": [4.0, 7.0, 10.0]})
    new = {"model": Fixed(), "feature_cols": ["v"], "pred_range": [5.0, 10.0]}
    assert list(pr.predict_dataframe(new, df)["predicted_rpe"]) == [5.0, 7.0, 10.0]
    assert pr.predict_single(new, {"v": 0.9}) == 5.0
    old = {"model": Fixed(), "feature_cols": ["v"]}
    assert list(pr.predict_dataframe(old, df)["predicted_rpe"]) == [3.2, 7.0, 11.5]
    assert pr.predict_single(old, {"v": 0.9}) == 3.2


# ---------------------------------------------------------------------------
# MAE と、条件どうしの MAE の差の 95 % 信頼区間（日を単位にしたブートストラップ。2026-11-28）
# ---------------------------------------------------------------------------
def boot_pred(errors_by_day: dict, condition="x", rpe=7.0) -> pd.DataFrame:
    """日ごとの誤差のリストから、predictions.csv と同じ形の表を作る（予測 = 申告 ＋ 誤差。フォールド = 日）"""
    rows = []
    for day, errs in errors_by_day.items():
        for i, e in enumerate(errs):
            rows.append({"condition": condition, "subject_id": "S001", "session_id": day, "set_no": i + 1,
                         "fold": f"S001/{day}", "rpe": rpe, "pred": rpe + e})
    return pd.DataFrame(rows)


def test_mae_ci_resamples_days_not_sets():
    """同じ日のセットはまとめて選び直す（同じ日のセットは似るため）。1 日目は誤差 0、2 日目は誤差 2 の 10 セットずつなら、
    選び直した MAE は 0・1・2 のどれかなので、95 % 信頼区間は 0〜2（セットを 1 つずつ選び直すと 0.6〜1.4 くらいに狭く出る）"""
    import train_rpe_model as trm
    p = boot_pred({"SES001": [0.0] * 10, "SES002": [2.0] * 10})
    r = trm.mae_ci(p, n_boot=4000, seed=0)
    assert np.isclose(r["mae"], 1.0) and (r["n"], r["n_units"]) == (20, 2)
    assert np.isclose(r["ci_low"], 0.0) and np.isclose(r["ci_high"], 2.0)


def test_mae_diff_ci_is_paired_and_reproducible():
    """差は同じセットの予測どうしで比べる。同じ予測なら差は 0、はっきり良い条件なら区間は 0 をまたがない。
    片方にしか無いセットは使わない。同じ乱数の種なら同じ結果"""
    import train_rpe_model as trm
    rng = np.random.default_rng(0)
    days = {f"SES{d:03d}": list(rng.normal(0, 1.0, 3)) for d in range(1, 10)}
    ref = boot_pred(days, "ref")
    r = trm.mae_diff_ci(boot_pred(days, "x"), ref, n_boot=2000, seed=0)
    assert r["diff"] == 0.0 and r["ci_low"] == 0.0 and r["ci_high"] == 0.0
    good = boot_pred({d: [e * 0.2 for e in es] for d, es in days.items()}, "good")    # 誤差が 5 分の 1
    r = trm.mae_diff_ci(good, ref, n_boot=2000, seed=0)
    assert r["diff"] < 0 and r["ci_high"] < 0 and (r["n"], r["n_units"]) == (27, 9)
    assert trm.mae_diff_ci(good, ref, n_boot=2000, seed=0) == r             # 同じ種なら同じ
    r2 = trm.mae_diff_ci(good.iloc[1:], ref, n_boot=2000, seed=0)           # good に無いセットは ref からも外す
    assert r2["n"] == 26 and np.isclose(r2["ref_mae"], (ref.iloc[1:]["pred"] - ref.iloc[1:]["rpe"]).abs().mean())


def test_mae_diff_ci_counts_days_won_and_lost():
    """日ごとの勝ち負け（分析計画 §5。2026-12-01）: 両方で予測したセットだけで日ごとの MAE を比べ、左の当て方の方が
    小さい日・大きい日・同じ日を数える。計算の丸めでわずかに違うだけの日（誤差 0.7・0.1 と 0.4・0.4。どちらも MAE 0.4）は
    引き分け。片方にしか無い日は数えない。±1 以内の割合も同じセットで出す"""
    import train_rpe_model as trm
    x = boot_pred({"SES001": [0.0, 0.5], "SES002": [2.0, 2.0], "SES003": [0.7, 0.1], "SES004": [0.2, -0.2],
                   "SES005": [3.0]}, "x")
    ref = boot_pred({"SES001": [1.0, 1.0], "SES002": [1.0, -1.0], "SES003": [0.4, 0.4], "SES004": [0.5, 0.5],
                     "SES006": [0.0]}, "ref")
    r = trm.mae_diff_ci(x, ref, n_boot=500, seed=0)
    assert (r["wins"], r["losses"], r["ties"], r["n_units"]) == (2, 1, 1, 4)
    assert np.isclose(r["hit10"], 6 / 8) and np.isclose(r["ref_hit10"], 1.0)


# ---------------------------------------------------------------------------
# 分析計画（docs/分析計画.md。2026-11-29 確定）の §12 の 1（2026-12-01）: 前回の申告から 1RM を出して当てる方法（P）、
# 時系列に沿った評価、点数を付ける日の範囲、分析計画の比べ方の表
# ---------------------------------------------------------------------------
def p_set(date, weight, reps, rpe, planned=None, session=None, **extra) -> dict:
    """1 セット（重さ・実際に挙げた回数・予定の回数・RPE）。planned を省くと予定の回数 = 実際の回数"""
    return {"subject_id": "S001", "session_id": session or "SES" + date[-2:], "date": date, "set_no": 1,
            "weight_kg": weight, "reps_completed": reps, "reps_planned": reps if planned is None else planned,
            "rpe": rpe, **extra}


def test_prev_e1rm_uses_the_nearest_earlier_day_with_rpe6():
    """P（分析計画 §3）: 当てる日より前で RPE 6 以上のセットがあるいちばん近い日（前回）の、各セットの
    推定 1RM = 重さ × (1 + (回数 + (10 − RPE)) ÷ 30) の中央値から、予測 RPE = 10 − (30 × (推定 1RM ÷ 重さ − 1) − 回数)。
    5〜10 に収める。回数は実際に挙げた回数（無ければ予定の回数）、重さか回数が無いセットは当てない（NaN）。
    期待値は手で計算した: 前回（10/05）の推定 1RM は 117・120・130 で中央値 120（平均なら 122.3）"""
    import train_rpe_model as trm
    nan = np.nan
    train = pd.DataFrame([
        p_set("2026-10-01", 125, 5, 9.0),       # 古い日（推定 1RM 150）: 前回ではない
        p_set("2026-10-05", 90, 5, 6.0),        # 前回: 117
        p_set("2026-10-05", 100, 5, 9.0),       #       120
        p_set("2026-10-05", 104, 5, 7.5),       #       130
        p_set("2026-10-05", 150, 3, 5.0),       #       RPE 5 は使わない（使うと 190 が入る）
        p_set("2026-10-08", 100, 5, 5.0),       # RPE 6 以上のセットが無い日は前回にしない
        p_set("2026-10-12", 160, 5, 7.5),       # 当てる日より後の日（推定 1RM 200）は使わない
    ])
    test = pd.DataFrame([
        p_set("2026-10-10", 100, 5, 7.0),             # 10 − (30 × 0.2 − 5) = 9
        p_set("2026-10-10", 96, 6, 7.0),              # 10 − (30 × 0.25 − 6) = 8.5
        p_set("2026-10-10", 80, 5, 7.0),              # 10 − (30 × 0.5 − 5) = 0 → 5
        p_set("2026-10-10", 125, 3, 7.0),             # 10 − (30 × (−0.04) − 3) = 14.2 → 10
        p_set("2026-10-10", 100, nan, 7.0, planned=5),  # 実際の回数が無い → 予定の 5 回で 9
        p_set("2026-10-10", nan, 5, 7.0),             # 重さが無い → 当てない
    ])
    pred = trm.predict_prev_e1rm(train, test)
    assert np.allclose(pred[:5], [9.0, 8.5, 5.0, 10.0, 9.0]) and np.isnan(pred[5])
    # 評価の中で使う入口（fit_predict）でも同じ。学習の範囲が全 RPE（下限 1）でも、P は 5〜10 に収める
    res, _ = trm.fit_predict("epley", [], train, test, clip_lo=1.0)
    assert np.allclose(res[0][:5], [9.0, 8.5, 5.0, 10.0, 9.0])
    # 当てる日より前の日が無ければ当てない
    assert trm.predict_prev_e1rm(train, test.assign(date="2026-09-30")) is None
    assert trm.fit_predict("epley", [], train, test.assign(date="2026-09-30"))[0] is None


def timeseries_days() -> pd.DataFrame:
    """1 人・4 日（10/01・10/03・10/06・10/09）。1 日目の RPE 9 のセットは動画が使えない（足元が切れている）。
    動画・IMU の速度は、速いほど RPE が低い"""
    sets = {"2026-10-01": [(80, 5, 4.0), (90, 5, 5.0), (90, 5, 6.0), (100, 5, 9.0), (104, 5, 7.5)],
            "2026-10-03": [(100, 5, 8.0), (96, 6, 8.0), (110, 3, 9.0)],
            "2026-10-06": [(100, 5, 7.0), (105, 4, 8.5), (110, 3, 9.5)],
            "2026-10-09": [(95, 5, 6.0), (105, 5, 8.0), (110, 5, 9.0)]}
    rows = []
    for i, (date, ss) in enumerate(sets.items()):
        for j, (w, n, rpe) in enumerate(ss):
            v = 0.9 - 0.06 * rpe
            rows.append(p_set(date, w, n, rpe, session=f"SES{i + 1:03d}", set_no=j + 1, pct_1rm=w / 1.5,
                              pose_first_rep_mcv_bl=v + 0.1, pose_last_rep_mcv_bl=v, imu_first_rep_mcv_mps=1.2 * v + 0.1,
                              imu_last_rep_mcv_mps=1.2 * v, excl_imu="",
                              excl_video="足元が切れている" if (i, rpe) == (0, 9.0) else ""))
    return pd.DataFrame(rows)


def test_timeseries_trains_only_on_earlier_days():
    """時系列に沿った評価（分析計画 §4 の主）: 日を 1 日ずつ、その日より前のすべての日だけで学習して当てる（後の日は使わない。
    1 日目は当てない）。当て方は分析計画の 6 つで、モデルは計画で決めたもの。
    平均を答えるだけ（M）の予測は手で計算した: 学習 RPE 5 以上なら 10/03 は 1 日目の 5・6・9・7.5 の平均 6.875、
    10/06 は 1〜2 日目の平均 7.5（全 RPE なら 10/03 は 4 を入れた 6.3）。
    P は動画が使えないセットも前回のセットに使う（10/03 は 117・120・130 の中央値 120 から 9・8.5・10）。
    P は学習しないので、日を 1 つずつ外す評価（A）でも予測は同じ"""
    import train_rpe_model as trm
    df = timeseries_days()
    conds = trm.build_conditions(df, with_context=False)
    t = pd.DataFrame(trm.scheme_timeseries(df, conds, {"all": None, "rpe>=5": 5.0}, trm.Log()))
    assert set(t["scheme"]) == {"T_timeseries"}
    assert set(zip(t["condition"], t["model"])) == {("video_lrv", "linear"), ("prev_e1rm", "epley"),
                                                    ("mean_rpe", "mean"), ("context", "linear"),
                                                    ("video_all", "ridge"), ("imu_lrv", "linear")}
    assert "SES001" not in set(t["session_id"])                                   # 1 日目は当てない
    assert (t["fold"] == "S001/" + t["session_id"]).all()
    mean = t[(t["condition"] == "mean_rpe") & (t["train_set"] == "rpe>=5")].groupby("session_id")["pred"]
    assert np.allclose(mean.min()[["SES002", "SES003"]], [6.875, 7.5])
    assert np.allclose(mean.max()[["SES002", "SES003"]], [6.875, 7.5])
    mean_all = t[(t["condition"] == "mean_rpe") & (t["train_set"] == "all") & (t["session_id"] == "SES002")]
    assert np.allclose(mean_all["pred"], 6.3)
    p = t[(t["condition"] == "prev_e1rm") & (t["train_set"] == "rpe>=5")].sort_values(["session_id", "set_no"])
    assert np.allclose(p[p["session_id"] == "SES002"]["pred"], [9.0, 8.5, 10.0])
    a = pd.DataFrame(trm.scheme_within(df, conds, {"rpe>=5": 5.0}, 3, trm.Log()))
    pa = a[a["condition"] == "prev_e1rm"].sort_values(["session_id", "set_no"])
    assert list(pa["session_id"].unique()) == ["SES002", "SES003", "SES004"]       # A でも 1 日目は当てない
    assert np.allclose(pa["pred"], p["pred"])
    # 点数を付ける日を選ぶ（10/04〜10/08 → 10/06 だけ）。学習には範囲より前の日も使う
    df2 = trm.mark_scored(timeseries_days(), "2026-10-04", "2026-10-08")
    t2 = pd.DataFrame(trm.scheme_timeseries(df2, conds, {"rpe>=5": 5.0}, trm.Log()))
    assert set(t2["session_id"]) == {"SES003"}
    assert np.allclose(t2[t2["condition"] == "mean_rpe"]["pred"], 7.5)
    a2 = pd.DataFrame(trm.scheme_within(df2, conds, {"rpe>=5": 5.0}, 3, trm.Log()))
    assert set(a2["session_id"]) == {"SES003"}


def plan_pred(scheme, cond, model, error, train_set="rpe>=5") -> pd.DataFrame:
    """predictions.csv と同じ形の表（4 日 × 2 セット、誤差はどのセットも error）"""
    p = boot_pred({f"SES{d:03d}": [error, error] for d in range(2, 6)}, cond)
    return p.assign(scheme=scheme, model=model, train_set=train_set)


def test_plan_table_uses_the_models_fixed_in_the_plan():
    """分析計画の比べ方（§1・§5）: 主な問い I − V と副の問い（V − M・V − C・F − V・V − P）を、時系列に沿った評価（主）と
    日を 1 つずつ外す評価（副）の順に出す。モデルは計画で決めたもの（C は線形回帰、F はリッジ。もっと当たる hgb・rf が
    あっても選び直さない）。汎用の評価（B）と主結果でない学習の範囲は入れない"""
    import train_rpe_model as trm
    methods = [("video_lrv", "linear", 0.5), ("prev_e1rm", "epley", 1.0), ("mean_rpe", "mean", 1.2),
               ("context", "linear", 1.5), ("context", "hgb", 0.2), ("video_all", "ridge", 0.6),
               ("video_all", "rf", 0.1), ("imu_lrv", "linear", 0.4)]
    pred = pd.concat([plan_pred(sch, c, m, e) for sch in ("A_within", "T_timeseries") for c, m, e in methods]
                     + [plan_pred("B_loso", "video_lrv", "linear", 0.5), plan_pred("B_loso", "mean_rpe", "mean", 1.2),
                        plan_pred("T_timeseries", "video_lrv", "linear", 3.0, train_set="all")])
    t = trm.plan_table(pred, "rpe>=5", "rpe>=6", 6.0, n_boot=200, seed=0)
    assert list(t["scheme"].unique()) == ["T_timeseries", "A_within"]
    for sch in ("T_timeseries", "A_within"):
        r = t[t["scheme"] == sch]
        assert list(r["comparison"]) == ["I − V", "V − M", "V − C", "F − V", "V − P"]
        assert np.allclose(r["diff"], [-0.1, -0.7, -1.0, 0.1, -0.5])
    assert trm.PLAN_MAIN == "I − V"                       # 主な問い = PLAN_PAIRS の最初（2026-12-09）
    vp = t[(t["scheme"] == "T_timeseries") & (t["comparison"] == "V − P")].iloc[0]
    assert (vp["wins"], vp["losses"], vp["ties"], vp["n_units"], vp["n"]) == (4, 0, 0, 4, 8)
    assert (vp["model"], vp["ref_condition"], vp["ref_model"]) == ("linear", "prev_e1rm", "epley")


def test_train_scores_only_days_in_the_chosen_range(tmp_path):
    """--score-from / --score-to（その日を含む）: 点数を付けるのは範囲の日のセットだけ（どの評価でも）。
    学習には範囲より前の日も使う（時系列に沿った評価の 10/05 は 10/01〜10/04 で学習する）。
    --score-to より後に測った日は、どの評価の学習にも、保存するモデルにも使わない（2026-12-01 ユーザー「後の日を外す」。
    日を 1 つずつ外す評価の 10/05 は、10/09〜10/12 を使わず 10/01〜10/08 のほかの日で学習する）。
    日付の書き方が違う・始まりが終わりより後ならエラー"""
    df = synthetic_features(seed=3)
    df = df[df["subject_id"] == "S001"]                     # 本人の 12 日（2026-10-01〜10-12）
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)

    def run(*args):
        return subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                               "--output-dir", str(tmp_path / "models"), "--kmax", "2", *args],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    r = run("--score-from", "2026-10-05", "--score-to", "2026-10-08")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = next((tmp_path / "models").iterdir())
    pred = pd.read_csv(out / "predictions.csv")
    assert set(pred["session_id"]) == {"SES005", "SES006", "SES007", "SES008"}
    assert {"A_within", "T_timeseries"} <= set(pred["scheme"])
    m = pred[(pred["scheme"] == "T_timeseries") & (pred["condition"] == "mean_rpe") & (pred["session_id"] == "SES005")
             & (pred["train_set"] == "rpe>=5")]
    assert len(m) == 7 and np.allclose(m["pred"], df.loc[df["date"] < "2026-10-05", "rpe"].mean())
    # 分析計画 §12 の 3（2026-12-04）: report.md にコードの版・入力の SHA-256・引数と、§5 の判定を出す。点数を付けたのは 4 日なので
    # 判定しない。確かめに使う日（2026-12-14〜2027-01-10）の外の日なので、確証的分析の結論ではないと書く
    import hashlib
    report = (out / "report.md").read_text(encoding="utf-8")
    assert hashlib.sha256(csv.read_bytes()).hexdigest() in report
    assert "コードの版" in report and "--score-from 2026-10-05 --score-to 2026-10-08" in report
    import sklearn
    assert f"scikit-learn {sklearn.__version__}" in report and f"numpy {np.__version__}" in report
    assert "判定しない（比べた日が" in report and "確証的分析の結論ではない" in report
    pc = pd.read_csv(out / "plan_comparisons.csv").fillna("")
    j = pc[pc["scheme"] == "T_timeseries"].set_index("comparison")["judgment"]
    assert j["I − V"].startswith("判定しない") and j["V − P"].startswith("判定しない")
    # 判定は主な問い（I − V）を先に出す（2026-12-09）
    assert "主な問い（I − V" in report and "副の問い 4（V − P）" in report
    assert report.index("主な問い（I − V") < report.index("副の問い 4（V − P）")
    a5 = pred[(pred["scheme"] == "A_within") & (pred["condition"] == "mean_rpe") & (pred["session_id"] == "SES005")
              & (pred["train_set"] == "rpe>=5")]
    other = df[(df["date"] <= "2026-10-08") & (df["session_id"] != "SES005")]          # 10/09〜10/12 は入れない
    assert len(a5) == 7 and np.allclose(a5["pred"], other["rpe"].mean())
    import joblib
    assert joblib.load(out / "video_vbt__ridge.pkl")["n_train"] == 8 * 7                  # 保存するモデルも 10/08 まで
    curves = pd.read_csv(out / "curves.csv")
    d1 = curves[(curves["scheme"] == "D_personal_curve") & (curves["k"] == 1) & (curves["eval_set"] == "all")]
    assert len(d1) > 0 and (d1["n"] == 28).all()            # 学習曲線も範囲の 4 日 × 7 セットだけで点数を付ける
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "点数を付けた日: 2026-10-05〜2026-10-08" in report
    assert "2026-10-08 より後に測った 4 日・28 セットは使わない" in report
    bad = run("--score-from", "2026/10/05")
    assert bad.returncode != 0 and "YYYY-MM-DD" in bad.stderr
    assert run("--score-from", "2026-10-08", "--score-to", "2026-10-05").returncode != 0


# ---------------------------------------------------------------------------
# 学習に使えないセット（データの欠け・レップの取り違え）を外す（品質レポートと同じ基準）
# ---------------------------------------------------------------------------
def test_quality_marks_unusable_data():
    from quality_checks import check_set, exclusion_reasons
    import run_pipeline as rp
    ok = {"rpe": 8, "weight_kg": 90, "reps_completed": 8, "modality": "imu+video",
          "pose_available": True, "pose_n_reps_detected": 8, "pose_first_rep_mcv_bl": 0.4,
          "pose_ankle_y_max_norm": 0.8, "pose_shoulder_width_bl": 0.25, "pose_nan_ratio": 0.0,
          "pose_key_visibility_mean": 0.99, "pose_velocity_loss_pct": 20.0,
          "imu_n_samples": 6000, "imu_fs_hz": 100.0, "imu_az_median_g": 1.04,
          "imu_n_reps_detected": 8, "imu_first_rep_mcv_mps": 0.5, "imu_velocity_loss_mcv_pct": 22.0}
    assert exclusion_reasons(ok) == {"imu": [], "video": []} and check_set(ok) == []
    # IMU が 1 回取りこぼした → IMU だけ外す（動画は使う）
    r = exclusion_reasons(ok | {"imu_n_reps_detected": 7})
    assert r["imu"] and not r["video"]
    assert rp.excluded_from(ok | {"imu_n_reps_detected": 7}) == "IMU"
    # 回数は合っているが、最後のレップが 1 回目より 25 % 速い（ラックインを数えた）→ IMU を外す
    assert exclusion_reasons(ok | {"imu_velocity_loss_mcv_pct": -24.9})["imu"]
    # 送信が途中で止まった（IMU のレップ 0）→ IMU を外す
    assert exclusion_reasons(ok | {"imu_n_reps_detected": 0, "imu_first_rep_mcv_mps": None})["imu"]
    # 足元が切れている → 動画だけ外す
    r = exclusion_reasons(ok | {"pose_ankle_y_max_norm": 1.0})
    assert r["video"] and not r["imu"]
    assert rp.excluded_from(ok | {"pose_ankle_y_max_norm": 1.0, "imu_n_reps_detected": 7}) == "IMU・動画"
    # キーポイントの信頼度が低い・M5 の向きは要確認として出すだけ（学習には使う）
    low = ok | {"pose_key_visibility_mean": 0.5, "imu_az_median_g": 0.5}
    assert exclusion_reasons(low) == {"imu": [], "video": []} and len(check_set(low)) == 2
    # 動画だけの協力者には IMU の確認をしない
    vid = {k: v for k, v in ok.items() if not k.startswith("imu_")} | {"modality": "video"}
    assert exclusion_reasons(vid) == {"imu": [], "video": []}


def test_collection_summary_counts_usable_sets():
    """集まり具合は学習に使えるセットで数える。要確認が付いただけのセット（学習には使う）を数から落とさない"""
    import run_pipeline as rp
    ok = {"subject_id": "S001", "session_id": "SES001", "rpe": 6, "weight_kg": 90, "reps_completed": 8,
          "modality": "imu+video", "pose_available": True, "pose_n_reps_detected": 8, "pose_first_rep_mcv_bl": 0.4,
          "pose_ankle_y_max_norm": 0.8, "pose_shoulder_width_bl": 0.25, "pose_nan_ratio": 0.0,
          "pose_key_visibility_mean": 0.99, "pose_velocity_loss_pct": 20.0,
          "imu_n_samples": 6000, "imu_fs_hz": 100.0, "imu_az_median_g": 1.04,
          "imu_n_reps_detected": 8, "imu_first_rep_mcv_mps": 0.5, "imu_velocity_loss_mcv_pct": 22.0}
    rows = [ok | {"set_no": 1},
            ok | {"set_no": 2, "rpe": 8, "pose_other_person_frames": 8},     # 人が横切った: 要確認だけ（学習に使う）
            ok | {"set_no": 3, "rpe": 8, "imu_n_reps_detected": 7},          # IMU だけ外れる
            ok | {"set_no": 4, "rpe": 9, "pose_ankle_y_max_norm": 1.0}]      # 動画だけ外れる
    vid = ({k: v for k, v in ok.items() if not k.startswith("imu_")}
           | {"subject_id": "S003", "modality": "video", "set_no": 1, "rpe": 7})   # 動画だけの協力者
    df = pd.DataFrame(rows + [vid])
    df["excluded_from"] = [rp.excluded_from(r) for r in df.to_dict("records")]
    s = {x["subject_id"]: x for x in rp.collection_summary(df)}
    assert (s["S001"]["trials"], s["S001"]["video"], s["S001"]["imu"]) == (4, 3, 3)
    assert s["S001"]["rpe_dist"] == {6.0: 1, 8.0: 2}        # 動画が使える 3 セットの RPE
    assert (s["S003"]["video"], s["S003"]["imu"]) == (1, None)


def test_train_excludes_unusable_sets(tmp_path):
    """データが欠けているセットは、そのデータ（IMU / 動画）を使う条件の学習・テストから外す"""
    df = synthetic_features(seed=2)
    df["pose_available"] = True
    df["pose_n_reps_detected"] = df["reps_completed"]
    imu_rows = df["modality"] == "imu+video"
    df.loc[imu_rows, "imu_n_reps_detected"] = df.loc[imu_rows, "reps_completed"]
    s1 = df.index[df["subject_id"] == "S001"]
    bad_imu = [s1[0], s1[1]]                     # IMU の取りこぼし ／ ラックインを数えた
    df.loc[bad_imu[0], "imu_n_reps_detected"] = df.loc[bad_imu[0], "reps_completed"] + 1
    df.loc[bad_imu[1], "imu_velocity_loss_mcv_pct"] = -25.0
    bad_vid = [s1[2], df.index[df["subject_id"] == "S003"][0]]   # 足元が切れている ／ 骨格のレップ数が違う
    df.loc[bad_vid[0], "pose_ankle_y_max_norm"] = 1.0
    df.loc[bad_vid[1], "pose_n_reps_detected"] = df.loc[bad_vid[1], "reps_completed"] + 1
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)
    r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                        "--output-dir", str(tmp_path / "models"), "--kmax", "2"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = next((tmp_path / "models").iterdir())
    pred = pd.read_csv(out / "predictions.csv")
    ids = lambda idx: {(df.at[i, "subject_id"], df.at[i, "session_id"], int(df.at[i, "set_no"])) for i in idx}
    got = lambda p: set(zip(p["subject_id"], p["session_id"], p["set_no"].astype(int)))
    uses_imu = pred["condition"].str.contains("imu")
    uses_video = pred["condition"].str.contains("video")
    assert not got(pred[uses_imu]) & ids(bad_imu)            # IMU を使う条件には入らない
    assert not got(pred[uses_video]) & ids(bad_vid)          # 動画を使う条件には入らない
    assert ids(bad_imu) <= got(pred[pred["condition"] == "video_all"])   # 動画の条件には残る
    assert ids(bad_vid[:1]) <= got(pred[pred["condition"] == "imu_all"]) # IMU の条件には残る
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "学習から外したセット" in report and "足元が画面の下端で切れている" in report


# ---------------------------------------------------------------------------
# 切っていない動画・申告より多いしゃがみ・動画と IMU の時刻合わせ（2026-10-30）
# ---------------------------------------------------------------------------
def with_waiting_near_rack(kp, pre_s=20.0, post_s=6.0, fs=30.0):
    """切っていない動画: セットの前後に、ラックの近く（カメラに近い）で立っている時間を足す。
    近いので大きく写る（肩が高く、足首は画面の下端）"""
    first = kp.iloc[0]
    rng = np.random.default_rng(5)

    def near(n):
        rows = {}
        for name in COCO:
            rows[f"{name}_x"] = 0.5 + (first[f"{name}_x"] - 0.5) * 1.88 + rng.normal(0, 0.001, n)
            rows[f"{name}_y"] = 0.15 + (first[f"{name}_y"] - 0.25) * 1.88 + rng.normal(0, 0.001, n)
            rows[f"{name}_conf"] = np.full(n, 0.95)
        return pd.DataFrame(rows)

    out = pd.concat([near(int(pre_s * fs)), kp.drop(columns=["frame", "time_s"]), near(int(post_s * fs))],
                    ignore_index=True)
    out.insert(0, "time_s", np.arange(len(out)) / fs)
    out.insert(0, "frame", np.arange(len(out)))
    return out


def test_pose_untrimmed_video_uses_only_the_set():
    """切っていない動画（協力者・切り忘れ）でも、セットの区間だけで体の大きさ・足元・レップの区切りを出す
    （2026-10-24 set04 では 1 回目が待ち時間まで伸び、骨格の速度低下が 58 % になっていた）"""
    kp, _ = make_keypoints(n_reps=5)
    a = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5)
    b = ef.compute_pose_features(with_waiting_near_rack(kp), 720, 1280, 30.0, view="front", expected_reps=5)
    assert b["pose_n_reps_detected"] == 5
    assert max(r["descent_s"] for r in b["_pose_reps"]) < 2.0          # 1 回目が待ち時間まで伸びない
    assert abs(b["pose_first_rep_mcv_bl"] / a["pose_first_rep_mcv_bl"] - 1) < 0.05
    assert abs(b["pose_velocity_loss_pct"] - a["pose_velocity_loss_pct"]) < 3
    assert b["pose_ankle_y_max_norm"] < 0.97                            # 足元の確認もセットの区間だけ
    assert abs(b["_pose_reps"][0]["bottom_t_s"] - a["_pose_reps"][0]["bottom_t_s"] - 20.0) < 0.1


def test_pose_keeps_first_reps_when_more_than_reported():
    """申告より多くしゃがんでいたら、時刻順に最初の N 回を残す（RPE 10 で潰れた最後のレップを外す）"""
    kp, _ = make_keypoints(n_reps=6)
    full = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front")
    f = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5)
    assert f["pose_n_reps_detected"] == 5
    assert [r["bottom_t_s"] for r in f["_pose_reps"]] == [r["bottom_t_s"] for r in full["_pose_reps"][:5]]


def imu_with_walkout_and_rack(n_reps=5, lead=6.0, tail=4.0):
    """IMU（SPACE〜SPACE）: レップの前後に、歩き出し・ラックインの小さな上下動（4 cm）が入る"""
    imu, v_true, asc = make_imu(n_reps=n_reps, lead=lead, tail=tail)
    t = imu["timestamp_ms"].to_numpy() / 1000.0
    bump = lambda t0: 0.04 * np.exp(-((t - t0) / 0.3) ** 2)
    pos = bump(2.0) + bump(t[-1] - 1.5)
    imu["az_g"] += np.gradient(np.gradient(pos, t), t) / G
    return imu, asc


def test_sync_video_imu_and_take_imu_reps_from_video(tmp_path):
    """切った動画（1 回目の 1 秒前から）と IMU（6 秒前から）のずれ 5 秒を波形で求め、
    IMU のレップを動画のレップ区間で取る。ファイルの日時は使わない（LINE で保存した動画でもよい）"""
    kp, asc = make_keypoints(n_reps=5, lead=1.0, tail=1.0)
    imu, _ = imu_with_walkout_and_rack()
    sync = ef.sync_video_imu(kp, 720, 1280, 30.0, imu)
    assert abs(sync["sync_offset_s"] - 5.0) < 0.05
    assert sync["sync_r"] >= ef.SYNC_R_MIN and sync["sync_margin"] >= ef.SYNC_MARGIN_MIN

    # 1 試技の通し: 骨格 → 時刻合わせ → IMU のレップは動画の区間で
    (tmp_path / "pose").mkdir()
    (tmp_path / "imu").mkdir()
    kp.to_csv(tmp_path / "pose" / "set01_yolo_keypoints.csv", index=False)
    (tmp_path / "pose" / "set01_yolo_info.json").write_text(
        json.dumps({"width": 720, "height": 1280, "fps": 30.0}), encoding="utf-8")
    imu.to_csv(tmp_path / "imu" / "set01_BAR.csv", index=False)
    meta = {"session_id": "SES001", "subject_id": "S999", "date": "2026-11-01",
            "sets": [{"set_no": 1, "reps_completed": 5, "rpe": 8, "weight_kg": 100}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    f = ef.extract_one_trial(tmp_path / "imu" / "set01_BAR.csv", tmp_path / "pose" / "set01_yolo_keypoints.csv",
                             tmp_path / "meta.json", 1)
    assert f["imu_rep_source"] == "video" and f["imu_n_reps_detected"] == 5
    assert abs(f["sync_offset_s"] - 5.0) < 0.05
    true_mcv = 0.45 / asc[0]
    assert abs(f["imu_first_rep_mcv_mps"] - true_mcv) / true_mcv < 0.15
    # 各レップの IMU の上昇ピークは、動画のそのレップの区間（IMU の時刻に直したもの）の中にある
    for rv, ri in zip(f["_pose_reps"], f["_imu_reps"]):
        assert rv["bottom_t_s"] + 5.0 - 0.3 <= ri["peak_t_s"] <= rv["end_t_s"] + 5.0 + 0.3


def test_imu_falls_back_when_video_does_not_match():
    """動画が別のセットのもの（回数・リズムが違う）なら時刻合わせを使わず、IMU だけで数える"""
    kp, _ = make_keypoints(n_reps=3, lead=1.0, tail=1.0, descent=0.8, rest=2.0)
    imu, _ = imu_with_walkout_and_rack(n_reps=5)
    sync = ef.sync_video_imu(kp, 720, 1280, 30.0, imu)
    ok = (sync.get("sync_r") or 0) >= ef.SYNC_R_MIN and (sync.get("sync_margin") or 0) >= ef.SYNC_MARGIN_MIN
    assert not ok


def test_quality_notes_failed_sync_without_excluding():
    """時刻合わせが不確かで IMU だけで数えたセットは、要確認として出すが学習からは外さない"""
    from quality_checks import check_set, exclusion_reasons
    row = {"rpe": 8, "weight_kg": 90, "reps_completed": 5, "modality": "imu+video", "pose_available": True,
           "pose_n_reps_detected": 5, "pose_first_rep_mcv_bl": 0.4, "imu_n_reps_detected": 5,
           "imu_first_rep_mcv_mps": 0.5, "imu_rep_source": "imu", "sync_r": 0.42, "sync_margin": 0.01}
    assert any("時刻合わせ" in i.text and not i.exclude for i in check_set(row))
    assert exclusion_reasons(row) == {"imu": [], "video": []}


def with_passerby(kp, t0=1.0, dur=0.47, shoulder_conf=0.9, hip_y=0.5):
    """カメラの前を人が横切る（2026-10-29 set01・10-20 set02 と同じ形）: dur 秒だけ追跡がカメラの近くの人に移る。
    その人の肩は画面の最上部、腰は hip_y、足首は画面の下端（信頼度 0）。最後の 2 コマは肩が見えず腰だけ残る。
    shoulder_conf を 0.3 未満にすると、肩が見えず腰・膝だけ見える横切り（10/20 set02）"""
    out = kp.copy()
    idx = np.where((out["time_s"] >= t0) & (out["time_s"] < t0 + dur))[0]
    rng = np.random.default_rng(7)
    for name in COCO:
        part = name.split("_")[-1]
        y = {"shoulder": 0.04, "hip": hip_y, "knee": 0.75, "ankle": 0.98}.get(part, 0.02)
        conf = {"shoulder": shoulder_conf, "hip": 0.8, "knee": 0.5, "ankle": 0.0}.get(part, 0.3)
        out.loc[idx, f"{name}_x"] = (0.75 if name.startswith("left") else 0.45) + rng.normal(0, 0.02, len(idx))
        out.loc[idx, f"{name}_y"] = y + rng.normal(0, 0.01, len(idx))
        out.loc[idx, f"{name}_conf"] = conf
    for c in ("left_shoulder_conf", "right_shoulder_conf"):
        out.loc[idx[-2:], c] = 0.1
    return out, idx


def test_pose_ignores_frames_tracking_a_passerby():
    """追跡が横切った人に移ったコマ（腰・足首も）を使わない。本人の速い動きのコマは弾かない。
    横切った人の足首で「足元切れ」と誤判定しない（10/20 set02 で発生）"""
    kp, _ = make_keypoints(n_reps=5)
    assert not ef._other_person_frames(kp, 720, 1280, 30.0).any()        # しゃがみの速い動きは弾かない
    bad, idx = with_passerby(kp)
    other = ef._other_person_frames(bad, 720, 1280, 30.0)
    assert set(np.where(other)[0]) == set(idx)                            # 肩が見えない最後の 2 コマも
    a = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5)
    b = ef.compute_pose_features(bad, 720, 1280, 30.0, view="front", expected_reps=5)
    assert b["pose_other_person_frames"] == len(idx)
    assert b["pose_n_reps_detected"] == 5
    assert abs(b["pose_first_rep_mcv_bl"] / a["pose_first_rep_mcv_bl"] - 1) < 0.03
    assert abs(b["pose_mean_depth_bl"] / a["pose_mean_depth_bl"] - 1) < 0.03
    assert b["pose_ankle_y_max_norm"] < 0.97
    from quality_checks import check_set
    row = {"rpe": 8, "weight_kg": 90, "reps_completed": 5, "modality": "video", **b}
    assert any("別の人" in i.text and not i.exclude for i in check_set(row))


def test_pose_passerby_seen_only_by_hips():
    """横切った人の肩が見えず腰・膝だけ見える（10/20 set02 と同じ形）ときも、そのコマを使わない"""
    kp, _ = make_keypoints(n_reps=5)
    bad, idx = with_passerby(kp, shoulder_conf=0.02, hip_y=0.38)
    assert set(np.where(ef._other_person_frames(bad, 720, 1280, 30.0))[0]) == set(idx)
    b = ef.compute_pose_features(bad, 720, 1280, 30.0, view="front", expected_reps=5)
    assert b["pose_other_person_frames"] == len(idx)
    assert b["pose_ankle_y_max_norm"] < 0.97


def test_pose_left_right_swap_is_not_another_person():
    """本人の肩・腰の左右のラベルが入れ替わっただけのコマ（10/29 set04 に 1 コマずつ 2 回）は別の人としない"""
    kp, _ = make_keypoints(n_reps=5)
    sw = kp.copy()
    idx = np.where((sw["time_s"] >= 2.0) & (sw["time_s"] < 2.5))[0]
    for part in ("shoulder", "hip"):
        for c in ("x", "y", "conf"):
            cols = [f"left_{part}_{c}", f"right_{part}_{c}"]
            sw.loc[idx, cols] = sw.loc[idx, cols[::-1]].to_numpy()
    assert not ef._other_person_frames(sw, 720, 1280, 30.0).any()


# ---------------------------------------------------------------------------
# レップの中で骨格が 0.3 秒より長く続けて取れなかったことを知らせる（2026-11-28）
# ---------------------------------------------------------------------------
def with_lost_frames(kp, t0, dur):
    """t0 秒から dur 秒だけ、全部の点の信頼度を下げる（人を検出できないコマ）。戻り値: 下げたコマ数"""
    out = kp.copy()
    idx = (out["time_s"] >= t0) & (out["time_s"] < t0 + dur)
    out.loc[idx, [c for c in out.columns if c.endswith("_conf")]] = 0.05
    return out, int(idx.sum())


def test_pose_reports_long_gap_inside_a_rep():
    """2 回目の底から上がり始め（6.0〜6.6 秒）に骨格が取れない → 2 回目に 0.6 秒の欠け。要確認として出すが、学習には使う"""
    from quality_checks import check_set, exclusion_reasons
    kp, _ = make_keypoints(n_reps=3)
    bad, n = with_lost_frames(kp, 6.0, 0.6)
    f = ef.compute_pose_features(bad, 720, 1280, 30.0, view="front", expected_reps=3)
    assert f["pose_n_reps_detected"] == 3
    assert abs(f["pose_max_gap_in_rep_s"] - n / 30.0) < 1.5 / 30.0
    assert f["pose_max_gap_rep"] == 2
    assert f["_pose_reps"][1]["gap_s"] == pytest.approx(f["pose_max_gap_in_rep_s"], abs=1e-3)
    assert f["_pose_reps"][0]["gap_s"] == 0.0 and f["_pose_reps"][2]["gap_s"] == 0.0
    row = {"rpe": 8, "weight_kg": 90, "reps_completed": 3, "modality": "video", **f}
    gap_issues = [i for i in check_set(row) if "取れなかった" in i.text]
    assert len(gap_issues) == 1 and not gap_issues[0].exclude and "2 回目" in gap_issues[0].text
    assert exclusion_reasons(row) == {"imu": [], "video": []}


@pytest.mark.parametrize("t0, dur", [(6.2, 0.2),     # 0.3 秒以下: 直線でつなぐ
                                     (0.5, 1.0)])    # レップの外（1 回目の前に立っている間）
def test_pose_no_gap_report_for_short_or_outside_gaps(t0, dur):
    """0.3 秒以下の欠けと、レップの外の長い欠けは知らせない"""
    from quality_checks import check_set
    kp, _ = make_keypoints(n_reps=3)
    bad, _ = with_lost_frames(kp, t0, dur)
    f = ef.compute_pose_features(bad, 720, 1280, 30.0, view="front", expected_reps=3)
    assert f["pose_n_reps_detected"] == 3
    assert f["pose_max_gap_in_rep_s"] == 0.0
    assert f["pose_max_gap_rep"] is None
    row = {"rpe": 8, "weight_kg": 90, "reps_completed": 3, "modality": "video", **f}
    assert not any("取れなかった" in i.text for i in check_set(row))


def test_pose_gap_keys_exist_when_pose_is_missing():
    """骨格が無いセットでも列はそろえる（集計の列がセットによって変わらないように）"""
    f = ef.compute_pose_features(None)
    assert "pose_max_gap_in_rep_s" in f and f["pose_max_gap_in_rep_s"] is None
    assert "pose_max_gap_rep" in f and f["pose_max_gap_rep"] is None


# ---------------------------------------------------------------------------
# コマの間隔が一定でない動画（Android に多い。CLAUDE.md §7 の 15）: コマの再生時刻で並べ直す（2026-11-28）
# ---------------------------------------------------------------------------
def with_frame_times(kp, pts):
    """pose_extract_yolo.py（2026-11-28 から）と同じく、各コマの再生時刻 pts_s を time_s の後ろに足す"""
    out = kp.copy()
    out.insert(2, "pts_s", np.round(pts, 5))
    return out


def as_uneven_video(kp, keep):
    """30 fps で撮った kp のうち keep のコマだけが残った動画。OpenCV のフレームレートは平均（コマ数 ÷ 長さ）になり、
    古い計算は「コマ番号 ÷ その値」を時刻にしていた。戻り値: (keypoints, OpenCV が返すフレームレート)"""
    pts = kp["time_s"].to_numpy()[keep]
    sub = kp[keep].reset_index(drop=True)
    fps_avg = len(sub) / (pts[-1] - pts[0] + 1 / 30.0)
    sub["frame"] = np.arange(len(sub))
    sub["time_s"] = np.round(sub["frame"] / fps_avg, 4)
    return with_frame_times(sub, pts), fps_avg


def half_rate_after_middle(n):
    """前半は 30 fps、後半は 1 コマおき（15 fps）に残す（暗い所で Android がコマを落とすなど）"""
    keep = np.ones(n, dtype=bool)
    keep[n // 2:][1::2] = False
    return keep


def test_even_frame_times_with_one_odd_interval_are_left_as_they_are():
    """今の iPhone → LINE の動画（30.000 fps で、1 本に 1 か所だけ間隔がずれる）は何も変えない"""
    kp, _ = make_keypoints(n_reps=3)
    pts = kp["time_s"].to_numpy().copy()
    pts[150:] += 0.5 / 30.0                                  # 150 コマ目の前だけ間隔が 1.5 倍
    kpt = with_frame_times(kp, pts)
    out, fps, info = ef.regularize_frame_times(kpt, 29.95)
    assert out is kpt and fps == 29.95
    assert info["pose_frame_resampled"] is False
    assert 0 < info["pose_frame_irregular_pct"] < 1.0
    a = ef.compute_pose_features(kp, 720, 1280, 29.95, view="front", expected_reps=3)
    b = ef.compute_pose_features(out, 720, 1280, fps, view="front", expected_reps=3)
    assert a == b


UNKNOWN_FRAMES = {"pose_frame_irregular_pct": None, "pose_frame_max_interval_s": None, "pose_frame_resampled": None}


def test_frame_times_unknown_for_old_csv():
    """コマの時刻（pts_s）の無い古い CSV は何も変えず、分からないとだけ残す"""
    kp, _ = make_keypoints(n_reps=2)
    out, fps, info = ef.regularize_frame_times(kp, 30.0)
    assert out is kp and fps == 30.0
    assert info == UNKNOWN_FRAMES


def test_uneven_frame_times_are_resampled_and_velocity_stays_right():
    """前半 30 fps・後半 15 fps の動画。コマの時刻で並べ直すと、速度・速度低下・レップの時刻が 30 fps の動画と同じになる。
    並べ直さない（コマ番号 ÷ 平均のフレームレート）と、前半の速度は遅く・後半は速く出て、速度低下が大きくずれる。
    底で止まらない動き（pause=0）にする: 底で 0.2 秒止まると、その中のどこを「いちばん低い所」と取るかで上昇時間が
    0.13 秒変わり（コマの間隔が一定の 15 fps の動画でも同じ）、並べ直しの良し悪しと区別できないため"""
    kp, _ = make_keypoints(n_reps=5, pause=0.0)
    vfr, fps_avg = as_uneven_video(kp, half_rate_after_middle(len(kp)))
    true = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5)
    naive = ef.compute_pose_features(vfr, 720, 1280, fps_avg, view="front", expected_reps=5)
    out, fps, info = ef.regularize_frame_times(vfr, fps_avg)
    assert info["pose_frame_resampled"] is True and info["pose_frame_irregular_pct"] > 1.0
    assert fps == pytest.approx(30.0, rel=1e-3)
    fixed = ef.compute_pose_features(out, 720, 1280, fps, view="front", expected_reps=5)
    assert fixed["pose_n_reps_detected"] == 5
    assert abs(fixed["pose_first_rep_mcv_bl"] / true["pose_first_rep_mcv_bl"] - 1) < 0.03
    assert abs(fixed["pose_last_rep_mcv_bl"] / true["pose_last_rep_mcv_bl"] - 1) < 0.05
    assert abs(fixed["pose_velocity_loss_pct"] - true["pose_velocity_loss_pct"]) < 3.0
    for a, b in zip(fixed["_pose_reps"], true["_pose_reps"]):
        assert abs(a["bottom_t_s"] - b["bottom_t_s"]) < 1.5 / 30.0
    assert naive["pose_velocity_loss_pct"] is None or \
        abs(naive["pose_velocity_loss_pct"] - true["pose_velocity_loss_pct"]) > 15.0


def test_frozen_stretch_is_resampled_and_left_empty():
    """30 fps の動画で、2 回目の底の 0.6 秒のコマが抜けた（動画が止まった）。古い計算では抜けた 0.6 秒が 1 コマ分に縮む。
    並べ直すと後のレップの時刻は合い、抜けた所は埋めずに欠けとして知らせる"""
    kp, _ = make_keypoints(n_reps=3)
    t = kp["time_s"].to_numpy()
    vfr, fps_avg = as_uneven_video(kp, ~((t > 6.0) & (t < 6.6)))
    out, fps, info = ef.regularize_frame_times(vfr, fps_avg)
    assert info["pose_frame_resampled"] is True
    assert fps == pytest.approx(30.0, rel=1e-3)
    tg = out["time_s"].to_numpy()
    assert out.loc[(tg > 6.03) & (tg < 6.57), "left_shoulder_y"].isna().all()
    assert out.loc[tg < 5.95, "left_shoulder_y"].notna().all()
    f = ef.compute_pose_features(out, 720, 1280, fps, view="front", expected_reps=3)
    true = ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=3)
    assert f["pose_max_gap_rep"] == 2 and f["pose_max_gap_in_rep_s"] > 0.4
    assert abs(f["_pose_reps"][2]["bottom_t_s"] - true["_pose_reps"][2]["bottom_t_s"]) < 1.5 / 30.0


def test_read_frame_times_follows_dropped_frames(tmp_path):
    """コマの時刻は OpenCV の CAP_PROP_POS_MSEC（grab した直後は今のコマの時刻）。ffmpeg で 10 コマに 3 コマ抜いた動画で確かめる"""
    import shutil
    ff = shutil.which("ffmpeg")
    if ff is None:
        pytest.skip("ffmpeg が無い")
    src, out = tmp_path / "cfr.mp4", tmp_path / "vfr.mp4"
    subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=30",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    subprocess.run([ff, "-y", "-v", "error", "-i", str(src), "-vf", r"select='not(between(mod(n\,10)\,3\,5))'",
                    "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", str(out)], check=True)
    t = ef.read_frame_times(out)
    kept = [i for i in range(60) if not 3 <= i % 10 <= 5]
    assert len(t) == len(kept)
    assert np.allclose(t - t[0], np.array(kept) / 30.0, atol=1e-3)


def test_read_pose_applies_frame_times(tmp_path):
    """特徴量・正面の比較・時刻合わせの確認図は同じ読み方（read_pose）。pts_s の無い古い CSV はそのまま"""
    kp, _ = make_keypoints(n_reps=3)
    vfr, fps_avg = as_uneven_video(kp, half_rate_after_middle(len(kp)))
    pose = tmp_path / "pose"
    pose.mkdir()
    for name, df, fps in (("set01", kp, 30.0), ("set02", vfr, fps_avg)):
        df.to_csv(pose / f"{name}_yolo_keypoints.csv", index=False)
        (pose / f"{name}_yolo_info.json").write_text(
            json.dumps({"width": 720, "height": 1280, "fps": fps}), encoding="utf-8")
    d1, w, h, f1, i1 = ef.read_pose(pose / "set01_yolo_keypoints.csv")
    assert (w, h, f1) == (720, 1280, 30.0) and len(d1) == len(kp)
    assert i1 == UNKNOWN_FRAMES
    d2, w, h, f2, i2 = ef.read_pose(pose / "set02_yolo_keypoints.csv")
    assert i2["pose_frame_resampled"] is True and f2 == pytest.approx(30.0, rel=1e-3)
    assert i2["pose_frame_max_interval_s"] == pytest.approx(2 / 30.0, abs=1e-3)
    assert abs(len(d2) - len(kp)) <= 1
    d0, w0, h0, f0, i0 = ef.read_pose(None)
    assert d0 is None and i0 == UNKNOWN_FRAMES


def test_add_frame_times_to_existing_pose_csv(tmp_path):
    """骨格推定をやり直さずに、古い骨格の CSV にコマの時刻（pts_s）を足す。座標・信頼度は変えない。
    2 回目は何もしない。コマ数が CSV の行数と違えば足さない"""
    import shutil
    ff = shutil.which("ffmpeg")
    if ff is None:
        pytest.skip("ffmpeg が無い")
    pytest.importorskip("ultralytics")
    import pose_extract_yolo as px
    vdir, pose = tmp_path / "videos", tmp_path / "pose"
    vdir.mkdir()
    pose.mkdir()
    subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=30",
                    "-vf", r"select='not(between(mod(n\,10)\,3\,5))'", "-fps_mode", "passthrough",
                    "-pix_fmt", "yuv420p", str(vdir / "set01.mp4")], check=True)
    kept = [i for i in range(60) if not 3 <= i % 10 <= 5]          # 60 コマのうち 42 コマが残る
    kp, _ = make_keypoints(n_reps=1)
    kp.iloc[:len(kept)].to_csv(pose / "set01_yolo_keypoints.csv", index=False)
    before = pd.read_csv(pose / "set01_yolo_keypoints.csv")
    msg = px.add_frame_times(vdir / "set01.mp4", pose)
    after = pd.read_csv(pose / "set01_yolo_keypoints.csv")
    cols = list(after.columns)
    assert cols.index("pts_s") == cols.index("time_s") + 1
    pd.testing.assert_frame_equal(after.drop(columns="pts_s"), before)
    assert np.allclose(after["pts_s"] - after["pts_s"][0], np.array(kept) / 30.0, atol=1e-3)
    assert "並べ直す" in msg
    assert px.add_frame_times(vdir / "set01.mp4", pose) == "済み"
    shutil.copy(vdir / "set01.mp4", vdir / "set02.mp4")
    kp.iloc[:30].to_csv(pose / "set02_yolo_keypoints.csv", index=False)
    msg2 = px.add_frame_times(vdir / "set02.mp4", pose)
    assert "足さない" in msg2 and "pts_s" not in pd.read_csv(pose / "set02_yolo_keypoints.csv").columns


def test_add_frame_times_keeps_the_text_of_other_columns(tmp_path):
    """コマの時刻を足しても、ほかの列は文字のまま残る（行末の CRLF も）。pandas の既定の読み込みは値によって最後の桁を違えるので、
    読んでから書き直すとその値の文字が変わる（実データの S001 SES003 set04 の右目の信頼度 2.0816274627577513e-05 で起きた。2026-11-28）"""
    import shutil
    ff = shutil.which("ffmpeg")
    if ff is None:
        pytest.skip("ffmpeg が無い")
    pytest.importorskip("ultralytics")
    import pose_extract_yolo as px
    vdir, pose = tmp_path / "videos", tmp_path / "pose"
    vdir.mkdir()
    pose.mkdir()
    subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=30",
                    "-pix_fmt", "yuv420p", str(vdir / "set01.mp4")], check=True)
    kp, _ = make_keypoints(n_reps=1)
    lines = kp.iloc[:30].to_csv(index=False, lineterminator="\r\n").splitlines(keepends=True)
    hdr = lines[0].rstrip("\r\n").split(",")
    j = max(i for i, c in enumerate(hdr) if c.endswith("_conf"))
    fields = lines[5].rstrip("\r\n").split(",")
    fields[j] = "2.0816274627577513e-05"
    lines[5] = ",".join(fields) + "\r\n"
    original = "".join(lines)
    csv = pose / "set01_yolo_keypoints.csv"
    csv.write_bytes(original.encode("utf-8"))
    msg = px.add_frame_times(vdir / "set01.mp4", pose)
    assert msg.startswith("足した"), msg
    new = csv.read_bytes().decode("utf-8").splitlines(keepends=True)
    at = new[0].rstrip("\r\n").split(",").index("pts_s")

    def without_pts(line):
        body = line.rstrip("\r\n")
        f = body.split(",")
        del f[at]
        return ",".join(f) + line[len(body):]
    assert "".join(without_pts(ln) for ln in new) == original


def test_trial_with_uneven_frame_times_syncs_and_reports(tmp_path):
    """コマの間隔が一定でない動画（前半 30 fps・後半 15 fps）でも、1 試技の通しで時刻合わせが合い、
    IMU のレップを動画のレップ区間で取れる。並べ直したことは特徴量に残り、品質レポートで知らせる（学習には使う）"""
    from quality_checks import check_set, exclusion_reasons
    kp, _ = make_keypoints(n_reps=5, lead=1.0, tail=1.0)
    vfr, fps_avg = as_uneven_video(kp, half_rate_after_middle(len(kp)))
    imu, _ = imu_with_walkout_and_rack()
    (tmp_path / "pose").mkdir()
    (tmp_path / "imu").mkdir()
    vfr.to_csv(tmp_path / "pose" / "set01_yolo_keypoints.csv", index=False)
    (tmp_path / "pose" / "set01_yolo_info.json").write_text(
        json.dumps({"width": 720, "height": 1280, "fps": fps_avg}), encoding="utf-8")
    imu.to_csv(tmp_path / "imu" / "set01_BAR.csv", index=False)
    meta = {"session_id": "SES001", "subject_id": "S999", "date": "2026-11-01",
            "sets": [{"set_no": 1, "reps_completed": 5, "rpe": 8, "weight_kg": 100}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    f = ef.extract_one_trial(tmp_path / "imu" / "set01_BAR.csv", tmp_path / "pose" / "set01_yolo_keypoints.csv",
                             tmp_path / "meta.json", 1)
    assert f["pose_frame_resampled"] is True and f["pose_frame_irregular_pct"] > 1.0
    assert f["imu_rep_source"] == "video" and f["imu_n_reps_detected"] == 5
    assert abs(f["sync_offset_s"] - 5.0) < 0.05
    assert any("コマの間隔" in i.text and not i.exclude for i in check_set(f))
    assert exclusion_reasons(f) == {"imu": [], "video": []}
    assert not any("コマの間隔" in i.text for i in check_set({**f, "pose_frame_resampled": False}))


def test_quality_notes_imu_without_still_period():
    """IMU に静止区間がないセットは要確認として出すが、学習からは外さない（2026-10-31 ユーザー判断）"""
    from quality_checks import check_set, exclusion_reasons
    row = {"rpe": 9, "weight_kg": 160, "reps_completed": 1, "modality": "imu+video", "pose_available": True,
           "pose_n_reps_detected": 1, "pose_first_rep_mcv_bl": 0.3, "imu_n_reps_detected": 1,
           "imu_first_rep_mcv_mps": 0.3, "imu_rep_source": "video", "imu_n_still": 0}
    assert any("静止区間" in i.text and not i.exclude for i in check_set(row))
    assert exclusion_reasons(row) == {"imu": [], "video": []}
    assert not any("静止区間" in i.text for i in check_set({**row, "imu_n_still": 2}))


# ---------------------------------------------------------------------------
# IMU の時刻は M5 の時計で・動画と IMU のレップ単位の比較（2026-10-31）
# ---------------------------------------------------------------------------
def m5_like_receive(imu):
    """実機のような受信: M5 の時計（boot_ms）は 10 ms ごと。PC の受信時刻は Wi-Fi で揺れ、
    遅れが 0.9 ms ずつ増えて 10 個ごとに戻る（間隔 10.9 ms × 9 + 1.9 ms → 中央値では 92 Hz に見える）。
    2 秒ごとに 4 個欠ける"""
    out = imu.copy()
    k = np.arange(len(out))
    out.insert(1, "boot_ms", 123456 + k * 10)
    out["timestamp_ms"] = out["timestamp_ms"] + (k % 10) * 0.9
    return out[(k % 200) < 196].reset_index(drop=True)


def test_imu_uses_device_clock_not_receive_time():
    """受信時刻の揺れ・欠けがあっても、M5 の時計で測れば速度・上昇時間は変わらない
    （受信間隔の中央値を時間刻みにしていた頃は、実データで速度がセットごとに −15〜+11 % ずれていた）"""
    imu, _, asc = make_imu(n_reps=5)
    clean = ef.compute_imu_features(imu)
    got = ef.compute_imu_features(m5_like_receive(imu))
    assert got["imu_n_reps_detected"] == 5
    assert abs(got["imu_first_rep_mcv_mps"] / clean["imu_first_rep_mcv_mps"] - 1) < 0.02
    assert abs(got["imu_last_rep_mcv_mps"] / clean["imu_last_rep_mcv_mps"] - 1) < 0.02
    assert abs(got["imu_first_rep_concentric_s"] - clean["imu_first_rep_concentric_s"]) < 0.03
    assert 97.0 < got["imu_fs_hz"] < 99.0                     # 受信レート: 2 % 欠けた分だけ下がる
    assert got["imu_n_still"] >= 1                            # 1 回目の前に立っている時間がある
    assert abs(got["_imu_reps"][0]["peak_t_s"] - clean["_imu_reps"][0]["peak_t_s"]) < 0.03   # 時刻の基準は同じ


def test_compare_video_imu_agrees_on_true_scale():
    """肩の上下動とバーが同じ動き・換算の倍率も正しいなら、動画と IMU の MCV・上昇時間は一致する。
    身長を 10 % 大きく入れると、動画の MCV も 10 % 大きく出る（倍率のずれがそのまま出る）"""
    import compare_video_imu as cv
    kp, asc = make_keypoints(n_reps=5, lead=1.0, tail=1.0)
    imu, _ = imu_with_walkout_and_rack()
    imu = m5_like_receive(imu)
    feat = {**ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5),
            **ef.sync_video_imu(kp, 720, 1280, 30.0, imu)}
    height_cm = 0.45 / 0.9 / ef.SHOULDER_ANKLE_RATIO * 100     # make_keypoints の肩の沈み 0.9 BL = 0.45 m
    rows = pd.DataFrame(cv.compare_set(feat, kp, 720, 1280, 30.0, imu, height_cm, expected_reps=5))
    assert len(rows) == 5
    s = cv.summarize(rows).set_index("metric")
    assert abs(s.loc["mcv", "ratio"] - 1) < 0.05
    assert abs(s.loc["ascent_s", "bias"]) < 0.05
    # 底の時刻がそろう（合成の底は 0.2 s 止まるので、その中のどこを底とするかは揺れる）
    assert rows["bottom_gap_s"].abs().median() < 0.07 and rows["bottom_gap_s"].abs().max() < 0.25
    big = pd.DataFrame(cv.compare_set(feat, kp, 720, 1280, 30.0, imu, height_cm * 1.1, expected_reps=5))
    assert abs(big["vid_mcv"].mean() / rows["vid_mcv"].mean() - 1.1) < 0.01


def test_bland_altman_figure_keeps_its_title(tmp_path, monkeypatch):
    """Bland–Altman 図の上の大きな題は、渡した題（横の比較）か、無ければ既定の題。パネルの題で上書きしない
    （2026-11-28 に直した。それまでは正面・横とも、最後のパネル（深さ）の題が大きな題になっていた）"""
    import matplotlib.figure
    import compare_video_imu as cv
    kp, _ = make_keypoints(n_reps=5, lead=1.0, tail=1.0)
    imu, _ = imu_with_walkout_and_rack()
    imu = m5_like_receive(imu)
    feat = {**ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5),
            **ef.sync_video_imu(kp, 720, 1280, 30.0, imu)}
    rows = pd.DataFrame(cv.compare_set(feat, kp, 720, 1280, 30.0, imu, 160.0, expected_reps=5))
    rows["subject_id"] = "S001"
    summ = cv.summarize(rows)
    seen = []
    save = matplotlib.figure.Figure.savefig

    def spy(fig, *a, **k):
        seen.append(fig._suptitle.get_text() if fig._suptitle is not None else None)
        return save(fig, *a, **k)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    cv.fig_bland_altman(rows, summ, tmp_path / "front.png")
    cv.fig_bland_altman(rows, summ, tmp_path / "side.png", title="横の題")
    assert seen == ["動画（肩）と IMU（バー）のレップごとの一致（Bland–Altman 図、参考値）", "横の題"]


# ---------------------------------------------------------------------------
# 繰り返し測定の一致限界（Bland & Altman 2007）。1 セットに何レップもあり、同じセットのレップは似るので、
# レップを独立とみなす今の一致限界は狭めに出る（2026-11-28）
# ---------------------------------------------------------------------------
def reps_with_set_offsets(n_sets=6, n_reps=5, seed=1) -> pd.DataFrame:
    """セットごとにずれ方が違い（SD 0.03）、セットの中ではそろう（SD 0.005）レップの表。動画 − IMU の平均は +0.04"""
    import compare_video_imu as cv
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sets):
        off = rng.normal(0, 0.03)
        for rep in range(1, n_reps + 1):
            row = {"subject_id": "S001", "session_id": f"SES{s // 2 + 1:03d}", "set_no": s % 2 + 1, "rep": rep}
            for k, _, _, _ in cv.METRICS:
                a = rng.uniform(0.3, 0.6)
                row[f"imu_{k}"], row[f"vid_{k}"] = a, a + 0.04 + off + rng.normal(0, 0.005)
                row[f"diff_{k}"] = row[f"vid_{k}"] - row[f"imu_{k}"]
            rows.append(row)
    return pd.DataFrame(rows)


def test_rm_limits_of_agreement_match_hand_calculation():
    """3 セット × 4 レップ。セットごとにずれ方が違い（平均 +0.11・+0.01・+0.06）、セットの中では ±0.01。手で計算した値:
    セットの中の平均平方 MS_w = 0.0012 / 9、セットの間の平均平方 MS_b = 0.02 / 2 = 0.01、
    割る数 = (12² − 3 × 4²) / ((3 − 1) × 12) = 4、セットの間の分散 = (MS_b − MS_w) / 4、差の分散 = それ ＋ MS_w = 0.0026"""
    import compare_video_imu as cv
    d = [0.10, 0.12, 0.10, 0.12, 0.00, 0.02, 0.00, 0.02, 0.05, 0.07, 0.05, 0.07]
    sets = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    r = cv.agreement_rm(d, sets)
    assert (r["n"], r["n_sets"]) == (12, 3)
    assert np.isclose(r["sd_within"] ** 2, 0.0012 / 9)
    assert np.isclose(r["sd_between"] ** 2, (0.01 - 0.0012 / 9) / 4)
    assert np.isclose(r["sd_rm"], np.sqrt(0.0026))
    assert np.isclose(r["loa_low_rm"], 0.06 - 1.96 * np.sqrt(0.0026))
    assert np.isclose(r["loa_high_rm"], 0.06 + 1.96 * np.sqrt(0.0026))
    plain = np.std(d, ddof=1)                          # 今の方法（レップを独立とみなす）
    assert np.isclose(plain, np.sqrt(0.0212 / 11)) and r["sd_rm"] > plain


def test_rm_limits_of_agreement_edge_cases():
    """どのセットも 1 レップなら今の方法と同じ。セットの間の分散は負にしない。1 セットだけならセットの間が分からない（NaN）"""
    import compare_video_imu as cv
    d = np.random.default_rng(0).normal(0.04, 0.02, 10)
    r = cv.agreement_rm(d, list(range(10)))
    assert np.isclose(r["sd_rm"], np.std(d, ddof=1)) and r["sd_within"] == 0.0
    # セットの平均がそろっている（セットの間のばらつきがセットの中より小さい）→ セットの間の分散は 0
    r = cv.agreement_rm([0.0, 0.2, 0.1, 0.1, 0.0, 0.2], ["a", "a", "b", "b", "c", "c"])
    assert r["sd_between"] == 0.0 and np.isclose(r["sd_within"] ** 2, 0.04 / 3) and np.isclose(r["sd_rm"], r["sd_within"])
    r = cv.agreement_rm([0.1, 0.2, 0.3], ["a"] * 3)
    assert r["n_sets"] == 1 and np.isnan(r["sd_rm"]) and np.isnan(r["loa_low_rm"])
    r = cv.agreement_rm([0.1, np.nan, 0.3, 0.2], ["a", "a", "b", "b"])     # 欠けた値は除く
    assert (r["n"], r["n_sets"]) == (3, 2)


def test_summarize_adds_rm_limits_by_set():
    """summarize は、セット（被験者・日・セット番号）のまとまりを考えた一致限界の列を足す。今の列の値は変えない。
    セットの列が無い表では、まとまりが分からないので NaN"""
    import compare_video_imu as cv
    reps = reps_with_set_offsets()
    s = cv.summarize(reps).set_index("metric")
    key = reps["subject_id"] + "/" + reps["session_id"] + "/" + reps["set_no"].astype(str)
    for k, _, _, _ in cv.METRICS:
        plain = cv.agreement(reps[f"imu_{k}"], reps[f"vid_{k}"])
        assert np.isclose(s.loc[k, "loa_low"], plain["loa_low"]) and np.isclose(s.loc[k, "sd"], plain["sd"])
        rm = cv.agreement_rm(reps[f"vid_{k}"] - reps[f"imu_{k}"], key)
        assert s.loc[k, "n_sets"] == 6 and np.isclose(s.loc[k, "loa_high_rm"], rm["loa_high_rm"])
        assert s.loc[k, "sd_rm"] > s.loc[k, "sd"]          # セットごとのずれが大きいので、今の方法より広い
    s2 = cv.summarize(reps.drop(columns=["session_id", "set_no"])).set_index("metric")
    assert np.isnan(s2.loc["mcv", "sd_rm"]) and np.isclose(s2.loc["mcv", "sd"], s.loc["mcv", "sd"])


def test_bland_altman_figure_shows_rm_limits(tmp_path, monkeypatch):
    """図の各パネルの題に、繰り返し測定を考えた 95 % の範囲も書き、点線を引く。セットが分からない表では書かない"""
    import matplotlib.figure
    import compare_video_imu as cv
    reps = reps_with_set_offsets()
    seen = []
    save = matplotlib.figure.Figure.savefig

    def spy(fig, *a, **k):
        seen.append([(ax.get_title(), sum(ln.get_linestyle() == ":" for ln in ax.get_lines())) for ax in fig.axes])
        return save(fig, *a, **k)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    cv.fig_bland_altman(reps, cv.summarize(reps), tmp_path / "a.png")
    no_sets = reps.drop(columns=["session_id", "set_no"])
    cv.fig_bland_altman(no_sets, cv.summarize(no_sets), tmp_path / "b.png")
    s = cv.summarize(reps).set_index("metric").loc["mcv"]
    mcv_title, n_dotted = seen[0][1]                       # 2 枚目のパネル = MCV
    assert f"{s['loa_low_rm']:+.3f}〜{s['loa_high_rm']:+.3f}" in mcv_title and "6 セット" in mcv_title and n_dotted == 2
    assert all("セット" not in t and n == 0 for t, n in seen[1][:5])


# ---------------------------------------------------------------------------
# 横から撮った動画（プレートの中心）と IMU（2026-11-03）
# ---------------------------------------------------------------------------
def side_truth(n_reps=5):
    """横から撮るセットの合成: 時刻 t [s]（受信時刻 − 1000 s = 動画の時刻）と、プレートの中心（バー）の
    上下の位置 [m]（上が正）。ラックアウト・ラックインの小さな上下動（4 cm）つき"""
    t, y, asc = squat_trajectory(1000.0, n_reps=n_reps, lead=6.0, tail=4.0)
    bump = lambda t0: 0.04 * np.exp(-((t - t0) / 0.3) ** 2)
    return t, -y + bump(2.0) + bump(t[-1] - 1.5), asc


def side_receiver_folder(folder, t, pos, reps=5):
    """受信フォルダ（raw_BAR.csv・markers.csv）。SPACE は動画の 0.5 秒目と、終わりの 0.5 秒前"""
    ti = np.arange(0.0, t[-1], 0.01)
    a = np.gradient(np.gradient(np.interp(ti, t, pos), 0.01), 0.01)
    rng = np.random.default_rng(2)
    n = len(ti)
    pd.DataFrame({"recv_time_s": 1000.0 + ti, "boot_ms": 123456 + np.arange(n) * 10,
                  "ax_g": rng.normal(0, 0.01, n), "ay_g": rng.normal(0, 0.01, n),
                  "az_g": 1.05 + a / G + rng.normal(0, 0.01, n),
                  "gx_dps": -3.8 + rng.normal(0, 1, n), "gy_dps": -12.9 + rng.normal(0, 1, n),
                  "gz_dps": 16.0 + rng.normal(0, 1, n)}).to_csv(folder / "raw_BAR.csv", index=False)
    start, end = 1000.5, 1000.0 + t[-1] - 0.5
    pd.DataFrame([{"set_no": 1, "start_s": start, "end_s": end, "duration_s": end - start,
                   "rpe": None, "weight_kg": 60, "reps": reps}]).to_csv(folder / "markers.csv", index=False)


def write_plate_video(path, t, pos, fps=30.0, r_px=40.0, w=360, h=640):
    """横から撮った合成の動画: プレート（直径 2 r_px = 450 mm。内側に輪と穴）が pos のとおりに上下する"""
    import cv2
    px_per_m = 2 * r_px / 0.45
    bg = np.random.default_rng(3).integers(165, 205, (h, w, 3), dtype=np.uint8)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    sub = lambda v: int(round(v * 16))                       # 1/16 px 単位（shift=4）
    for k in range(int(t[-1] * fps)):
        img = bg.copy()
        c = (sub(w / 2), sub(0.35 * h - np.interp(k / fps, t, pos) * px_per_m))
        cv2.circle(img, c, sub(r_px), (40, 40, 40), -1, cv2.LINE_AA, 4)
        cv2.circle(img, c, sub(0.55 * r_px), (110, 110, 110), 3, cv2.LINE_AA, 4)
        cv2.circle(img, c, sub(0.15 * r_px), (225, 225, 225), -1, cv2.LINE_AA, 4)
        out.write(img)
    out.release()


def test_compare_side_imu_plate_matches_imu(tmp_path):
    """横の動画のプレートの中心と IMU が同じ動きなら、波形で時刻が合い（動画は SPACE の 0.5 秒前から）、
    MCV・上昇時間も一致する。プレートの直径を 10 % 大きく入れると、横の MCV も 10 % 大きく出る（物差しがそのまま効く）。
    日本語を含むフォルダでも、プレートの確認画像が書ける（cv2.imwrite は書けない）"""
    import compare_side_imu as cs
    folder = tmp_path / "横から" / "session_20261105_180000_60kg_5rep"
    folder.mkdir(parents=True)
    t, pos, _ = side_truth()
    side_receiver_folder(folder, t, pos)
    write_plate_video(folder / "side01.mp4", t, pos)
    rows, info = cs.compare_session(folder, plate_mm=450.0, allow_gui=False)
    assert len(rows) == 5 and info[0]["n_reps_detected"] == 5
    assert abs(info[0]["sync_offset_s"] + 0.5) < 0.05
    assert info[0]["sync_r"] >= ef.SYNC_R_MIN and info[0]["sync_margin"] >= ef.SYNC_MARGIN_MIN
    reps = pd.DataFrame(rows)
    assert abs(reps["vid_mcv"].mean() / reps["imu_mcv"].mean() - 1) < 0.05
    assert abs(reps["diff_ascent_s"].mean()) < 0.05
    assert (folder / "plate" / "side01_bar_roi_preview.png").exists()
    big, _ = cs.compare_session(folder, plate_mm=495.0, allow_gui=False)   # 追跡は保存したものを使い、物差しだけ変わる
    assert abs(pd.DataFrame(big)["vid_mcv"].mean() / reps["vid_mcv"].mean() - 1.1) < 0.01


def test_compare_side_imu_skips_reps_where_plate_was_hidden(tmp_path):
    """プレートを 0.2 s より長く見失った（ラックなどに隠れた）レップは比べない。0.1 s ならつないで比べる"""
    import compare_side_imu as cs
    t, pos, asc = side_truth()
    fps, mm_per_px = 30.0, 5.0
    tv = np.arange(int(t[-1] * fps)) / fps
    y_px = 300.0 - np.interp(tv, t, pos) * 1000.0 / mm_per_px
    starts = 6.0 + np.concatenate([[0.0], np.cumsum([2.0 + a for a in asc])])   # 各レップの下降の始まり
    bottom = lambda i: starts[i] + 1.3                                          # 底（0.2 s 止まる中ほど）
    tracked = ~(((tv >= bottom(2) - 0.15) & (tv < bottom(2) + 0.15))          # 3 回目: 0.3 s
                | ((tv >= bottom(3) - 0.05) & (tv < bottom(3) + 0.05)))       # 4 回目: 0.1 s
    path = pd.DataFrame({"frame": np.arange(len(tv)), "y_px": np.where(tracked, y_px, np.nan),
                         "tracked": tracked})
    summary = {"fps": fps, "mm_per_px": mm_per_px, "plate_diameter_mm": 450.0,
               "scale_source": "hough_radius", "tracked_ratio": float(tracked.mean())}
    side_receiver_folder(tmp_path, t, pos)
    m = pd.read_csv(tmp_path / "markers.csv").iloc[0]
    imu = cs.cut_imu(pd.read_csv(tmp_path / "raw_BAR.csv"), m["start_s"], m["end_s"])
    rows, info = cs.compare_set(path, summary, imu, 450.0, expected_reps=5)
    assert info["n_reps_detected"] == 5 and info["n_lost_skipped"] == 1
    assert [r["rep"] for r in rows] == [1, 2, 4, 5]
    assert abs(rows[2]["lost_s"] - 0.1) < 0.04
    reps = pd.DataFrame(rows)
    assert abs(reps["vid_mcv"].mean() / reps["imu_mcv"].mean() - 1) < 0.05


def test_side_judgement_against_front_ratio():
    """セットごとの倍率の 95 % 信頼区間が 1.00 だけを含めば IMU は正しい、前の動画の 1.09 だけなら IMU が小さい、
    両方なら決められない"""
    import compare_side_imu as cs
    assert cs.judge([1.00, 1.02, 0.99, 1.01, 0.98, 1.00], 1.09)["verdict"].startswith("IMU はほぼ正しい")
    assert cs.judge([1.08, 1.10, 1.09, 1.07, 1.11, 1.09], 1.09)["verdict"].startswith("IMU が小さく")
    assert cs.judge([1.00, 1.09], 1.09)["verdict"].startswith("まだ決められない")
    assert cs.judge([1.05], 1.09)["verdict"].startswith("セットが足りない")


# ---------------------------------------------------------------------------
# IMU の校正（M5 の 6 つの面を順に下にして置いた記録 → 軸ごとのゼロ点のずれと感度）
# ---------------------------------------------------------------------------
FACES = [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]   # 上を向く軸（z+ = 画面が上）


def make_calibration_recording(offset, sens, faces=FACES, rounds=2, hold=10.0, move=3.0, pause=0.0,
                               tilt_deg=8.0, fs=100.0, seed=0):
    """
    M5 を机の上で、面を順に下にして置いた受信の記録（raw_BAR.csv と同じ列）を作る。
    センサの読み = 感度 × 本当の加速度 + ゼロ点のずれ + ノイズ（軸ごと。単位 g）。
    置き方はきっちり垂直ではなく、tilt_deg まで斜め。置き換える間（move 秒）は手で持って動かす。
    pause > 0 なら、置き換える途中でその秒数だけ手が止まる（置き方には数えないはずの短い静止）
    """
    rng = np.random.default_rng(seed)

    def tilted(d):
        d = np.asarray(d, float)
        side = np.cross(d, rng.normal(size=3))
        side /= np.linalg.norm(side)
        u = d + np.tan(np.radians(rng.uniform(0, tilt_deg))) * side
        return u / np.linalg.norm(u)

    def moving(n):      # 手で持っている間: 向きが定まらず、加速度もジャイロも大きく揺れる
        u = rng.normal(size=(n, 3))
        return u / np.linalg.norm(u, axis=1, keepdims=True) + rng.normal(0, 0.15, (n, 3)), rng.normal(0, 60, (n, 3))

    def resting(u, n):
        return np.tile(u, (n, 1)), np.zeros((n, 3))

    parts = [moving(int(move * fs))]
    for _ in range(rounds):
        for d in faces:
            parts.append(resting(tilted(d), int(hold * fs)))
            if pause > 0:
                parts += [moving(int(move * fs / 2)), resting(tilted(rng.normal(size=3)), int(pause * fs))]
            parts.append(moving(int(move * fs)))
    acc = np.vstack([p[0] for p in parts])
    gyr = np.vstack([p[1] for p in parts])
    n = len(acc)
    acc = acc * np.asarray(sens, float) + np.asarray(offset, float) + rng.normal(0, 0.008, (n, 3))
    gyr = gyr + np.array([-4.3, -15.4, 17.8]) + rng.normal(0, 0.3, (n, 3))      # M5 のジャイロはオフセットが大きい
    t = np.arange(n) / fs
    return pd.DataFrame({"recv_time_s": t + rng.uniform(0, 0.004, n), "boot_ms": 500000 + np.round(t * 1000).astype(int),
                         "ax_g": acc[:, 0], "ay_g": acc[:, 1], "az_g": acc[:, 2],
                         "gx_dps": gyr[:, 0], "gy_dps": gyr[:, 1], "gz_dps": gyr[:, 2]})


def test_calibration_recovers_zero_point_and_sensitivity():
    """6 つの面を 2 周（置き方は 8° まで斜め）置いた記録から、軸ごとのゼロ点のずれと感度が出る。
    z の感度が 4.5 % 大きいセンサでは、いつもの付け方（画面が上 = z が上）の速度も約 4.5 % 大きく出ると判定する"""
    import calibrate_imu as ci
    offset, sens = (-0.018, 0.012, 0.010), (1.010, 0.985, 1.045)
    res = ci.calibrate(make_calibration_recording(offset, sens))
    assert res["ok"] and res["n_places"] == 12
    assert np.allclose(res["offset_g"], offset, atol=0.003)
    assert np.allclose(res["sensitivity"], sens, atol=0.003)
    assert res["rms_mg"] < 3.0                                   # 補正した後の大きさは、どの置き方でもほぼ 1 g
    assert abs(res["velocity_factor"] - 1.045) < 0.005
    lo, hi = res["velocity_factor_ci"]
    assert lo < 1.045 < hi and hi - lo < 0.01
    assert res["verdict"].startswith("IMU の速度が約 4.") and "大きく" in res["verdict"]


def test_calibration_zero_point_shift_leaves_velocity_right():
    """静止で 1.046 g と出ても、それが z のゼロ点のずれ（+0.046 g）なら感度は 1.00 で、IMU の速度の倍率は正しいと判定する。
    言えるのは倍率（平均して本当の何倍に出るか）までで、レップごとの値まで正しいとは言わない（2026-11-16）"""
    import calibrate_imu as ci
    res = ci.calibrate(make_calibration_recording((-0.018, 0.0, 0.046), (1.0, 1.0, 1.0), seed=1))
    assert res["ok"]
    assert abs(res["velocity_factor"] - 1.0) < 0.005
    assert abs(res["rest_reading_g"] - 1.046) < 0.003            # いつもの付け方で静止したときの読み
    assert res["verdict"].startswith("IMU の速度の倍率は正しい")


def test_calibration_needs_all_six_faces():
    """置いていない面があると計算しない（足りない向きを返す）。ここでは y の 2 面を置いていない"""
    import calibrate_imu as ci
    res = ci.calibrate(make_calibration_recording((0.0, 0.0, 0.046), (1.0, 1.0, 1.0), faces=FACES[:4]))
    assert not res["ok"] and res["n_places"] == 8
    assert res["missing"] == ["y+", "y-"]
    assert "sensitivity" not in res and "velocity_factor" not in res


def test_calibration_ignores_short_stops():
    """置き換える途中で 1 秒だけ手が止まったところは、置き方に数えない（3 秒以上の静止だけ使う）"""
    import calibrate_imu as ci
    res = ci.calibrate(make_calibration_recording((0.0, 0.0, 0.046), (1.0, 1.0, 1.0), pause=1.0, seed=2))
    assert res["ok"] and res["n_places"] == 12
    assert abs(res["velocity_factor"] - 1.0) < 0.005


def test_calibration_single_round_gives_no_error_range():
    """1 周（6 回）だけだと値は出るが、合い具合と幅は出せない（未知数 6 個に置き方 6 回でちょうど）"""
    import calibrate_imu as ci
    res = ci.calibrate(make_calibration_recording((0.0, 0.0, 0.046), (1.0, 1.0, 1.045), rounds=1, seed=3))
    assert res["ok"] and res["n_places"] == 6
    assert abs(res["velocity_factor"] - 1.045) < 0.005
    assert res["rms_mg"] is None and res["velocity_factor_ci"] is None


def test_calibration_session_reads_newest_folder_and_saves_result(tmp_path):
    """受信フォルダ（日本語を含む場所でも）の raw_BAR.csv を読み、結果を同じフォルダの calibration_BAR.json に保存する。
    フォルダを指定しないときは、いちばん新しい受信フォルダを使う"""
    import calibrate_imu as ci
    root = tmp_path / "校正"
    old, new = root / "session_20261115_100000", root / "session_20261116_090000"
    for folder, sens_z in ((old, 1.0), (new, 1.045)):
        folder.mkdir(parents=True)
        make_calibration_recording((0.0, 0.0, 0.046), (1.0, 1.0, sens_z)).to_csv(folder / "raw_BAR.csv", index=False)
    assert ci.find_latest_session(root) == new
    res = ci.calibrate_session(new)
    saved = json.loads((new / "calibration_BAR.json").read_text(encoding="utf-8"))
    assert saved["device"] == "BAR" and saved["ok"]
    assert abs(saved["sensitivity"][2] - 1.045) < 0.003 and saved["verdict"] == res["verdict"]


def test_calibration_session_saves_nothing_without_six_faces(tmp_path):
    """6 つの面がそろわない記録（バーに付けたままのふつうの受信フォルダなど）には、結果のファイルを作らない"""
    import calibrate_imu as ci
    make_calibration_recording((0.0, 0.0, 0.046), (1.0, 1.0, 1.0), faces=FACES[:1]).to_csv(tmp_path / "raw_BAR.csv",
                                                                                         index=False)
    res = ci.calibrate_session(tmp_path)
    assert not res["ok"] and res["missing"] == ["x+", "x-", "y+", "y-", "z-"]
    assert [p.name for p in tmp_path.iterdir()] == ["raw_BAR.csv"]


def test_calibration_reads_past_rest_readings(tmp_path):
    """校正の結果と見比べるために、これまでのセットの静止時の値（特徴量の一覧の imu_gravity_ref_g）を読む。
    一覧が無ければ None。校正を当てはめて作ったセット（imu_calibrated）は別に読む: 当てはめる前は 1.047 g 前後、
    当てはめた後は 1.00 g 前後になるので、混ぜると見比べられない"""
    import calibrate_imu as ci
    path = tmp_path / "features_all.csv"
    assert ci.past_rest_readings(path) is None
    pd.DataFrame({"set_no": [1, 2, 3], "imu_gravity_ref_g": [1.046, np.nan, 1.048]}).to_csv(path, index=False)
    assert ci.past_rest_readings(path).tolist() == [1.046, 1.048]
    assert ci.past_rest_readings(path, calibrated=True) is None          # 校正を当てはめたセットはまだ無い
    pd.DataFrame({"set_no": [1, 2, 3, 4], "imu_gravity_ref_g": [1.046, 1.001, np.nan, 0.999],
                  "imu_calibrated": [False, True, np.nan, True]}).to_csv(path, index=False)   # 3 は動画だけのセット
    assert ci.past_rest_readings(path).tolist() == [1.046]
    assert ci.past_rest_readings(path, calibrated=True).tolist() == [1.001, 0.999]


# ---------------------------------------------------------------------------
# 校正を速度の計算に当てはめる（2026-11-16）
#   calibrate_imu.py --apply が data/_calib/calibration_<デバイス>.json を保存し、extract_features が IMU を読むときに
#   本当の加速度 = (読み − ゼロ点のずれ) / 感度 を当てはめる。ファイルが無ければ、これまでと同じ計算
# ---------------------------------------------------------------------------
SENSOR_OFFSET, SENSOR_SENS = (-0.018, 0.0, 0.049), (0.998, 0.996, 1.045)   # z の感度が 4.5 % 大きいセンサ


def sensor_reading(true_imu, offset=SENSOR_OFFSET, sens=SENSOR_SENS):
    """ずれの無いセンサの IMU（make_imu(g_bias=1.0)）を、感度 sens・ゼロ点のずれ offset のセンサの読みに作り替える"""
    read = true_imu.copy()
    for c, b, s in zip(("ax_g", "ay_g", "az_g"), offset, sens):
        read[c] = true_imu[c] * s + b
    return read


def calibration_folders(root, offset=SENSOR_OFFSET, sens=SENSOR_SENS, n=3, faces_each=None):
    """校正の記録を n 回（受信フォルダ n 個。1 回につき面を 1 周）作る。faces_each で記録ごとに置く面を変えられる"""
    folders = []
    for k in range(n):
        folder = root / f"session_20261115_14{k:02d}00"
        folder.mkdir(parents=True)
        faces = faces_each[k] if faces_each else FACES
        make_calibration_recording(offset, sens, faces=faces, rounds=1, seed=10 + k).to_csv(folder / "raw_BAR.csv",
                                                                                           index=False)
        folders.append(folder)
    return folders


def test_apply_calibration_undoes_zero_point_and_sensitivity():
    """校正を当てはめると、センサの読み（感度 × 本当の加速度 + ゼロ点のずれ）が本当の加速度に戻る。
    ジャイロ・時刻と、元の表は変えない。校正が無ければ（None）表をそのまま返す"""
    true, _, _ = make_imu(n_reps=3, g_bias=1.0)
    read = sensor_reading(true)
    before = read.copy()
    got = ef.apply_calibration(read, {"offset_g": list(SENSOR_OFFSET), "sensitivity": list(SENSOR_SENS)})
    for c in ("ax_g", "ay_g", "az_g"):
        assert np.allclose(got[c], true[c], atol=1e-12)
    for c in ("timestamp_ms", "gx_dps", "gy_dps", "gz_dps"):
        assert got[c].equals(read[c])
    pd.testing.assert_frame_equal(read, before)
    assert ef.apply_calibration(read, None) is read


def test_imu_velocity_is_right_after_calibration_when_sensitivity_is_off():
    """z の感度が 4.5 % 大きいセンサでは、そのままだと速度が約 4.5 % 大きく出る（重力の実測値を引いても感度のずれは残る）。
    校正を当てはめると、ずれの無いセンサと同じ速度になり、静止時の値も 1 g になる"""
    true, _, _ = make_imu(n_reps=5, g_bias=1.0)
    read = sensor_reading(true)
    ref = ef.compute_imu_features(true)
    raw = ef.compute_imu_features(read)
    cal = ef.compute_imu_features(ef.apply_calibration(read, {"offset_g": list(SENSOR_OFFSET),
                                                              "sensitivity": list(SENSOR_SENS)}))
    assert ref["imu_n_reps_detected"] == raw["imu_n_reps_detected"] == cal["imu_n_reps_detected"] == 5
    for key in ("imu_first_rep_mcv_mps", "imu_last_rep_mcv_mps"):
        assert abs(raw[key] / ref[key] - 1.045) < 0.01
        assert abs(cal[key] / ref[key] - 1.0) < 0.002
    assert abs(raw["imu_gravity_ref_g"] - 1.094) < 0.005         # 1.045 + 0.049（z が上）
    assert abs(cal["imu_gravity_ref_g"] - 1.0) < 0.005


def test_load_calibration_reads_the_device_file(tmp_path):
    """解析に使う校正は data/_calib/calibration_<デバイス>.json。無ければ None（当てはめない）。
    値の足りないファイルは、黙って無視せず止める（気づかないまま数字が変わらないように）"""
    assert ef.load_calibration(tmp_path, "BAR") is None
    (tmp_path / "_calib").mkdir()
    assert ef.load_calibration(tmp_path, "BAR") is None
    calib = {"device": "BAR", "offset_g": list(SENSOR_OFFSET), "sensitivity": list(SENSOR_SENS),
             "sources": ["session_20261115_143304"]}
    path = tmp_path / "_calib" / "calibration_BAR.json"
    path.write_text(json.dumps(calib), encoding="utf-8")
    got = ef.load_calibration(tmp_path, "BAR")
    assert got["offset_g"] == calib["offset_g"] and got["sensitivity"] == calib["sensitivity"]
    assert got["sources"] == calib["sources"]
    assert ef.load_calibration(tmp_path, "HIP") is None          # ほかのデバイスの校正は使わない
    path.write_text(json.dumps({"offset_g": [0.0, 0.0, 0.0]}), encoding="utf-8")
    with pytest.raises(ValueError):
        ef.load_calibration(tmp_path, "BAR")


def test_calibration_all_pools_recordings_into_one_file(tmp_path):
    """1 周だけの記録が 3 回あるとき、置き方 18 回をまとめて 1 つの当てはめにし（1 回ずつでは出せない合い具合と幅も出る）、
    解析に使う校正として data/_calib の直下に保存する。記録ごとの倍率も返す（記録どうしが合っているかの確認用）。
    記録のフォルダには何も足さない"""
    import calibrate_imu as ci
    root = tmp_path / "data" / "_calib"
    folders = calibration_folders(root)
    res = ci.calibrate_all(root)
    assert res["ok"] and res["n_places"] == 18 and res["dof"] == 12
    assert res["device"] == "BAR" and res["sources"] == [f.name for f in folders]
    assert np.allclose(res["offset_g"], SENSOR_OFFSET, atol=0.003)
    assert np.allclose(res["sensitivity"], SENSOR_SENS, atol=0.003)
    assert res["rms_mg"] is not None and res["velocity_factor_ci"] is not None
    assert [s["source"] for s in res["per_source"]] == res["sources"]
    assert all(s["n_places"] == 6 and abs(s["velocity_factor"] - res["velocity_factor"]) < 0.01
               for s in res["per_source"])
    saved = json.loads((root / "calibration_BAR.json").read_text(encoding="utf-8"))
    assert saved["offset_g"] == res["offset_g"] and saved["sensitivity"] == res["sensitivity"]
    assert saved["device"] == "BAR" and saved["sources"] == res["sources"]
    assert all([p.name for p in f.iterdir()] == ["raw_BAR.csv"] for f in folders)


def test_calibration_all_completes_six_faces_across_recordings(tmp_path):
    """1 回の記録では面が足りなくても、まとめて 6 つの面がそろえば計算する（その記録だけの倍率は出せないので None）"""
    import calibrate_imu as ci
    root = tmp_path / "_calib"
    calibration_folders(root, n=2, faces_each=[FACES[:4], FACES[2:]])
    res = ci.calibrate_all(root)
    assert res["ok"] and res["n_places"] == 8
    assert np.allclose(res["sensitivity"], SENSOR_SENS, atol=0.003)
    assert [s["velocity_factor"] for s in res["per_source"]] == [None, None]


def test_calibration_all_saves_nothing_without_six_faces(tmp_path):
    """まとめても 6 つの面がそろわなければ保存しない。前に保存した校正はそのまま残る"""
    import calibrate_imu as ci
    root = tmp_path / "_calib"
    calibration_folders(root, n=2, faces_each=[FACES[:4], FACES[:2]])
    (root / "calibration_BAR.json").write_text('{"keep": true}', encoding="utf-8")
    res = ci.calibrate_all(root)
    assert not res["ok"] and res["missing"] == ["y+", "y-"] and res["n_places"] == 6
    assert json.loads((root / "calibration_BAR.json").read_text(encoding="utf-8")) == {"keep": True}


def test_features_apply_saved_calibration_and_record_it(tmp_path):
    """校正の記録 → calibrate_imu.calibrate_all が保存 → extract_features が IMU を読むときに当てはめる、の通し。
    z の感度が 4.5 % 大きいセンサ: 校正のファイルが無ければこれまでと同じ計算（速度は約 4.5 % 大きいまま）、
    あれば本当の速度になり、特徴量に「校正を当てはめた」ことと使った値が残る。IMU の CSV は書き換えない"""
    import calibrate_imu as ci
    data = tmp_path / "data"
    ses = data / "S999" / "SES001"
    (ses / "imu").mkdir(parents=True)
    true, _, _ = make_imu(n_reps=5, g_bias=1.0)
    imu_csv = ses / "imu" / "set01_BAR.csv"
    sensor_reading(true).to_csv(imu_csv, index=False)
    csv_bytes = imu_csv.read_bytes()
    meta = {"session_id": "SES001", "subject_id": "S999", "date": "2026-11-16",
            "sets": [{"set_no": 1, "reps_completed": 5, "rpe": 8, "weight_kg": 100}]}
    (ses / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ref = ef.compute_imu_features(true, expected_reps=5)["imu_first_rep_mcv_mps"]

    f0 = ef.extract_one_trial(imu_csv, None, ses / "meta.json", 1)
    assert f0["imu_calibrated"] is False and f0["_imu_calibration"] is None
    as_before = ef.compute_imu_features(pd.read_csv(imu_csv), expected_reps=5)
    assert f0["imu_first_rep_mcv_mps"] == as_before["imu_first_rep_mcv_mps"]
    assert abs(f0["imu_first_rep_mcv_mps"] / ref - 1.045) < 0.01

    calibration_folders(data / "_calib")
    res = ci.calibrate_all(data / "_calib")
    f1 = ef.extract_one_trial(imu_csv, None, ses / "meta.json", 1)
    assert f1["imu_calibrated"] is True
    assert f1["_imu_calibration"] == {"offset_g": res["offset_g"], "sensitivity": res["sensitivity"],
                                      "sources": res["sources"]}
    assert abs(f1["imu_first_rep_mcv_mps"] / ref - 1.0) < 0.01
    assert abs(f1["imu_gravity_ref_g"] - 1.0) < 0.005
    assert imu_csv.read_bytes() == csv_bytes


def test_compare_side_imu_applies_saved_calibration(tmp_path):
    """横から撮るセットの比較でも、保存した校正を IMU に当てはめる（前の動画との比較と同じ IMU の速度で比べるため）。
    z の感度が 4.5 % 大きいセンサ: 校正を保存すると、IMU の MCV が 4.5 % 小さくなり、横 ÷ IMU がほぼ 1 になる"""
    import compare_side_imu as cs
    folder = tmp_path / "_side" / "session_20261105_180000_60kg_5rep"
    folder.mkdir(parents=True)
    t, pos, _ = side_truth()
    side_receiver_folder(folder, t, pos)
    raw = pd.read_csv(folder / "raw_BAR.csv")
    raw["az_g"] = (raw["az_g"] - 0.05) * 1.045 + 0.05            # 感度 1.045・ゼロ点のずれ +0.05 g のセンサの読みに
    raw.to_csv(folder / "raw_BAR.csv", index=False)
    write_plate_video(folder / "side01.mp4", t, pos)
    ratio = lambda rows: pd.DataFrame(rows)["vid_mcv"].mean() / pd.DataFrame(rows)["imu_mcv"].mean()   # noqa: E731
    before, _ = cs.compare_session(folder, plate_mm=450.0, allow_gui=False)
    (tmp_path / "_calib").mkdir()
    (tmp_path / "_calib" / "calibration_BAR.json").write_text(json.dumps(
        {"device": "BAR", "offset_g": [0.0, 0.0, 0.05], "sensitivity": [1.0, 1.0, 1.045], "sources": ["合成"]}),
        encoding="utf-8")
    after, _ = cs.compare_session(folder, plate_mm=450.0, allow_gui=False)
    assert len(before) == len(after) == 5
    assert abs(ratio(after) / ratio(before) - 1.045) < 0.01
    assert abs(ratio(after) - 1.0) < 0.05


# ---------------------------------------------------------------------------
# 動画の特徴ごとの RPE との関係（feature_vs_rpe.py。探索的分析。研究コンテキスト §7.12。2026-12-04）
# ---------------------------------------------------------------------------
def test_feature_vs_rpe_partial_r_removes_what_speed_explains():
    """速度の分を除いた相関（偏相関）: 特徴と RPE が速度を通してだけ関係するなら 0 に近く、
    速度とは別にも関係するなら残る"""
    import feature_vs_rpe as fr
    rng = np.random.default_rng(0)
    z, e1, e2, e3 = rng.normal(size=(4, 4000))
    x, y = z + e1, z + e2                                   # 速度（z）を通してだけ関係する
    assert fr.corr(x, y) > 0.4 and abs(fr.partial_r(x, y, z[:, None])) < 0.05
    y2 = z + e1 + 0.5 * e3                                  # 速度とは別にも関係する: 残りどうしの相関は 1 / √1.25
    assert abs(fr.partial_r(x, y2, z[:, None]) - 1 / np.sqrt(1.25)) < 0.03


def test_feature_vs_rpe_within_day_correlation_ignores_day_offsets():
    """同じ日の中の相関は、日ごとの平均を引いてから取る。日どうしでは逆向きでも、日の中で一緒に動けば +1。
    セットが 1 つの日は入らない"""
    import feature_vs_rpe as fr
    g = np.array(["d1"] * 3 + ["d2"] * 3 + ["d3"] * 3 + ["d4"])
    rpe = np.array([5, 6, 7, 6, 7, 8, 7, 8, 9, 5], float)
    x = np.array([10, 11, 12, 0, 1, 2, -10, -9, -8, 100], float)
    assert fr.corr(x[:9], rpe[:9]) < 0
    assert fr.within_r(x, rpe, g) == pytest.approx(1.0)


def test_feature_vs_rpe_uses_only_days_up_to_the_last_day(tmp_path):
    """既定では 2026-11-29 までの日だけを使う（11/30 以降の S001 の日は確かめに使う日。分析計画 §10 の 3）。
    使わなかったセットの数を返す"""
    import feature_vs_rpe as fr
    df = synthetic_features()
    late = (df["subject_id"] == "S001") & df["session_id"].isin(["SES011", "SES012"])
    df.loc[late, "date"] = np.where(df.loc[late, "session_id"] == "SES011", "2026-11-30", "2026-12-02")
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)
    assert fr.EXPLORATORY_LAST_DAY == "2026-11-29"
    d, n_later = fr.load_sets(csv, "S001", fr.EXPLORATORY_LAST_DAY)
    assert n_later == int(late.sum()) == 14
    assert set(d["subject_id"]) == {"S001"} and d["date"].max() <= "2026-11-29"
    assert set(d["session_id"]) == {f"SES{s:03d}" for s in range(1, 11)}


def test_feature_vs_rpe_errors_match_the_evaluation_script():
    """③ の「速度だけ」の当て方は、評価スクリプトの評価 A（video_lrv・線形回帰・学習 RPE 5 以上・点数は RPE 6 以上）と同じ"""
    import feature_vs_rpe as fr
    import train_rpe_model as trm
    df = synthetic_features()
    df = df[df["subject_id"] == "S001"].copy()
    df.loc[df.index[::5], "rpe"] = 4.0               # RPE 5 未満のセットも入れて、学習の範囲（5 以上）が効くようにする
    df = trm.mark_unusable(df)
    cond = {"cols": [trm.VIDEO_LRV], "key": [trm.VIDEO_KEY], "models": ["linear"], "needs": ["video"]}
    ref = pd.DataFrame(trm.scheme_within(df, {"video_lrv": cond}, {"rpe>=5": 5.0}, 3, trm.Log()))
    ref = ref[ref["rpe"] >= 6]
    e = fr.loso_errors(trm.eligible(df, cond), {"V": [trm.VIDEO_LRV]})
    assert len(e) == len(ref) > 0
    assert np.isclose(e["err_V"].mean(), (ref["pred"] - ref["rpe"]).abs().mean())


def test_feature_vs_rpe_day_detail_compares_the_hardest_and_lightest_sets():
    """日ごとの中身: いちばんきついセット（同じ RPE が複数なら平均）と、いちばん軽いセットの値を比べる。
    セットが 1 つの日は入らない"""
    import feature_vs_rpe as fr
    a = pd.DataFrame({"session_id": ["A"] * 3 + ["B"] * 2 + ["C"] * 2 + ["D"],
                      "date": ["2026-10-01"] * 3 + ["2026-10-02"] * 2 + ["2026-10-03"] * 2 + ["2026-10-04"],
                      "rpe": [6, 8, 8, 6, 7, 7, 9, 8],
                      "f": [1.0, 2.0, 4.0, 5.0, 6.0, 3.0, 1.0, 0.0]})
    det = fr.day_detail(a, "f")
    assert (det["larger"], det["smaller"], det["same"]) == (2, 1, 0)
    assert [r["date"] for r in det["days"]] == ["2026-10-01", "2026-10-02", "2026-10-03"]
    assert det["days"][0]["hardest"] == pytest.approx(3.0) and det["days"][0]["lightest"] == pytest.approx(1.0)
    assert det["r_within"] == pytest.approx(fr.within_r(a["f"].to_numpy(), a["rpe"].to_numpy(),
                                                        a["session_id"].to_numpy()))


def test_feature_vs_rpe_day_detail_names_the_day_that_weakens_the_relation_most():
    """1 日ずつ抜いたとき、関係がいちばん弱くなる（0 に近づく）日を返す。相関がマイナスなら、抜いた後の相関がいちばん大きい日
    （2026-12-04: 作業用の確認では、マイナスのときにいちばん強くなる日を出していた）"""
    import feature_vs_rpe as fr
    a = pd.DataFrame({"session_id": np.repeat(["A", "B", "C", "D"], 3),
                      "date": np.repeat(["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04"], 3),
                      "rpe": [6, 7, 8] * 4,
                      "f": [0.0, 0.1, -0.1, 0.2, -0.1, 0.0, -0.1, 0.2, -0.2, 3.0, 0.0, -3.0]})
    det = fr.day_detail(a, "f")
    assert det["r_within"] < -0.5
    assert det["weakest_day"] == "2026-10-04"                     # 強く下がる日（D）を抜くと関係が弱くなる
    assert det["weakest_r"] == pytest.approx(det["drop_max"])


def test_feature_vs_rpe_runs_end_to_end(tmp_path):
    """合成データで最後まで回る。CSV に無い特徴は飛ばして知らせる。同じ乱数の種なら同じ数字が出る"""
    import feature_vs_rpe as fr
    df = synthetic_features()
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / "feature_vs_rpe.csv"
    run = lambda: subprocess.run([sys.executable, str(SCRIPT_DIR / "feature_vs_rpe.py"), "--input", str(csv),   # noqa: E731
                                  "--out", str(out), "--n-boot", "50"],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
    r = run()
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = pd.read_csv(out)
    present = [f for f in fr.FEATURES if f in df.columns]
    assert list(res["feature"]) == present and len(present) < len(fr.FEATURES)
    assert "CSV に無いので飛ばした特徴" in r.stdout
    assert {"group", "name", "n", "r_within", "r_within_lo", "r_within_hi", "r_partial", "r_partial_lo",
            "r_partial_hi", "d_mae", "d_mae_lo", "d_mae_hi", "days_better", "days_worse"} <= set(res.columns)
    first = out.read_bytes()
    assert run().returncode == 0 and out.read_bytes() == first


# ---------------------------------------------------------------------------
# 分析計画 §5 の判定（2026-12-04。副の問い 4 の幅 0.25 を足した。2026-12-09 に主な問いを I − V に入れ替えた）と
# §12 の 3（確かめの結果を出すコマンド）
# ---------------------------------------------------------------------------
def test_plan_judgment_follows_the_rules_in_the_plan():
    """分析計画 §5 の判定: 主な問い（I − V）は区間の両端が ±0.25 の中か、副の問い 4（V − P）は区間と 0（決まりは 2026-12-09 の入れ替えで変えていない）。
    区間の端は丸める前の値で見る（§8 の診断の上の端 +0.0019 は 0 をまたぐ。I − V の端がちょうど 0.25 なら中に入らない）。
    比べた日が 5 日未満なら判定しない。ほかの副の問いは判定しない（空の文字列）"""
    import train_rpe_model as trm
    j = trm.plan_judgment
    assert j("V − P", -0.9, -0.1, 8) == "V の方が当たる"
    assert j("V − P", 0.1, 0.9, 8) == "P の方が当たる"
    assert j("V − P", -1.055, 0.0019, 8) == "区別がつかない"
    assert j("V − P", -0.9, -0.1, 4) == "判定しない（比べた日が 4 日で、5 日未満）"
    assert j("I − V", -0.11, 0.10, 9) == "IMU と同じくらい当たる"
    assert j("I − V", -0.30, 0.10, 9) == "IMU と同じくらいとは言えない"
    assert j("I − V", -0.11, 0.25, 9) == "IMU と同じくらいとは言えない"
    assert j("I − V", 0.26, 0.50, 9) == "IMU と同じくらいとは言えない"
    assert j("I − V", -0.11, 0.10, 3).startswith("判定しない")
    assert j("V − M", -0.9, -0.1, 8) == "" and j("F − V", -0.1, 0.1, 8) == ""
    assert trm.PLAN_EQUIV_MARGIN == 0.25 and trm.PLAN_MIN_DAYS == 5


def test_plan_table_judges_only_in_the_main_evaluation():
    """判定（§5）は時系列に沿った評価（主）の I − V と V − P だけに付け、日を 1 つずつ外す評価（副）とほかの組には付けない。
    6 日 × 2 セットで、誤差は V 0.5・P 1.0・I 0.4（どの日も同じ）→ V − P −0.5（区間もすべて −0.5）、I − V −0.1。
    4 日だけなら判定しない"""
    import train_rpe_model as trm

    def pred_days(n_days):
        rows = []
        for sch in ("T_timeseries", "A_within"):
            for c, m, e in [("video_lrv", "linear", 0.5), ("prev_e1rm", "epley", 1.0), ("mean_rpe", "mean", 1.2),
                            ("context", "linear", 1.5), ("video_all", "ridge", 0.6), ("imu_lrv", "linear", 0.4)]:
                p = boot_pred({f"SES{d:03d}": [e, e] for d in range(2, 2 + n_days)}, c)
                rows.append(p.assign(scheme=sch, model=m, train_set="rpe>=5"))
        return pd.concat(rows)
    t = trm.plan_table(pred_days(6), "rpe>=5", "rpe>=6", 6.0, n_boot=200, seed=0)
    j = t.set_index(["scheme", "comparison"])["judgment"]
    assert j[("T_timeseries", "V − P")] == "V の方が当たる"
    assert j[("T_timeseries", "I − V")] == "IMU と同じくらい当たる"
    assert j[("T_timeseries", "V − M")] == "" and j[("T_timeseries", "F − V")] == ""
    assert (t[t["scheme"] == "A_within"]["judgment"] == "").all()
    t4 = trm.plan_table(pred_days(4), "rpe>=5", "rpe>=6", 6.0, n_boot=200, seed=0)
    vp = t4[(t4["scheme"] == "T_timeseries") & (t4["comparison"] == "V − P")].iloc[0]
    assert vp["n_units"] == 4 and vp["judgment"].startswith("判定しない")


def test_plan_judgment_lines_say_whether_the_days_are_for_confirmation():
    """report.md の判定（§5）: 主な問い（I − V）と副の問い 4（V − P）の判定の文に、差と区間（丸めで 0 をまたぐかが見えなくならないよう
    小数第 3 位まで）と比べた日の数を添える。主な問いを先に出す（2026-12-09）。判定は t 分布の区間で、前の版の区間（ブートストラップ）と
    その区間での判定も並べる（2026-12-13）。点数を付けた日が確かめに使う日（2026-12-14〜2027-01-10）と合わなければ、
    確証的分析の結論ではないと書く"""
    import train_rpe_model as trm
    tab = pd.DataFrame([
        dict(scheme="T_timeseries", comparison="I − V", diff=-0.01, ci_low=-0.11, ci_high=0.10, n_units=9,
             judgment="IMU と同じくらい当たる", boot_ci_low=-0.08, boot_ci_high=0.07, boot_judgment="IMU と同じくらい当たる"),
        dict(scheme="T_timeseries", comparison="V − P", diff=-0.407, ci_low=-1.055, ci_high=0.0019, n_units=8,
             judgment="区別がつかない", boot_ci_low=-0.9, boot_ci_high=-0.0004, boot_judgment="V の方が当たる"),
        dict(scheme="A_within", comparison="V − P", diff=-0.3, ci_low=-0.6, ci_high=-0.1, n_units=9, judgment="",
             boot_ci_low=-0.5, boot_ci_high=-0.2, boot_judgment="")])
    lines = "\n".join(trm.plan_judgment_lines(tab, confirm_only=True))
    assert "主な問い（I − V。区間の両端が ±0.25 の中なら「同じくらい」）: **IMU と同じくらい当たる**" in lines
    assert "副の問い 4（V − P）: **区別がつかない**" in lines
    assert lines.index("主な問い") < lines.index("副の問い 4")
    assert "-1.055〜+0.002" in lines and "比べた日 8 日" in lines
    assert "前の版の区間 -0.900〜-0.000: V の方が当たる" in lines          # 前の版の区間と判定も並べる
    assert "確証的分析の結論ではない" not in lines
    assert "確証的分析の結論ではない" in "\n".join(trm.plan_judgment_lines(tab, confirm_only=False))
    days = pd.DataFrame({"subject_id": ["S001"] * 3, "date": ["2026-12-13", "2026-12-14", "2027-01-10"],
                         "scored": [False, True, True]})
    win = ("2026-12-14", "2027-01-10")
    assert trm.scored_days_are_confirmatory(days, *win)
    assert not trm.scored_days_are_confirmatory(days.assign(scored=True), *win)      # 12/13（§1〜§6 を変えた日）が入る
    assert not trm.scored_days_are_confirmatory(days.assign(scored=False), *win)     # 点数を付けた日が無い
    assert not trm.scored_days_are_confirmatory(days.assign(date=["", "", ""], scored=True), *win)   # 日付が無い


def test_plan_table_counts_only_s001():
    """分析計画の比べ方（§1・§5）に使うのは S001 のセットだけ（計画 §2「RPE を当てる評価は S001 だけ」。2026-12-10。
    協力者から動画が届き始めたため）。協力者（動画だけ）の日が 2 日以上あると、時系列に沿った評価と日を 1 つずつ外す評価は
    その人にも予測を出すが、判定の表には入れない。S001 は 4 日 × 2 セット（誤差 V 0.5・P 1.0・M 1.2・C 1.5・F 0.6・I 0.4）、
    S003 は 3 日 × 2 セット（IMU が無いので I は無い。誤差 V 2.0、ほかは 0）→ 差も日の数も、S001 だけのときと同じ"""
    import train_rpe_model as trm
    s001 = [("video_lrv", "linear", 0.5), ("prev_e1rm", "epley", 1.0), ("mean_rpe", "mean", 1.2),
            ("context", "linear", 1.5), ("video_all", "ridge", 0.6), ("imu_lrv", "linear", 0.4)]
    s003 = [("video_lrv", "linear", 2.0), ("prev_e1rm", "epley", 0.0), ("mean_rpe", "mean", 0.0),
            ("context", "linear", 0.0), ("video_all", "ridge", 0.0)]

    def collaborator(sch, cond, model, error):
        p = boot_pred({f"SES{d:03d}": [error, error] for d in range(1, 4)}, cond)
        return p.assign(subject_id="S003", fold="S003/" + p["session_id"], scheme=sch, model=model,
                        train_set="rpe>=5")
    schemes = ("T_timeseries", "A_within")
    only = pd.concat([plan_pred(sch, c, m, e) for sch in schemes for c, m, e in s001])
    mixed = pd.concat([only] + [collaborator(sch, c, m, e) for sch in schemes for c, m, e in s003])
    cols = ["n", "n_units", "diff", "ci_low", "ci_high", "mae", "ref_mae", "wins", "losses", "ties"]
    key = ["scheme", "comparison"]
    t_only = trm.plan_table(only, "rpe>=5", "rpe>=6", 6.0, n_boot=200, seed=0).set_index(key)
    t_mixed = trm.plan_table(mixed, "rpe>=5", "rpe>=6", 6.0, n_boot=200, seed=0).set_index(key)
    pd.testing.assert_frame_equal(t_mixed[cols], t_only[cols])
    assert (t_mixed["n_units"] == 4).all()                  # S003 の 3 日は数えない


def test_confirmatory_check_looks_only_at_s001_days():
    """「点数を付けた日がすべて確かめに使う日か」（計画 §0。report.md の判定に添える文）も S001 の日だけで見る（2026-12-10）。
    協力者に確かめに使う日（2026-12-14〜2027-01-10）の外の日があっても、S001 の点数を付けた日がすべて中なら確かめに使う日。
    S001 に点数を付けた日が無ければ偽"""
    import train_rpe_model as trm
    days = pd.DataFrame({"subject_id": ["S001", "S001", "S003"],
                         "date": ["2026-12-14", "2026-12-20", "2026-11-25"], "scored": [True, True, True]})
    win = ("2026-12-14", "2027-01-10")
    assert trm.scored_days_are_confirmatory(days, *win)
    assert not trm.scored_days_are_confirmatory(days.assign(subject_id="S001"), *win)       # 11/25 が S001 の日なら探索的な日が入る
    assert not trm.scored_days_are_confirmatory(days[days["subject_id"] == "S003"], *win)    # S001 の点数を付けた日が無い


# ---------------------------------------------------------------------------
# 分析計画 §5 の区間（2026-12-13）: 日を単位にした t 分布の区間で判定し、前の版の区間（ブートストラップ）と判定も並べる。
# §12 の 3: 確かめに使う日（2026-12-14〜2027-01-10）の両端を見る。どれも合成データだけ（実データは読まない）
# ---------------------------------------------------------------------------
T_975 = {3: 3.182446305284263, 4: 2.7764451051977987}     # 自由度 3・4 の t 分布の 97.5 % 点（表の値）


def iv_pred(days: dict, v_only_days: dict | None = None) -> pd.DataFrame:
    """時系列に沿った評価の I（imu_lrv）と V（video_lrv）の予測。days = {日: [(I の外れ, V の外れ), ...]}。
    v_only_days の日は V だけが予測した日（両方で予測していないので比べた日に入らない）"""
    i = boot_pred({d: [a for a, _ in s] for d, s in days.items()}, "imu_lrv").assign(model="linear")
    v = boot_pred({d: [b for _, b in s] for d, s in (days | (v_only_days or {})).items()},
                  "video_lrv").assign(model="linear")
    return pd.concat([i, v]).assign(scheme="T_timeseries", train_set="rpe>=5")


UNEQUAL_DAYS = {"SES002": [(1.0, 0.5)],              # 日ごとの外れの差の合計: +0.5（1 セット）
                "SES003": [(0.4, 0.5)] * 3,          # −0.3（3 セット）
                "SES004": [(0.7, 0.5)] * 2,          # +0.4（2 セット）
                "SES005": [(0.55, 0.5)] * 4}         # +0.2（4 セット）


def test_day_t_interval_weights_days_by_their_sets():
    """§5 の式を手で計算した値と比べる。日ごとのセットの数が違う（1・3・2・4）: 差 D = 0.8 ÷ 10 = 0.08（日ごとの差の
    ただの平均 0.1625 ではない）、u = 0.42・−0.54・0.24・−0.12、Σu² = 0.54、標準誤差 = √(4/3 × 0.54) ÷ 10 = √0.72 ÷ 10、
    t = 自由度 3 の 97.5 % 点。日が 1 日だけなら区間は出ない"""
    import train_rpe_model as trm
    lo, hi, se, t = trm.day_t_interval([0.5, -0.3, 0.4, 0.2], [1, 3, 2, 4])
    assert se == pytest.approx(np.sqrt(0.72) / 10, rel=1e-12) and t == pytest.approx(T_975[3], rel=1e-9)
    assert (lo + hi) / 2 == pytest.approx(0.08, abs=1e-12)
    assert hi - lo == pytest.approx(2 * T_975[3] * np.sqrt(0.72) / 10, rel=1e-9)
    assert all(np.isnan(x) for x in trm.day_t_interval([0.5], [2]))
    # 同じ式を、予測の表から（両方で予測したセットだけを、日ごとにまとめて）出しても同じ
    r = trm.mae_diff_t_ci(*(g for _, g in iv_pred(UNEQUAL_DAYS).groupby("condition", sort=True)))   # imu_lrv − video_lrv
    assert (r["ci_low"], r["ci_high"], r["se"]) == pytest.approx((lo, hi, se), abs=1e-12)


def test_plan_table_judges_with_t_interval_only_from_five_paired_days():
    """比べた日（両方の当て方で予測できた日）が 4 日なら区間は出すが判定しない。5 日目を足すと判定する。
    V だけが予測した日は数えない。5 日目（2 セット、差 0）を足すと D = 1/15、u = (13, −15, 8, −2, −4) ÷ 30、
    標準誤差 = √(5/4 × 478/900) ÷ 12、区間の上の端は 0.255 で +0.25 を超えるので「同じくらいとは言えない」"""
    import train_rpe_model as trm
    v_only = {"SES009": [(0.0, 3.0)] * 2}
    t4 = trm.plan_table(iv_pred(UNEQUAL_DAYS, v_only), "rpe>=5", "rpe>=6", 6.0, n_boot=500, seed=0)
    r4 = t4[t4["comparison"] == "I − V"].iloc[0]
    assert (r4["n_units"], r4["n"]) == (4, 10) and r4["diff"] == pytest.approx(0.08)
    assert r4["se"] == pytest.approx(np.sqrt(0.72) / 10) and r4["t_crit"] == pytest.approx(T_975[3])
    assert r4["judgment"] == "判定しない（比べた日が 4 日で、5 日未満）" == r4["boot_judgment"]
    five = UNEQUAL_DAYS | {"SES006": [(0.5, 0.5)] * 2}
    r5 = trm.plan_table(iv_pred(five, v_only), "rpe>=5", "rpe>=6", 6.0, n_boot=500, seed=0).iloc[0]
    se = np.sqrt(5 / 4 * 478 / 900) / 12
    assert (r5["n_units"], r5["n"]) == (5, 12) and r5["diff"] == pytest.approx(1 / 15)
    assert r5["se"] == pytest.approx(se) and r5["t_crit"] == pytest.approx(T_975[4])
    assert r5["ci_low"] == pytest.approx(1 / 15 - T_975[4] * se) and r5["ci_high"] == pytest.approx(1 / 15 + T_975[4] * se)
    assert 0.25 < r5["ci_high"] < 0.26 and r5["judgment"] == "IMU と同じくらいとは言えない"


def test_t_interval_and_bootstrap_can_disagree_and_t_decides():
    """5 日 × 2 セット、日ごとの差（I − V）は +0.24・−0.20・+0.24・−0.20・+0.22。ブートストラップは日を選び直すだけなので、
    区間はいつも日ごとの差の範囲（−0.20〜+0.24）の中 →（種によらず）±0.25 の中で「同じくらい」。t 分布の区間は
    0.06 ± 2.776 × 0.1062 = −0.235〜+0.355 で、上の端が +0.25 を超える →「同じくらいとは言えない」。判定は t 分布の区間で出し、
    前の版の判定も並べる。日を 1 つずつ外す評価（副）には判定を付けない"""
    import train_rpe_model as trm
    m = [0.24, -0.20, 0.24, -0.20, 0.22]
    days = {f"SES{d + 2:03d}": [(0.5 + x, 0.5)] * 2 for d, x in enumerate(m)}
    pred = iv_pred(days)
    pred = pd.concat([pred, pred.assign(scheme="A_within")])
    t = trm.plan_table(pred, "rpe>=5", "rpe>=6", 6.0, n_boot=2000, seed=0).set_index("scheme")
    r = t.loc["T_timeseries"]
    assert r["diff"] == pytest.approx(0.06)
    assert -0.20 - 1e-9 <= r["boot_ci_low"] and r["boot_ci_high"] <= 0.24 + 1e-9
    assert r["boot_judgment"] == "IMU と同じくらい当たる"
    se = np.sqrt(5 / 4 * 0.9024) / 10
    assert r["ci_low"] == pytest.approx(0.06 - T_975[4] * se) and r["ci_high"] == pytest.approx(0.06 + T_975[4] * se)
    assert r["judgment"] == "IMU と同じくらいとは言えない"
    assert t.loc["A_within", "judgment"] == "" and t.loc["A_within", "boot_judgment"] == ""
    assert t.loc["A_within", "ci_high"] == pytest.approx(r["ci_high"])       # 副の評価も同じ区間を出す（判定はしない）
    # report.md の行にも両方が出る
    lines = "\n".join(trm.plan_judgment_lines(t.reset_index(), confirm_only=True))
    assert "**IMU と同じくらいとは言えない**" in lines and "前の版の区間" in lines
    assert ": IMU と同じくらい当たる" in lines                                  # 前の版の区間での判定


def test_plan_judgment_limits_are_strict_and_unrounded():
    """区間の端は丸める前の値で見る。I − V は ±0.25 ちょうどなら中に入らない（端は含まない）。表示では 0.250 に丸まる
    +0.2504 も入らない。V − P は上の端が 0 ちょうどなら「区別がつかない」"""
    import train_rpe_model as trm
    j = trm.plan_judgment
    assert j("I − V", -0.25, 0.10, 5) == "IMU と同じくらいとは言えない"
    assert j("I − V", -0.10, 0.25, 5) == "IMU と同じくらいとは言えない"
    assert j("I − V", -0.2499999, 0.2499999, 5) == "IMU と同じくらい当たる"
    assert j("I − V", -0.10, 0.2504, 5) == "IMU と同じくらいとは言えない"
    assert j("I − V", -0.10, 0.2496, 5) == "IMU と同じくらい当たる"
    assert j("V − P", -0.9, 0.0, 5) == "区別がつかない" and j("V − P", 0.0, 0.9, 5) == "区別がつかない"
    assert j("I − V", np.nan, np.nan, 5) == "判定しない（区間が出ない）"
    assert j("I − V", -0.1, 0.1, 4).startswith("判定しない") and j("I − V", -0.1, 0.1, 5) == "IMU と同じくらい当たる"


def test_confirmatory_days_are_checked_at_both_ends():
    """確かめに使う日は 2026-12-14〜2027-01-10（両端を含む。計画 §0・§12 の 3）。点数を付けた S001 の日がこの中だけで、
    点数を付ける日の範囲（--score-from / --score-to）がこの両端を含むときだけ、確証的分析の結論として書く"""
    import train_rpe_model as trm
    assert (trm.PLAN_CONFIRM_FIRST_DAY, trm.PLAN_CONFIRM_LAST_DAY) == ("2026-12-14", "2027-01-10")
    df = pd.DataFrame({"subject_id": "S001", "date": ["2026-12-13", "2026-12-14", "2027-01-10", "2027-01-11"]})
    assert list(trm.mark_scored(df.copy(), "2026-12-14", "2027-01-10")["scored"]) == [False, True, True, False]
    ok = trm.mark_scored(df.copy(), "2026-12-14", "2027-01-10")
    f = trm.scored_days_are_confirmatory
    assert f(ok, "2026-12-14", "2027-01-10")
    assert not f(ok, "2026-12-15", "2027-01-10")            # 始まりを後にずらすと 12/14 を落としうる
    assert not f(ok, "2026-12-14", "2027-01-09")            # 締めの日より前で終わる
    assert not f(ok, "2026-12-14", None)                    # 締めの日が決まっていない
    assert f(ok, None, "2027-01-10")                        # 始まりを省く（最初から）のは可。中の日だけなら確かめの日
    late = trm.mark_scored(df.copy(), "2026-12-14", "2027-01-11")
    assert not f(late, "2026-12-14", "2027-01-11")          # 1/11 が入る
    early = trm.mark_scored(df.copy(), "2026-12-13", "2027-01-10")
    assert not f(early, "2026-12-13", "2027-01-10")         # 12/13 が入る
    assert f(trm.mark_scored(df.iloc[1:3].copy(), "2026-11-30", "2027-01-10"), "2026-11-30", "2027-01-10")   # 11/30〜12/13 に日が無ければ前のコマンドでも同じ


def test_train_report_is_confirmatory_only_for_the_whole_window(tmp_path):
    """評価スクリプトを最後まで回す（合成データ）。S001 の 12 日のうち 6 日が 2026-12-14〜2027-01-10 の中、12/13 と 1/11 が外。
    §12 の 3 のコマンド（--score-from 2026-12-14 --score-to 2027-01-10）なら確かめの日のすべてで、判定は t 分布の区間で出す。
    始まりを 12/13 にすると 12/13 の日が入るので、確証的分析の結論ではないと書く"""
    dates = ["2026-11-20", "2026-11-22", "2026-11-25", "2026-11-29", "2026-12-13", "2026-12-14", "2026-12-18",
             "2026-12-22", "2026-12-28", "2027-01-03", "2027-01-10", "2027-01-11"]
    df = synthetic_features(seed=3)
    df = df[df["subject_id"] == "S001"].copy()
    df["date"] = df["session_id"].map({f"SES{i + 1:03d}": d for i, d in enumerate(dates)})
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)

    def run(score_from, name):
        r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                            "--output-dir", str(tmp_path / name), "--kmax", "2", "--n-boot", "500",
                            "--score-from", score_from, "--score-to", "2027-01-10"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        out = next((tmp_path / name).iterdir())
        return (out / "report.md").read_text(encoding="utf-8"), pd.read_csv(out / "plan_comparisons.csv")
    report, pc = run("2026-12-14", "ok")
    assert "確かめに使う日（2026-12-14〜2027-01-10 に測った日。計画 §0）のすべて" in report
    assert "確証的分析の結論ではない" not in report
    assert "2027-01-10 より後に測った 1 日・7 セットは使わない" in report
    iv = pc[(pc["scheme"] == "T_timeseries") & (pc["comparison"] == "I − V")].iloc[0]
    assert iv["n_units"] == 6 and iv["t_crit"] == pytest.approx(2.570581835636314)    # 自由度 5
    assert iv["judgment"] == trm_judgment("I − V", iv["ci_low"], iv["ci_high"], 6)
    assert iv["boot_judgment"] == trm_judgment("I − V", iv["boot_ci_low"], iv["boot_ci_high"], 6)
    report2, _ = run("2026-12-13", "early")
    assert "確証的分析の結論ではない" in report2


def trm_judgment(*a):
    import train_rpe_model as trm
    return trm.plan_judgment(*a)


@pytest.mark.parametrize("day, ok", [("2026-11-30", False), ("2026-12-13", False), ("2026-12-14", True), ("2027-01-10", True)])
def test_confirmatory_days_start_on_dec14(day, ok):
    """確かめに使う日の始まりは 2026-12-14（計画 §0。§5 を変えた 12/13 の翌日。2026-12-15 に 11/30 から直した）。
    11/30・12/13 に点数を付けると確かめの結論ではなく、12/14・1/10（両端）は確かめに使う日。
    終わり（1/10）より後の日は、§12 の 3 のコマンドの --score-to 2027-01-10 で読み込んだところで外す（下のテスト）。
    5cc167b で両端を見るようになったので、§12 の 3 の範囲（12/14〜1/10）を渡す"""
    import train_rpe_model as trm
    assert trm.PLAN_CONFIRM_FIRST_DAY == "2026-12-14"
    days = pd.DataFrame({"subject_id": ["S001"], "date": [day], "scored": [True]})
    assert trm.scored_days_are_confirmatory(days, "2026-12-14", "2027-01-10") is ok


def test_confirmatory_command_scores_only_dec14_to_jan10(tmp_path):
    """分析計画 §12 の 3 のコマンド（--score-from 2026-12-14 --score-to 2027-01-10）: 点数を付けるのは 12/14〜1/10 に測った日だけ
    （両端を含む）。11/30・12/13 に測った日は点数を付けないが、学習には使う（計画 §0・§4）。1/11 に測った日は読み込んだところで外し、
    学習にも使わない。比べた日の数と判定にも、外した日は入らない。前のコマンド（--score-from 2026-11-30）で回すと、
    11/30・12/13 にも点数が付き、確証的分析の結論ではないと書く（2026-12-15）"""
    days = ["2026-10-15", "2026-10-20", "2026-11-20", "2026-11-29", "2026-11-30", "2026-12-13",
            "2026-12-14", "2026-12-20", "2026-12-28", "2027-01-04", "2027-01-10", "2027-01-11"]
    df = synthetic_features(seed=3)
    df = df[df["subject_id"] == "S001"].copy()              # 本人の 12 日（SES001〜SES012）
    df["date"] = df["session_id"].map({f"SES{i + 1:03d}": d for i, d in enumerate(days)})
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)

    def run(score_from, out):
        r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                            "--output-dir", str(tmp_path / out), "--kmax", "2",
                            "--score-from", score_from, "--score-to", "2027-01-10"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        o = next((tmp_path / out).iterdir())
        return (pd.read_csv(o / "predictions.csv"), pd.read_csv(o / "plan_comparisons.csv").fillna(""),
                (o / "report.md").read_text(encoding="utf-8"))

    pred, pc, report = run("2026-12-14", "models")
    window = {"SES007", "SES008", "SES009", "SES010", "SES011"}     # 12/14・12/20・12/28・1/04・1/10
    assert set(pred["session_id"]) == window                       # 11/30・12/13（SES005・006）と 1/11（SES012）は点数なし
    # 12/14 の日は、それより前のすべての日（11/30・12/13 を含む）で学習する
    m = pred[(pred["scheme"] == "T_timeseries") & (pred["condition"] == "mean_rpe") & (pred["session_id"] == "SES007")
             & (pred["train_set"] == "rpe>=5")]
    assert len(m) == 7 and np.allclose(m["pred"], df.loc[df["date"] < "2026-12-14", "rpe"].mean())
    t = pc[pc["scheme"] == "T_timeseries"].set_index("comparison")
    assert (t["n_units"] == 5).all()                               # 比べた日は 12/14〜1/10 の 5 日だけ
    assert t.loc["I − V", "n"] == ((df["session_id"].isin(window)) & (df["rpe"] >= 6)).sum()   # 評価したセットもその 5 日のものだけ
    assert not t.loc["I − V", "judgment"].startswith("判定しない")   # 5 日あれば判定する（最低 5 日は変えていない）
    assert "2027-01-10 より後に測った 1 日・7 セットは使わない" in report
    assert "確証的分析の結論ではない" not in report
    assert "確かめに使う日（2026-12-14〜2027-01-10 に測った日。計画 §0）のすべて" in report

    pred, pc, report = run("2026-11-30", "models_old_command")
    assert set(pred["session_id"]) == window | {"SES005", "SES006"}
    t = pc[pc["scheme"] == "T_timeseries"].set_index("comparison")
    assert (t["n_units"] == 7).all()
    assert t.loc["I − V", "n"] == ((df["session_id"].isin(window | {"SES005", "SES006"})) & (df["rpe"] >= 6)).sum()
    assert "確証的分析の結論ではない" in report


def test_report_records_the_code_version_and_the_input_fingerprint(tmp_path):
    """だれが回しても同じ数字が出たかを後で確かめられるように（分析計画 §12 の 3）、コードの版（git のコミット）と
    入力の SHA-256（中身が 1 バイトでも違えば変わる値）を出す。git で読めない所では「不明」。
    乱数の出し方や計算はライブラリの版で変わりうるので、Python と numpy・pandas・scikit-learn の版も出す"""
    import re
    import hashlib
    import platform
    import sklearn
    import train_rpe_model as trm
    f = tmp_path / "x.csv"
    f.write_bytes(b"a,b\n1,2\n")
    assert trm.file_sha256(f) == hashlib.sha256(b"a,b\n1,2\n").hexdigest()
    assert trm.code_version(tmp_path).startswith("不明")
    assert re.match(r"[0-9a-f]{40}", trm.code_version(SCRIPT_DIR.parent))
    v = trm.library_versions()
    for name, ver in (("Python", platform.python_version()), ("numpy", np.__version__),
                      ("pandas", pd.__version__), ("scikit-learn", sklearn.__version__)):
        assert f"{name} {ver}" in v


# ---------------------------------------------------------------------------
# 分析計画 §12 の 2（2026-12-04）: 動画と IMU の一致に、セットを単位にしたブートストラップの 95 % 信頼区間と、
# IMU だけでレップを区切ったときの比較を足す。§6 の「確かめに使う日だけの値」を出すため、日付で絞れるようにする
# ---------------------------------------------------------------------------
def two_set_reps(diff_second=0.2) -> pd.DataFrame:
    """2 セット × 10 レップ。IMU はどれも 0.5、動画は 1 セット目が IMU と同じ、2 セット目が diff_second だけ大きい"""
    import compare_video_imu as cv
    rows = []
    for ses, d in (("SES001", 0.0), ("SES002", diff_second)):
        for rep in range(1, 11):
            row = {"subject_id": "S001", "session_id": ses, "set_no": 1, "rep": rep}
            for k, _, _, _ in cv.METRICS:
                row[f"imu_{k}"], row[f"vid_{k}"], row[f"diff_{k}"] = 0.5, 0.5 + d, d
            rows.append(row)
    return pd.DataFrame(rows)


def test_summarize_adds_intervals_that_resample_sets():
    """ずれの平均（動画 − IMU）と倍率（動画 ÷ IMU）の 95 % 信頼区間は、セットをまとめて選び直す（同じセットのレップは似るため）。
    ずれが 0 のセットと 0.2 のセットなら、選び直したずれの平均は 0・0.1・0.2 のどれかなので、区間は 0〜0.2、倍率は 1.0〜1.4
    （レップを 1 つずつ選び直すと 0.06〜0.14 くらいに狭く出る）。今までの列の値は変えない。同じ乱数の種なら同じ。
    セットの列が無い表では NaN"""
    import compare_video_imu as cv
    reps = two_set_reps()
    s = cv.summarize(reps).set_index("metric").loc["mcv"]
    assert np.isclose(s["bias"], 0.1) and np.isclose(s["ratio"], 1.2)
    assert np.isclose(s["bias_ci_low"], 0.0) and np.isclose(s["bias_ci_high"], 0.2)
    assert np.isclose(s["ratio_ci_low"], 1.0) and np.isclose(s["ratio_ci_high"], 1.4)
    assert cv.summarize(reps).equals(cv.summarize(reps))
    s2 = cv.summarize(reps.drop(columns=["session_id", "set_no"])).set_index("metric").loc["mcv"]
    assert np.isnan(s2["bias_ci_low"]) and np.isnan(s2["ratio_ci_high"]) and np.isclose(s2["bias"], 0.1)


def test_match_reps_pairs_each_video_rep_with_the_nearest_imu_rep():
    """IMU だけで区切ったレップと動画のレップは、底の時刻（IMU の時刻 − 時刻合わせのずれ）が近いものを 1 対 1 で組にする。
    動画の 2 回目に近い IMU のレップが無ければ組にしない（IMU の取りこぼし）。IMU にだけあるレップ（7.5 秒）も組にしない。
    1 つの動画のレップに IMU のレップが 2 つ近ければ、近い方（+0.02 秒）だけ。底が取れなかったレップ（None）は飛ばす"""
    import compare_video_imu as cv
    pairs = cv.match_reps([1.0, 3.0, 5.0, None], [11.05, 15.02, 17.5, 15.3, None], off=10.0, tol=0.5)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0), (2, 1)]
    assert np.allclose([g for _, _, g in pairs], [0.05, 0.02])


def test_imu_rep_velocity_returns_where_each_rep_starts():
    """IMU だけで数えたレップの区間を決めるため、各レップの下降の始まり（starts）も返す。始まり < 底 < 上昇のピーク ≤ ロックアウト"""
    imu, _, _ = make_imu(n_reps=5)
    m = ef.imu_rep_velocity(imu, expected_reps=5)
    assert m["rep_source"] == "imu" and len(m["starts"]) == len(m["peaks"]) == 5
    assert (m["starts"] < m["bottoms"]).all() and (m["bottoms"] < m["peaks"]).all() and (m["peaks"] <= m["limits"]).all()


def test_compare_set_imu_only_segments_reps_without_video_windows(monkeypatch):
    """IMU だけで区切ったときの比較: IMU の速度とレップの区間を、動画のレップの区間を使わずに決める（imu_rep_velocity に
    rep_windows を渡さない）。肩とバーが同じ動きで換算の倍率も正しい合成データなら、5 レップすべてが組になり、MCV の倍率は 1 に近い"""
    import compare_video_imu as cv
    kp, _ = make_keypoints(n_reps=5, lead=1.0, tail=1.0)
    imu, _ = imu_with_walkout_and_rack()
    imu = m5_like_receive(imu)
    feat = {**ef.compute_pose_features(kp, 720, 1280, 30.0, view="front", expected_reps=5),
            **ef.sync_video_imu(kp, 720, 1280, 30.0, imu)}
    height_cm = 0.45 / 0.9 / ef.SHOULDER_ANKLE_RATIO * 100
    seen, real = [], ef.imu_rep_velocity

    def spy(*a, **k):
        seen.append(k.get("rep_windows"))
        return real(*a, **k)
    monkeypatch.setattr(ef, "imu_rep_velocity", spy)
    rows, counts = cv.compare_set_imu_only(feat, kp, 720, 1280, 30.0, imu, height_cm, expected_reps=5)
    assert seen == [None]
    assert counts == {"n_video": 5, "n_imu": 5, "n_matched": 5}
    r = pd.DataFrame(rows)
    assert list(r["rep"]) == [1, 2, 3, 4, 5] and r["bottom_gap_s"].abs().max() < 0.25
    s = cv.summarize(r).set_index("metric")
    assert abs(s.loc["mcv", "ratio"] - 1) < 0.05 and abs(s.loc["ascent_s", "bias"]) < 0.1


def test_compare_video_imu_selects_days_and_names_outputs_by_them():
    """§6 の「確かめに使う日だけの値」: --from / --to（その日を含む）で日を絞る（日付の無いセットは使わない）。
    絞ったときは出力の名前に人と日の範囲を付ける（全部の日の出力を上書きしない）。絞らなければ今までと同じ名前"""
    import compare_video_imu as cv
    df = pd.DataFrame({"subject_id": ["S001", "S001", "S001", "S002", "S001"],
                       "date": ["2026-11-29", "2026-11-30", "2027-01-11", "2026-12-01", None]})
    assert list(cv.select_rows(df, "S001", "2026-11-30", "2027-01-10").index) == [1]
    assert list(cv.select_rows(df, None, None, "2027-01-10").index) == [0, 1, 3]
    assert list(cv.select_rows(df, None, None, None).index) == [0, 1, 2, 3, 4]
    assert cv.out_suffix("S001", "2026-11-30", "2027-01-10") == "_S001_20261130-20270110"
    assert cv.out_suffix(None, None, "2027-01-10") == "_all_first-20270110"
    assert cv.out_suffix("S001", None, None) == "" and cv.out_suffix(None, None, None) == ""


def test_plan_counts_calendar_days_when_multiple_sessions_are_on_same_day():
    import train_rpe_model as trm
    rows = []
    subjects = ["S001"] * 6
    dates = ["2026-12-14", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    for method in ("I", "V"):
        condition, model = trm.PLAN_METHODS[method]
        for j, (sid, day) in enumerate(zip(subjects, dates)):
            session = f"SES{j:03}"
            rows.append(dict(scheme=trm.PLAN_SCHEMES[0], condition=condition, model=model,
                             train_set="all", subject_id=sid, session_id=session, set_no=1,
                             fold=f"{sid}/{session}", analysis_day=day, rpe=7.0, pred=7.0))
    rows.append(dict(rows[0], scheme="B_loso", analysis_day=None))
    pred = pd.DataFrame(rows)
    four = trm.plan_table(pred[pred["analysis_day"] != "2026-12-18"], "all", "all", None, n_boot=50).iloc[0]
    five = trm.plan_table(pred, "all", "all", None, n_boot=50).iloc[0]
    assert (four["n"], four["n_units"]) == (5, 4)
    assert (five["n"], five["n_units"]) == (6, 5)
    assert four["judgment"] == trm.plan_judgment(trm.PLAN_MAIN, 0, 0, 4)
    assert five["judgment"] == trm.plan_judgment(trm.PLAN_MAIN, 0, 0, 5)


# ---------------------------------------------------------------------------
# 1/11 の本解析に使う統合候補（exp/confirmatory-integration。2026-12-15）の、社員①（Claude Code）の自己確認。
# Codex の独立の確認の代わりにはならない。どれも合成データだけ（実データは読まない）
# ---------------------------------------------------------------------------
def test_day_t_interval_is_the_textbook_t_interval_when_days_have_equal_sets():
    """§5 の区間を、別の作り方と突き合わせる。どの日もセットの数が同じ（c）なら、差 D は日ごとの差のただの平均、標準誤差は
    √(k/(k−1) × Σ(c(d − D))²) ÷ (k c) = 日ごとの差の標準偏差 ÷ √k で、教科書どおりの 1 標本の t 区間（scipy）と同じになる。
    セットの数が違う 2 日の例は手で計算: 日ごとの外れの差の合計 (2, 0)、セット (1, 3) → D = 0.5、u = (1.5, −1.5)、
    標準誤差 = √(2/1 × 4.5) ÷ 4 = 0.75、区間 = 0.5 ± t（自由度 1）× 0.75"""
    import train_rpe_model as trm
    from scipy import stats
    rng = np.random.default_rng(42)                     # AGENTS.md の SEED = 42
    for k in (5, 8, 14):
        d, c = rng.normal(0.02, 0.15, k), 3             # 日ごとの MAE の差（I − V）と、1 日のセットの数
        lo, hi, se, t = trm.day_t_interval(d * c, np.full(k, c))
        assert (lo, hi) == pytest.approx(stats.t.interval(0.95, k - 1, loc=d.mean(), scale=stats.sem(d)), abs=1e-12)
        assert se == pytest.approx(stats.sem(d), abs=1e-12)
    lo, hi, se, t = trm.day_t_interval([2.0, 0.0], [1, 3])
    assert se == pytest.approx(0.75, abs=1e-12) and t == pytest.approx(12.706204736174694, rel=1e-12)
    assert (lo, hi) == pytest.approx((0.5 - t * 0.75, 0.5 + t * 0.75), abs=1e-12)


def test_integration_counts_same_day_once_and_closes_at_jan10_without_score_to(tmp_path):
    """評価スクリプトを最後まで回す（合成データ）。S001 の 12 セッションのうち、確かめに使う日（12/14〜1/10）の中が 6 セッション・5 日
    （12/20 に 2 回測った）、外が 12/13 と 1/11 など。
    - --score-to を付け忘れても（--score-from 2026-12-14 だけ）1/10 で締める。1/11 は点数にも学習にも使わず、確証的分析の結論として書く
    - 同じ日の 2 回は 1 日に数える。比べた日は 5（セッションの 6 ではない）。report.md の「点数を付けた日」も 5 日
    - 日を 1 つずつ外す評価（A）で 12/20 の 1 回目を当てるときは、同じ日の 2 回目も学習から外す（平均の RPE で当てる mean_rpe が、
      12/20 と 1/11 の外のセットの平均になる）
    - 始まりを 12/20 にすると比べた日は 4 日（12/20・12/28・1/04・1/10。セッションは 5）なので判定しない"""
    dates = ["2026-10-15", "2026-10-20", "2026-11-20", "2026-11-29", "2026-12-13", "2026-12-14",
             "2026-12-20", "2026-12-20", "2026-12-28", "2027-01-04", "2027-01-10", "2027-01-11"]
    df = synthetic_features(seed=3)
    df = df[df["subject_id"] == "S001"].copy()
    df["date"] = df["session_id"].map({f"SES{i + 1:03d}": d for i, d in enumerate(dates)})
    csv = tmp_path / "features_all.csv"
    df.to_csv(csv, index=False)
    window = {f"SES{i:03d}" for i in range(6, 12)}                # 12/14〜1/10 の 6 セッション（SES007・008 が 12/20）

    def run(score_from, out):
        r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                            "--output-dir", str(tmp_path / out), "--kmax", "2", "--n-boot", "500",
                            "--score-from", score_from],                  # --score-to は付けない
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        o = next((tmp_path / out).iterdir())
        return (pd.read_csv(o / "predictions.csv"), pd.read_csv(o / "plan_comparisons.csv").fillna(""),
                (o / "report.md").read_text(encoding="utf-8"))

    pred, pc, report = run("2026-12-14", "from_dec14")
    assert "--score-to が無いので、確かめに使う日の終わり（2027-01-10。計画 §0）で締めた。" in report
    assert "2027-01-10 より後に測った 1 日・7 セットは使わない" in report
    assert set(pred["session_id"]) == window                       # 1/11（SES012）はどの評価の予測にも無い
    assert f"2026-12-14〜2027-01-10（その日を含む。5 日・{int(df['session_id'].isin(window).sum())} セット" in report
    t = pc[pc["scheme"] == "T_timeseries"].set_index("comparison")
    assert (t["n_units"] == 5).all() and not t.loc["I − V", "judgment"].startswith("判定しない")
    assert "確証的分析の結論ではない" not in report
    a = pred[(pred["scheme"] == "A_within") & (pred["condition"] == "mean_rpe") & (pred["train_set"] == "all")
             & (pred["session_id"] == "SES007")]
    others = df[(df["date"] != "2026-12-20") & (df["date"] <= "2027-01-10")]
    assert len(a) and np.allclose(a["pred"], others["rpe"].mean())

    _, pc4, report4 = run("2026-12-20", "from_dec20")
    t4 = pc4[pc4["scheme"] == "T_timeseries"].set_index("comparison")
    assert t4.loc["I − V", "n_units"] == 4
    assert t4.loc["I − V", "judgment"] == "判定しない（比べた日が 4 日で、5 日未満）"
    assert "確証的分析の結論ではない" in report4                     # 12/14 を落としているので確かめの結論ではない


# ---------------------------------------------------------------------------
# 監査 A4・D3（社員② Codex の独立の確認。2026-12-16）の回帰テスト。合成データだけ（実データは読まない）。
# 学習・点数の範囲を入力全体（全 ID・全日）の RPE で選んでいたので、ほかの人の RPE で本人の予測の下限と判定が変わり（A4）、
# RPE 6 以上のセットが無い入力では、点数を付けるセットが 0 でも 5 日分の判定が出た（D3）
# ---------------------------------------------------------------------------
PLAN_DAYS = ["2026-12-14", "2026-12-20", "2026-12-24", "2027-01-04", "2027-01-10"]   # 確かめに使う日の中の 5 日


def plan_rows(spec) -> pd.DataFrame:
    """[(人, セッション, 日付, RPE, IMU の最後のレップの速度, 動画の最後のレップの速度), ...] → 評価スクリプトの入力
    （品質の基準で外れない最小の列。重さ・回数・%1RM はどのセットも同じ）"""
    d = pd.DataFrame(spec, columns=["subject_id", "session_id", "date", "rpe", "imu_last_rep_mcv_mps", "pose_last_rep_mcv_bl"])
    d["set_no"] = d.groupby(["subject_id", "session_id"]).cumcount() + 1
    return d.assign(weight_kg=100.0, reps_completed=5, pct_1rm=0.667, modality="imu+video",
                    imu_first_rep_mcv_mps=d["imu_last_rep_mcv_mps"], pose_first_rep_mcv_bl=d["pose_last_rep_mcv_bl"])


def run_plan(tmp_path, name, df):
    """§12 の 3 の 1 本目と同じ日付の指定で回す（--kmax・--n-boot は時間を縮めるため。t 区間と判定には効かない）。
    返すのは予測・計画の表（無ければ None）・report.md"""
    csv = tmp_path / f"{name}.csv"
    df.to_csv(csv, index=False)
    r = subprocess.run([sys.executable, str(SCRIPT_DIR / "train_rpe_model.py"), "--input", str(csv),
                        "--output-dir", str(tmp_path / name), "--kmax", "2", "--n-boot", "200",
                        "--score-from", "2026-12-14", "--score-to", "2027-01-10"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    o = next((tmp_path / name).iterdir())
    pred = pd.read_csv(o / "predictions.csv") if (o / "predictions.csv").exists() else pd.DataFrame()
    pc = pd.read_csv(o / "plan_comparisons.csv").fillna("") if (o / "plan_comparisons.csv").exists() else None
    return pred, pc, (o / "report.md").read_text(encoding="utf-8")


def test_plan_range_is_fixed_and_other_ids_rpe_does_not_change_s001(tmp_path):
    """監査 A4: 分析計画の判定は、学習 RPE 5 以上・予測 5〜10・点数 RPE 6 以上（計画 §2）。入力全体に RPE 5 未満が無くても下限は 5 で、
    ほかの人（S002）の行の RPE（12/13 の 5 か 4、1/11 の 4）で、本人の予測と計画の表は変わらない。
    例は監査の追加検証と同じ: 期間前に 3 セット（RPE 6・7・8、IMU 0.6・0.5・0.4 m/s、動画 0.30・0.25・0.20）、12/14 は IMU 0.8・動画 0.35・
    申告 6（直線の当てはめのままなら I = 4、V = 5。5〜10 に収めるので両方 5）、後の 4 日は IMU 0.5・動画 0.25・申告 7"""
    from scipy import stats
    s001 = [("S001", "PRE", "2026-11-29", r, i, v) for r, i, v in [(6, 0.6, 0.30), (7, 0.5, 0.25), (8, 0.4, 0.20)]]
    s001 += [("S001", "W1", PLAN_DAYS[0], 6, 0.8, 0.35)]
    s001 += [("S001", f"W{k}", d, 7, 0.5, 0.25) for k, d in enumerate(PLAN_DAYS[1:], start=2)]
    others = {"alone": [], "s002_rpe5": [("S002", "X1", "2026-12-13", 5, 0.5, 0.25)],
              "s002_rpe4": [("S002", "X1", "2026-12-13", 4, 0.5, 0.25)],
              "s002_late4": [("S002", "X1", "2027-01-11", 4, 0.5, 0.25)]}
    plans = {}
    for name, rows in others.items():
        pred, plans[name], _ = run_plan(tmp_path, name, plan_rows(s001 + rows))
        first = pred[(pred["scheme"] == "T_timeseries") & (pred["condition"] == "imu_lrv")
                     & (pred["subject_id"] == "S001") & (pred["analysis_day"] == PLAN_DAYS[0])]
        # 判定に使う RPE 5 以上は 5 に収める。全 RPE の参考の予測は下限 1 のまま（判定には使わない）
        assert first.set_index("train_set")["pred"].to_dict() == pytest.approx({"all": 4.0, "rpe>=5": 5.0}), name
    for name in others:
        assert plans[name].equals(plans["alone"]), name
    t = plans["alone"].set_index(["scheme", "comparison"]).loc[("T_timeseries", "I − V")]
    assert (t["train_set"], t["eval_set"], t["n"], t["n_units"]) == ("rpe>=5", "rpe>=6", 5, 5)
    # 計画の文（§2・§5）だけからの計算（評価スクリプトを使わない）: 日ごとに、前の日の RPE 5 以上で直線を当てはめ、5〜10 に収める
    rows = pd.DataFrame(s001, columns=["sid", "ses", "date", "rpe", "i", "v"])
    diffs = []
    for day in PLAN_DAYS:
        tr, te = rows[(rows["date"] < day) & (rows["rpe"] >= 5)], rows[rows["date"] == day].iloc[0]
        p = {c: float(np.clip(np.polyval(np.polyfit(tr[c], tr["rpe"], 1), te[c]), 5, 10)) for c in ("i", "v")}
        diffs.append(abs(p["i"] - te["rpe"]) - abs(p["v"] - te["rpe"]))
    d, half = np.mean(diffs), stats.t.ppf(0.975, 4) * stats.sem(diffs)   # 1 日 1 セットなら §5 の標準誤差 = 日ごとの差の標準誤差
    assert (t["diff"], t["ci_low"], t["ci_high"]) == pytest.approx((d, d - half, d + half), abs=1e-9)
    assert t["judgment"] == "IMU と同じくらい当たる"


def test_plan_gives_no_judgment_without_scored_sets_and_skips_rpe5_only_days(tmp_path):
    """監査 D3: 点数を付けるのは本人（S001）の RPE 6 以上のセットだけで、比べた日はそのセットがある日（計画 §2・§5）。
    - 全行 RPE 5（点数を付けるセットが 0）なら判定を出さない。ほかの人の 12/13 の行が RPE 6 でも同じ
    - RPE 5 だけの日は比べた日に数えない。RPE 5 と 6 がある日は、RPE 6 のセットだけに点数を付ける"""
    low = [("S001", "PRE", "2026-11-29", 5, 0.6 - 0.05 * k, 0.30 - 0.02 * k) for k in range(3)]
    low += [("S001", f"W{k}", d, 5, 0.55 - 0.03 * k, 0.27 - 0.01 * k) for k, d in enumerate(PLAN_DAYS, start=1)]
    for name, rows in {"all_rpe5": low, "s002_rpe6": low + [("S002", "X1", "2026-12-13", 6, 0.5, 0.25)]}.items():
        _, pc, report = run_plan(tmp_path, name, plan_rows(rows))
        assert pc is None or not (pc["comparison"] == "I − V").any(), name
        assert "### 判定" not in report and "IMU と同じくらい当たる" not in report, name
    # 12/14・12/24 は RPE 5 だけ、1/10 は RPE 5 と 6。RPE 6 以上がある日は 12/18・12/20・12/28・1/04・1/10 の 5 日
    mixed = [("S001", "PRE", "2026-11-29", r, i, v) for r, i, v in [(6, 0.6, 0.30), (7, 0.5, 0.25), (8, 0.4, 0.20)]]
    mixed += [("S001", f"W{k}", d, r, i, v) for k, (d, r, i, v) in enumerate([
        ("2026-12-14", 5, 0.70, 0.34), ("2026-12-18", 6, 0.62, 0.31), ("2026-12-20", 7, 0.52, 0.26),
        ("2026-12-24", 5, 0.72, 0.35), ("2026-12-28", 7, 0.49, 0.24), ("2027-01-04", 8, 0.41, 0.21)], start=1)]
    mixed += [("S001", "W7", "2027-01-10", 5, 0.71, 0.35), ("S001", "W7", "2027-01-10", 6, 0.60, 0.29)]
    _, pc, _ = run_plan(tmp_path, "mixed", plan_rows(mixed))
    t = pc.set_index(["scheme", "comparison"]).loc[("T_timeseries", "I − V")]
    assert (t["n"], t["n_units"]) == (5, 5)              # RPE 5 の 3 セット（12/14・12/24・1/10）は点数にも日の数にも入らない
    assert not t["judgment"].startswith("判定しない")


# ---------------------------------------------------------------------------
# 社員② Codex の再監査（2026-12-16）の回帰テスト。合成データだけ。両方で予測したセットが 0 件の組があると、
# report.md の計画の表で ±1 以内の件数（率 NaN × 0 件）を整数にするところで止まった（ValueError。終了コード 1、report.md なし）
# ---------------------------------------------------------------------------
PRE3 = [("S001", "PRE", "2026-11-29", r, i, v) for r, i, v in [(6, 0.6, 0.30), (7, 0.5, 0.25), (8, 0.4, 0.20)]]   # RPE = 12 − 10 × IMU = 12 − 20 × 動画


def plan_report_rows(report: str, comparison: str) -> list:
    """report.md の計画の表（時系列に沿った評価・日を外す評価）で、その比べ方の行のセル"""
    return [[c.strip() for c in s.strip().strip("|").split("|")] for s in report.splitlines()
            if s.startswith(f"| {comparison}")]


def test_plan_report_finishes_when_no_set_is_predicted_by_both(tmp_path):
    """共通 0 ペア: 12/14 の 1 セット目は IMU だけ、2 セット目は動画だけ。I にも V にも予測はあるが、同じセットが無いので
    I − V は 0 セット・0 日で判定しない。±1 以内の率は 0 % ではなく出せないので「対象 0 件のため集計なし」と書き、report.md を最後まで書く"""
    rows = PRE3 + [("S001", "W1", PLAN_DAYS[0], 6, 0.55, np.nan), ("S001", "W1", PLAN_DAYS[0], 8, np.nan, 0.27)]
    pred, pc, report = run_plan(tmp_path, "zero", plan_rows(rows))
    t = pred[(pred["scheme"] == "T_timeseries") & (pred["train_set"] == "rpe>=5")]
    assert set(t.loc[t["condition"] == "imu_lrv", "set_no"]) == {1} and set(t.loc[t["condition"] == "video_lrv", "set_no"]) == {2}
    t = pc.set_index(["scheme", "comparison"]).loc[("T_timeseries", "I − V")]
    assert (t["n"], t["n_units"], t["judgment"]) == (0, 0, "判定しない（比べた日が 0 日で、5 日未満）")
    iv = plan_report_rows(report, "I − V")
    assert len(iv) == 1 and iv[0][3] == "対象 0 件のため集計なし" and iv[0][5:8] == ["—", "—", "—"]   # 差 ／ 前の版の区間・MAE・±1 以内
    assert "**判定しない（比べた日が 0 日で、5 日未満）**（対象 0 件のため集計なし）" in report
    assert "nan" not in report.lower()                   # 参考の MAE の区間の表の I と V の差も、nan と書かない


def test_plan_report_counts_one_common_set(tmp_path):
    """1 ペア: 上の 2 セット目に IMU を戻すと、I − V は 1 セット・1 日（判定しない）。±1 以内は件数のまま
    （申告 8 に対して I = 12 − 10 × 0.44 = 7.6 は ±1 以内、V = 12 − 20 × 0.27 = 6.6 は外れ）"""
    rows = PRE3 + [("S001", "W1", PLAN_DAYS[0], 6, 0.55, np.nan), ("S001", "W1", PLAN_DAYS[0], 8, 0.44, 0.27)]
    _, pc, report = run_plan(tmp_path, "one", plan_rows(rows))
    t = pc.set_index(["scheme", "comparison"]).loc[("T_timeseries", "I − V")]
    assert (t["n"], t["n_units"], t["judgment"]) == (1, 1, "判定しない（比べた日が 1 日で、5 日未満）")
    iv = plan_report_rows(report, "I − V")
    assert len(iv) == 1 and iv[0][3] == "-1.00" and iv[0][6:8] == ["0.40 / 1.40", "1/1 / 0/1"]
    assert "集計なし" not in report


def test_plan_report_keeps_main_comparison_when_a_secondary_has_no_common_set(tmp_path):
    """主比較成立・副比較 0 ペア: I − V は 5 日・5 セットで判定できる。P（前回の申告から当てる）は重さのあるセットしか当てず、
    重さがあるのは動画の無い 12/14 の 1 セット目だけなので、V − P は 0 セット。V − P は集計なし・判定しないで、I − V の行と判定はそのまま。
    対照: 12/14 の 2 セット目に重さを戻すと V − P は 1 セットになり、I − V の行は同じ"""
    rows = PRE3 + [("S001", "W1", PLAN_DAYS[0], 7, 0.50, np.nan)]
    rows += [("S001", f"W{k}", d, r, i, v) for k, (d, r, i, v) in enumerate(zip(
        PLAN_DAYS, [7, 8, 6, 7, 8], [0.50, 0.42, 0.58, 0.49, 0.41], [0.26, 0.20, 0.31, 0.24, 0.21]), start=1)]
    gap = plan_rows(rows)
    gap.loc[(gap["date"] >= PLAN_DAYS[0]) & gap["pose_last_rep_mcv_bl"].notna(), "weight_kg"] = np.nan
    pair = gap.copy()
    pair.loc[(pair["session_id"] == "W1") & (pair["set_no"] == 2), "weight_kg"] = 100.0
    out = {name: run_plan(tmp_path, name, df) for name, df in {"gap": gap, "pair": pair}.items()}
    pc = {name: o[1].set_index(["scheme", "comparison"]) for name, o in out.items()}
    assert [pc[name].loc[("T_timeseries", "V − P"), "n"] for name in pc] == [0, 1]
    iv = {name: pc[name].xs("I − V", level="comparison") for name in pc}
    assert iv["gap"].to_dict() == iv["pair"].to_dict()    # 値で比べる（V − P の行の空欄で、列の型だけが変わる）
    main = iv["gap"].loc["T_timeseries"]
    assert (main["n"], main["n_units"]) == (5, 5) and not main["judgment"].startswith("判定しない")
    report = out["gap"][2]
    assert f"**{main['judgment']}**" in report            # 主な問いの判定は出る
    vp = plan_report_rows(report, "V − P")
    assert len(vp) == 1 and vp[0][3] == "対象 0 件のため集計なし"
    assert "**判定しない（比べた日が 0 日で、5 日未満）**（対象 0 件のため集計なし）" in report
    assert "nan" not in report.lower()
