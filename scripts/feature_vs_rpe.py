# -*- coding: utf-8 -*-
"""
=============================================================================
 動画の特徴ごとに、RPE との関係を 1 つずつ確かめる（探索的分析。研究コンテキスト §7.12、2026-12-04）

 評価スクリプト（train_rpe_model.py）の動画の特徴 22 個（VIDEO_FEATURES）から最後のレップの速度を除いた 21 個
 （速さ 6・時間 4・正面から見た姿勢 11）について、特徴ごとに次を出す:
   ① 同じ日の中での RPE との相関: 日ごとの平均を引いてから相関を取る（日によって回数や調子が違う分を除く）。
      セットが 1 つの日は入らない
   ② 最後のレップの速度の分を除いた RPE との相関（偏相関）: 特徴と RPE のそれぞれから、最後のレップの速度で
      説明できる分を回帰で除き、残りどうしの相関を取る（速度から見込む RPE と申告のずれを、その特徴で説明できるか）
   ③ 最後のレップの速度だけの線形回帰にその特徴を足したときの MAE の変化（負なら良くなる）。評価 A と同じ当て方
      （日を 1 つずつ外し、残りの日の RPE 5 以上で学習して、外した日の RPE 6 以上を当てる。評価スクリプトの関数をそのまま使う）
 相関は RPE 5 以上のセット（学習に使う範囲）で見る。95 % 区間は日を単位のブートストラップ（日を選び直す）。
 ① で区間が 0 をまたがなかった姿勢の特徴（と --detail で選んだ特徴）は、日ごとの中身も出す
 （いちばんきついセットと、いちばん軽いセットの値の比べ。1 日ずつ抜いたときの ① の範囲）。
 結果を見て、確かめの評価で使う特徴を選び直さない（分析計画 §1 の副の問い 3 は、動画の特徴すべてで比べるまま）。

 ★ 2027-01-10 まで、確かめに使う日（2026-11-30 以降に測った S001 の日）を入れて回した結果は本人に見せない
   （分析計画 §10 の 3）。既定では 2026-11-29 までの日だけを使う（--last-day）。入れて回すと画面に注意を出す。

 入力: outputs/features_all.csv（run_pipeline.py / aggregate_features.py の出力）
 出力: 画面の結果と outputs/feature_vs_rpe_<被験者>_until<最後の日>.csv（--out で変更）
       （列: r_raw = RPE との相関（日をまたいで）、r_within = ①、r_partial = ②、d_mae = ③、*_lo / *_hi = 95 % 区間、
        r_reps / r_lrv = 回数・最後のレップの速度との相関、days_better / days_worse = ③ が良くなった日・悪くなった日の数）

 使い方:
   python scripts\\feature_vs_rpe.py                                # S001、2026-11-29 までの日（研究コンテキスト §7.12 の数字が出る）
   python scripts\\feature_vs_rpe.py --last-day 2026-11-20          # 使う日を絞る
   python scripts\\feature_vs_rpe.py --detail pose_max_hip_tilt_deg # 日ごとの中身も出す特徴を足す
   python scripts\\feature_vs_rpe.py --n-boot 2000 --seed 0         # 区間の選び直しの回数・乱数の種（既定値）
=============================================================================
"""

import sys
import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import train_rpe_model as T     # 評価 A と同じ読み込み・外すセット・学習の部品を使う

SCRIPT_DIR = Path(__file__).resolve().parent
# プロジェクトルート: scripts/ 配下にあれば親、直下にあれば自分
PROJECT_ROOT = SCRIPT_DIR.parent if (SCRIPT_DIR.parent / "data").is_dir() else SCRIPT_DIR
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "features_all.csv"

EXPLORATORY_LAST_DAY = "2026-11-29"   # 探索的分析の最後の日（分析計画の冒頭）。これより後の S001 の日は確かめに使う
CONFIRM_FIRST_DAY = "2026-11-30"
UNBLIND_DAY = "2027-01-10"            # この日まで、確かめに使う日の結果を本人に見せない（分析計画 §10 の 3）
TRAIN_MIN, SCORE_MIN = 5.0, 6.0       # 学習は RPE 5 以上、点数は RPE 6 以上（D34。評価 A の主結果と同じ）
LRV = T.VIDEO_LRV

# 特徴 → (グループ, 画面に出す名前)。順番を変えると乱数の使い方が変わり、区間の数字が変わる
FEATURES = {
    "pose_first_rep_mcv_bl":         ("速さ", "1 回目の上がる速さ"),
    "pose_mean_rep_mcv_bl":          ("速さ", "全レップの上がる速さの平均"),
    "pose_first_rep_peak_v_bl":      ("速さ", "1 回目の上がる速さの最大"),
    "pose_mean_rep_peak_v_bl":       ("速さ", "上がる速さの最大（全レップの平均）"),
    "pose_velocity_loss_pct":        ("速さ", "速度低下（1 回目→最後）"),
    "pose_mean_sticking_ratio":      ("速さ", "上がる途中の速さの落ち込み（1 = 落ち込みなし）"),
    "pose_mean_descent_s":           ("時間", "下がる時間"),
    "pose_mean_ascent_s":            ("時間", "上がる時間"),
    "pose_mean_bottom_pause_s":      ("時間", "いちばん下で止まる時間"),
    "pose_ascent_time_ratio":        ("時間", "上がる時間の伸び（最後 ÷ 1 回目）"),
    "pose_mean_depth_bl":            ("姿勢", "深さ（肩の下がり幅、全レップの平均）"),
    "pose_depth_change_bl":          ("姿勢", "深さの変化（最後 − 1 回目）"),
    "pose_mean_hip_knee_dy_bl":      ("姿勢", "いちばん下での腰と膝の高さの差"),
    "pose_min_knee_ankle_ratio":     ("姿勢", "膝の開き ÷ 足首の開き（最小）"),
    "pose_knee_ankle_ratio_change":  ("姿勢", "膝の開き ÷ 足首の開き の変化（最後 − 1 回目）"),
    "pose_max_lateral_shift_bl":     ("姿勢", "腰の左右のずれ（最大）"),
    "pose_lateral_shift_change_bl":  ("姿勢", "腰の左右のずれの変化（最後 − 1 回目）"),
    "pose_max_shoulder_tilt_deg":    ("姿勢", "肩の線の傾き（最大）"),
    "pose_shoulder_tilt_change_deg": ("姿勢", "肩の線の傾きの変化（最後のレップ − 1 回目）"),
    "pose_max_hip_tilt_deg":         ("姿勢", "腰の線の傾き（最大）"),
    "pose_max_trunk_side_lean_deg":  ("姿勢", "胴体の左右の傾き（最大）"),
}
assert set(FEATURES) == set(T.VIDEO_FEATURES) - {LRV}, "評価スクリプトの動画の特徴の一覧と合わない"
GROUPS = ["速さ", "時間", "姿勢"]


# ---------------------------------------------------------------------------
# 相関
# ---------------------------------------------------------------------------
def corr(x, y) -> float:
    """欠けのないセットどうしの相関（5 セット未満か、どちらかが一定なら NaN）"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 5 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def partial_r(x, y, z) -> float:
    """z（列の束。n × k）の分を x と y の両方から回帰で除いた残りどうしの相関（偏相関）"""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(z).any(axis=1)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 6:
        return np.nan
    Z = np.column_stack([np.ones(len(x)), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return corr(rx, ry)


def within_r(x, y, g) -> float:
    """同じ日の中の相関: 日（g）ごとの平均を引いてから取る。セットが 2 つ以上ある日だけ"""
    s = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float), "g": np.asarray(g)}).dropna()
    s = s[s.groupby("g")["x"].transform("size") >= 2]
    if len(s) < 5:
        return np.nan
    return corr((s.x - s.groupby("g").x.transform("mean")).to_numpy(),
                (s.y - s.groupby("g").y.transform("mean")).to_numpy())


def boot_days(sub: pd.DataFrame, stat, rng, n_boot: int) -> tuple:
    """日を単位に選び直して stat(選び直したデータ) を n_boot 回計算し、95 % 区間を返す
    （2 割より多くの回で計算できなければ区間なし）"""
    days = sub["session_id"].unique()
    idx = {s: sub.index[sub["session_id"] == s] for s in days}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(days, size=len(days), replace=True)
        bs = sub.loc[np.concatenate([idx[s] for s in pick])].reset_index(drop=True)
        vals.append(stat(bs))
    vals = np.array(vals, float)
    if np.isnan(vals).mean() > 0.2:
        return np.nan, np.nan
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


# ---------------------------------------------------------------------------
# 評価 A と同じ当て方
# ---------------------------------------------------------------------------
def loso_errors(d: pd.DataFrame, sets: dict, train_min=TRAIN_MIN, score_min=SCORE_MIN) -> pd.DataFrame:
    """日を 1 つずつ外し、残りの日（RPE train_min 以上）で線形回帰を学習して、外した日（RPE score_min 以上）を当てる。
    sets = {名前: 列のリスト}。セットごとの絶対誤差を err_<名前> に入れて返す"""
    out = []
    for s in T.sessions_in_order(d):
        te = d[(d["session_id"] == s) & (d["rpe"] >= score_min)]
        if te.empty:
            continue
        tr = T.restrict(d[d["session_id"] != s], train_min)
        rec = pd.DataFrame({"session_id": s, "rpe": te["rpe"].to_numpy(float)})
        for name, cols in sets.items():
            res, _ = T.fit_predict("linear", cols, tr, te, T.clip_low(train_min))
            rec[f"err_{name}"] = np.nan if res is None else np.abs(res[0] - rec["rpe"].to_numpy())
        out.append(rec)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["session_id", "rpe"])


# ---------------------------------------------------------------------------
# 読み込み・計算
# ---------------------------------------------------------------------------
def load_sets(path, subject="S001", last_day=EXPLORATORY_LAST_DAY):
    """評価スクリプトと同じ手順で読み込み、動画の最後のレップの速度が使えるセットを返す。
    last_day より後（または日付なし）のセットは使わず、その数も返す"""
    df = pd.read_csv(path)
    df = df.dropna(subset=["rpe"]).copy()
    df["rpe"] = df["rpe"].astype(float)
    df["date"] = df["date"].fillna("").astype(str)
    df = df[df["subject_id"] == subject].copy()
    use = (df["date"] != "") & (df["date"] <= last_day)
    n_later = int((~use).sum())
    df = T.mark_unusable(df[use].copy())
    cond = {"cols": [LRV], "key": [T.VIDEO_KEY], "models": ["linear"], "needs": ["video"]}
    return T.eligible(df, cond).reset_index(drop=True), n_later


def analyze(d: pd.DataFrame, n_boot=2000, seed=0, features=None):
    """特徴ごとの ①②③ と区間。戻り値: (結果の表, 相関に使ったセット, CSV に無いので飛ばした特徴)"""
    features = FEATURES if features is None else features
    a = d[d["rpe"] >= TRAIN_MIN].reset_index(drop=True)      # 相関は学習に使う範囲（RPE 5 以上）で見る
    rng = np.random.default_rng(seed)
    skipped = [f for f in features if f not in d.columns]
    rows = []
    for f, (grp, name) in features.items():
        if f in skipped:
            continue
        x, y, z = a[f].to_numpy(float), a["rpe"].to_numpy(float), a[[LRV]].to_numpy(float)
        st_raw = (lambda s, f=f: corr(s[f], s["rpe"]))
        st_win = (lambda s, f=f: within_r(s[f], s["rpe"], s["session_id"]))
        st_par = (lambda s, f=f: partial_r(s[f], s["rpe"], s[[LRV]]))
        e = loso_errors(d, {"V": [LRV], "Vf": [LRV, f]})
        e["diff"] = e["err_Vf"] - e["err_V"]
        per_day = e.groupby("session_id")[["err_V", "err_Vf"]].mean()
        # 乱数は ① の前の日をまたいだ相関 → ① → ② → ③ の順に使う（順番を変えると区間の数字が変わる）
        raw_ci = boot_days(a, st_raw, rng, n_boot)
        win_ci = boot_days(a, st_win, rng, n_boot)
        par_ci = boot_days(a, st_par, rng, n_boot)
        dm_ci = boot_days(e, lambda s: float(s["diff"].mean()), rng, n_boot)
        rows.append(dict(
            group=grp, feature=f, name=name, n=int(np.isfinite(x).sum()),
            r_raw=corr(x, y), r_raw_lo=raw_ci[0], r_raw_hi=raw_ci[1],
            r_within=within_r(x, y, a["session_id"].to_numpy()), r_within_lo=win_ci[0], r_within_hi=win_ci[1],
            r_partial=partial_r(x, y, z), r_partial_lo=par_ci[0], r_partial_hi=par_ci[1],
            r_reps=corr(x, a["reps_completed"]) if "reps_completed" in a else np.nan,
            r_lrv=corr(x, a[LRV]),
            mae_V=float(e["err_V"].mean()), mae_Vf=float(e["err_Vf"].mean()),
            d_mae=float(e["diff"].mean()), d_mae_lo=dm_ci[0], d_mae_hi=dm_ci[1],
            days_better=int((per_day["err_Vf"] < per_day["err_V"] - 1e-9).sum()),
            days_worse=int((per_day["err_Vf"] > per_day["err_V"] + 1e-9).sum()),
        ))
    return pd.DataFrame(rows), a, skipped


def day_detail(a: pd.DataFrame, f: str) -> dict:
    """日ごとの中身: いちばんきついセット（同じ RPE が複数なら平均）と、いちばん軽いセットの値の比べ。
    1 日ずつ抜いたときの ①（同じ日の中の相関）の範囲と、抜くと関係がいちばん弱くなる（0 に近づく）日も"""
    r_all = within_r(a[f], a["rpe"], a["session_id"])
    drops = {s: within_r(a.loc[a["session_id"] != s, f], a.loc[a["session_id"] != s, "rpe"],
                         a.loc[a["session_id"] != s, "session_id"]) for s in a["session_id"].unique()}
    drops = {s: v for s, v in drops.items() if np.isfinite(v)}
    day_of = a.groupby("session_id")["date"].first()
    out = {"r_within": r_all, "drop_min": np.nan, "drop_max": np.nan, "drop_min_day": None, "drop_max_day": None,
           "weakest_day": None, "weakest_r": np.nan, "days": [], "larger": 0, "smaller": 0, "same": 0}
    if drops:
        lo, hi = min(drops, key=drops.get), max(drops, key=drops.get)
        out.update(drop_min=drops[lo], drop_max=drops[hi], drop_min_day=day_of[lo], drop_max_day=day_of[hi])
        if np.isfinite(r_all) and r_all != 0:
            weak = lo if r_all > 0 else hi          # プラスなら抜いた後がいちばん小さい日、マイナスならいちばん大きい日
            out.update(weakest_day=day_of[weak], weakest_r=drops[weak])
    order = sorted(a["session_id"].unique(), key=lambda s: (day_of[s], s))
    for s in order:
        g = a[a["session_id"] == s]
        if g["rpe"].nunique() < 2:
            continue
        hard = float(g.loc[g["rpe"] == g["rpe"].max(), f].mean())
        light = float(g.loc[g["rpe"] == g["rpe"].min(), f].mean())
        sign = "larger" if hard > light else ("smaller" if hard < light else "same")
        out[sign] += 1
        out["days"].append({"session_id": s, "date": day_of[s], "hardest": hard, "lightest": light, "sign": sign})
    return out


# ---------------------------------------------------------------------------
# 画面に出す
# ---------------------------------------------------------------------------
def excludes_zero(lo, hi) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def print_results(res: pd.DataFrame, a: pd.DataFrame, n_scored: int, n_boot: int):
    print(f"\n相関は RPE {TRAIN_MIN:g} 以上の {len(a)} セット・{a['session_id'].nunique()} 日。"
          f"③ は評価 A と同じ当て方（学習 RPE {TRAIN_MIN:g} 以上、点数は RPE {SCORE_MIN:g} 以上の {n_scored} セット）。"
          f"95 % 区間は日を単位のブートストラップ {n_boot} 回。* = 区間が 0 をまたがない")
    print("① 同じ日の中の相関 ／ ② 最後のレップの速度の分を除いた相関 ／ ③ 速度だけの式に足したときの MAE の変化（負なら良くなる）")
    for g in GROUPS:
        sub = res[res["group"] == g]
        if sub.empty:
            continue
        print(f"\n[{g}]")
        sub = sub.reindex(sub["r_partial"].abs().sort_values(ascending=False).index)
        for r in sub.itertuples():
            mark = lambda lo, hi: "*" if excludes_zero(lo, hi) else " "   # noqa: E731
            print(f"  {r.name}（n = {r.n}）")
            print(f"     ① {T.fmt_ci(r.r_within, r.r_within_lo, r.r_within_hi, signed=True)}{mark(r.r_within_lo, r.r_within_hi)}"
                  f"  ② {T.fmt_ci(r.r_partial, r.r_partial_lo, r.r_partial_hi, signed=True)}{mark(r.r_partial_lo, r.r_partial_hi)}"
                  f"  ③ {T.fmt_ci(r.d_mae, r.d_mae_lo, r.d_mae_hi, signed=True)}{mark(r.d_mae_lo, r.d_mae_hi)}"
                  f"（良くなった日 {r.days_better}・悪くなった日 {r.days_worse}）")
    print()
    for lo, hi, lab in [("r_within_lo", "r_within_hi", "①"), ("r_partial_lo", "r_partial_hi", "②"),
                        ("d_mae_lo", "d_mae_hi", "③")]:
        k = sum(excludes_zero(x, y) for x, y in zip(res[lo], res[hi]))
        pose = res[res["group"] == "姿勢"]
        kp = sum(excludes_zero(x, y) for x, y in zip(pose[lo], pose[hi]))
        print(f"{lab} で区間が 0 をまたがない特徴: {k} / {len(res)}（うち姿勢 {kp} / {len(pose)}）。"
              f"偶然だけでも {len(res)} × 0.05 ≈ {len(res) * 0.05:.1f} 個は出る")


def print_detail(a: pd.DataFrame, f: str):
    name = FEATURES.get(f, ("", f))[1]
    det = day_detail(a, f)
    print(f"\n== 日ごとの中身: {name}（{f}）==")
    if np.isfinite(det["drop_min"]):
        weak = f"（いちばん弱くなるのは {det['weakest_day']} を抜いたとき）" if det["weakest_day"] else ""
        print(f"① {det['r_within']:+.2f}。1 日ずつ抜くと {det['drop_min']:+.2f}〜{det['drop_max']:+.2f}{weak}")
    word = {"larger": "大きい", "smaller": "小さい", "same": "同じ"}
    for r in det["days"]:
        print(f"  {r['date']}: いちばんきついセット {r['hardest']:.3f} ／ いちばん軽いセット {r['lightest']:.3f}"
              f" → きついほうが{word[r['sign']]}")
    print(f"  きついセットのほうが大きい日 {det['larger']}、小さい日 {det['smaller']}、同じ {det['same']}"
          f"（同じ RPE が複数あるときは平均。RPE が 1 種類だけの日は入らない）")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="動画の特徴ごとの RPE との関係（探索的分析）")
    ap.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    ap.add_argument("--subject", type=str, default="S001")
    ap.add_argument("--last-day", type=T.date_arg, default=EXPLORATORY_LAST_DAY,
                    help=f"この日までに測った日だけを使う（既定 {EXPLORATORY_LAST_DAY} = 探索的分析の最後の日）")
    ap.add_argument("--n-boot", type=int, default=2000, help="95 %% 区間の選び直しの回数（既定 2000）")
    ap.add_argument("--seed", type=int, default=0, help="〃 の乱数の種（既定 0。同じ種なら同じ区間）")
    ap.add_argument("--detail", nargs="*", default=[], help="日ごとの中身も出す特徴（列名）")
    ap.add_argument("--out", type=str, default=None, help="結果の CSV（既定 outputs/feature_vs_rpe_<被験者>_until<日>.csv）")
    args = ap.parse_args(argv)

    d, n_later = load_sets(args.input, args.subject, args.last_day)
    print(f"{args.last_day} より後（または日付なし）の {args.subject} のセット: {n_later}（使わない）")
    if d.empty:
        print("使えるセットがありません")
        return 1
    days = sorted(d["date"].unique())
    print(f"使う日（{len(days)} 日）: {', '.join(days)}")
    late = [x for x in days if x >= CONFIRM_FIRST_DAY]
    if args.subject == "S001" and late and date.today().isoformat() < UNBLIND_DAY:
        print(f"★ 注意: 確かめに使う日（{CONFIRM_FIRST_DAY} 以降）を {len(late)} 日入れています。"
              f"{UNBLIND_DAY} まで、この結果を本人に見せない（分析計画 §10 の 3）")
    print(f"動画で使えるセット: {len(d)}（RPE {TRAIN_MIN:g} 以上 {int((d['rpe'] >= TRAIN_MIN).sum())}、"
          f"RPE {SCORE_MIN:g} 以上 {int((d['rpe'] >= SCORE_MIN).sum())}）")
    base = loso_errors(d, {"V": [LRV]})
    if len(base):
        print(f"最後のレップの速度だけで当てたときの MAE: {base['err_V'].mean():.3f}（{len(base)} セット。③ の基準）")

    res, a, skipped = analyze(d, n_boot=args.n_boot, seed=args.seed)
    if skipped:
        print(f"CSV に無いので飛ばした特徴（{len(skipped)}）: {', '.join(skipped)}")
    if res.empty:
        print("確かめられる特徴がありません")
        return 1
    print_results(res, a, len(base), args.n_boot)

    pose = res[res["group"] == "姿勢"]
    auto = [r.feature for r in pose.itertuples() if excludes_zero(r.r_within_lo, r.r_within_hi)]
    for f in auto + [f for f in args.detail if f not in auto]:
        if f in a.columns:
            print_detail(a, f)
        else:
            print(f"\n{f} は CSV に無いので、日ごとの中身を出せません")

    out = Path(args.out) if args.out else \
        PROJECT_ROOT / "outputs" / f"feature_vs_rpe_{args.subject}_until{args.last_day.replace('-', '')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n書き出し: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
