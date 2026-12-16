# -*- coding: utf-8 -*-
"""
=============================================================================
 RPE 推定モデルの学習・評価スクリプト（中間審査の図表をまとめて出す）

 入力: outputs/features_all.csv（run_pipeline.py / aggregate_features.py の出力）

 評価方式（データ量が足りないものは理由を表示してスキップ）:
   A. 本人専用   被験者ごとに Leave-One-Session-Out（その人の他の日だけで学習）
   B. 汎用       Leave-One-Subject-Out（他の人だけで学習し、初めて見る人を予測）
   C. 汎用＋本人 他の人 ＋ その人の最初の k セッションで学習し、残りのセッションを予測
   D. 学習曲線   その人の最初の k セッションだけで学習し、残りを予測（何試技で ±1 RPE か）
   T. 時系列     被験者ごとに、日を 1 日ずつ、その日より前のすべての日だけで学習して当てる（後の日のデータで前の日を当てない。
                 1 日目は前の日が無いので当てない）。分析計画（docs/分析計画.md §4）の主な評価。当て方は計画の 6 つ
                 （PLAN_METHODS）だけで、モデルも計画で決めたもの（2026-12-01）
   ※ どの方式でも、同じセッションのセットが学習とテストにまたがることはない
   ※ C・D の曲線は、各条件を線形回帰（無ければリッジ）で描く。少ないセッションでも学習できるモデルにそろえるため
     （HGB は学習が 10 セット未満だと平均を答えるだけになる。2026-11-05 修正）。A・B の表のいちばん良いモデルとは違うことがある

 比較条件（特徴量セット。MCV = 上昇局面の平均速度）:
   mean_rpe        学習データの RPE の平均をいつも答える  … 比べる基準（これより良くなければ特徴が役に立っていない）
   context         %1RM（無ければ重量）＋ 回数           … RPE 早見表に相当
   prev_e1rm       前回の申告から 1RM を出して当てる（学習しない。分析計画 §3 の P。2026-12-01）
                   … 当てる日より前で RPE 6 以上のセットがあるいちばん近い日（前回）の各セットで
                     推定 1RM = 重さ × (1 + (回数 + (10 − RPE)) ÷ 30)（Epley の式を「あと何回できたか」= 10 − RPE で直したもの）、
                     その中央値から 予測 RPE = 10 − (30 × (推定 1RM ÷ 重さ − 1) − 回数)。5〜10 に収める。
                     回数は実際に挙げた回数（無ければ予定の回数）。重さか回数が無いセットは当てない。
                     A と T だけに出す（B・C・D では前回の日が決まらない）。best.pkl の候補にせず、保存もしない
   imu_velocity    IMU の1レップ目 MCV だけ（線形回帰）
   imu_lrv         IMU の最後のレップの MCV だけ（線形回帰） … VBT でよく使う最終レップの速度
   imu_vbt         IMU の速度の指標一式（1レップ目・最後・平均の MCV、速度低下）＋ 回数 … VBT / Stance 相当
   imu_all         IMU のレップ単位の特徴すべて
   video_velocity  動画の1レップ目 MCV だけ（線形回帰）
   video_lrv       動画の最後のレップの MCV だけ（線形回帰）
   video_vbt       動画の速度の指標一式 ＋ 回数            … 動画だけの VBT
   video_all       動画（骨格）の特徴すべて               … 最終目標（動画だけ）
   imu+video       IMU ＋ 動画
   ※ mean_rpe は比べる基準なので、best.pkl の候補にせず、モデルも保存しない（2026-11-05 追加）
   --with-context で、各条件に %1RM・回数を足した版（*+ctx）も出す
   IMU の条件は IMU のある試技（本人）だけで評価する

 学習データの範囲（RPE 5 未満の軽いセットを学習に入れるか）:
   rpe>=5    RPE 5 以上のセットだけで学習（主結果。図・保存モデルはこちら。--train-min-rpe で変更）
   all       全 RPE で学習（比較用。report.md の「学習データの範囲の比較」の表）
   ※ 2026-11-17 に、主結果を all から rpe>=5 に変えた（ユーザー決定「変えて」）。RPE 4 以下は目安で付けていて
     数字の違い（3 か 4 か）に意味がないので、学習に使わない。4 にまとめる・「4 以下」という情報として使う、も試したが
     当たり方は良くならなかった（8 日・28 セット、参考値）。結果を見て選び直さない（この範囲で固定する）
   ※ テストに使うセットはどちらも同じなので、MAE をそのまま比べられる
   ※ RPE 5 未満のセットが 1 つも無い入力でも、両方を作る（主結果は rpe>=5。2026-12-16、監査 A4。それまでは all だけになり、
     予測の下限が 1 になっていた。入力全体を見ていたので、ほかの人の RPE 4 が 1 行あるかで本人の予測と判定が変わった）
   ※ rpe>=5 で学習したモデルは 5 未満を予測しない（予測を 5〜10 に収める。5 と出たら「5 以下」の意味）
 評価の範囲:
   all       テストの全セット
   rpe>=6    RPE 6 以上のセットだけ（実際にトレーニングで使う範囲。主結果。--eval-min-rpe で変更）
   ※ RPE 5 以下は申告がぶれやすい（限界から遠いほど RIR の見積もりがずれる）ため、主結果から外す
   ※ 入力の RPE がどうでも、両方を作る（主結果は rpe>=6。RPE 6 以上のセットが無ければ主結果も判定も出ない。2026-12-16、監査 D3。
     それまでは RPE 6 以上が 1 つも無い入力で全セットに点数を付け、点数を付けるセットが 0 でも 5 日分の判定が出た）
   ※ 全 RPE で学習・全セットで評価した結果は参考（探索）。分析計画の判定には使わない
 学習に使えないセット（データの欠け・レップの取り違え）:
   IMU が使えないセットは IMU を使う条件から、動画が使えないセットは動画を使う条件から外す
   （学習にもテストにも使わない。context の条件には残る）。基準は quality_checks.py（品質レポートと同じ）。
   外したセットと理由は report.md の「学習から外したセット」に出す。
 点数を付ける日（--score-from / --score-to。YYYY-MM-DD、その日を含む。2026-12-01）:
   点数を付けるのは範囲の日のセットだけ（A・B・T・学習曲線のどれでも）。学習には範囲より前の日も使う
   （T では、点数を付ける日より前の日だけ）。--score-to より後に測った日は読み込んだところで外し、
   どの評価の学習にも、保存するモデルにも使わない（いつ回しても、締めの日までのデータで同じ数字が出るように。
   2026-12-01 ユーザー「後の日を外す」）。指定しなければ全部の日
 分析計画の判定（docs/分析計画.md §5。2026-12-04。主な問いは 2026-12-09 に V − P から I − V に入れ替えた。決まりは変えていない）:
   時系列に沿った評価で、主な問い I − V は区間の両端が ±0.25（PLAN_EQUIV_MARGIN）の中なら「IMU と同じくらい当たる」、
   そうでなければ「IMU と同じくらいとは言えない」。副の問い 4 の V − P は 95 % 信頼区間と 0（すべて下 →「V の方が当たる」、
   すべて上 →「P の方が当たる」、またぐ →「区別がつかない」）。区間の端は丸める前の値で見る。比べた日が 5 日（PLAN_MIN_DAYS）未満なら判定しない。
   区間は日を単位にした t 分布の 95 % 信頼区間（2026-12-13 に変えた。計画 §5）: 差 D = セットで重みを付けた MAE の差、
   日ごとに u = その日の外れの差の合計 − D × その日のセットの数、標準誤差 = √(k/(k−1) × Σu²) ÷ 全部のセットの数、
   区間 = D ± t（自由度 k − 1 の 97.5 % 点）× 標準誤差（k = 比べた日の数）。判定はこの区間で出す。
   前の版の区間（日を単位にしたブートストラップ）と、その区間での判定も並べて出す（plan_comparisons.csv の boot_*）。
   ほかの表（mae_ci.csv・mae_diff_ci.csv）の区間はブートストラップのまま（探索的分析）。
   点数を付けた S001 の日が、確かめに使う日（2026-12-14〜2027-01-10。PLAN_CONFIRM_FIRST_DAY・PLAN_CONFIRM_LAST_DAY。両端を含む）の
   すべてでなければ（範囲の外の日が入る、--score-from / --score-to がこの両端を含まない）、report.md に「確証的分析の結論ではない」と書く。
   --score-from がこの範囲の中で --score-to を省いたときは、2027-01-10（PLAN_CONFIRM_LAST_DAY）で締める（付け忘れても 1/11 以降に
   測った日を点数にも学習にも使わない。2026-12-15）。report.md の「点数を付けた日」の日の数は暦の日で数える（同じ日の 2 回目も 1 日）。
   判定に使うのは S001（PLAN_SUBJECT）のセットだけ（計画 §2「RPE を当てる評価は S001 だけ」。協力者の日は、
   ほかの表には出るが判定の表には混ぜない。2026-12-10）

 出力: models/<日時>/
   report.md          結果のまとめ（表・図へのリンク・データの内訳・外したセット・学習データの範囲の比較）。
                      冒頭にコードの版（git のコミット）・入力の SHA-256・引数・Python とライブラリの版
                      （だれが回しても同じ数字が出たかを後で確かめるため。分析計画 §12 の 3。2026-12-04）
   results.csv        方式 × 条件 × モデル × 学習の範囲 × 評価の範囲 の MAE / RMSE / ±0.5・±1.0 以内率
   curves.csv         方式 C・D の k ごとの結果（学習の範囲・評価の範囲つき）
   predictions.csv    全予測（どのフォールドで予測したか付き）
   mae_ci.csv         主結果の各条件（いちばん良いモデル）の MAE と 95 % 信頼区間（日 / 人を単位にしたブートストラップ。
                      --n-boot 回・--seed。2026-11-28）
   mae_diff_ci.csv    条件どうしの MAE の差（すべての組。同じセットの予測どうしで比べる）と 95 % 信頼区間。
                      日ごとの勝ち負け（wins / losses / ties = その日の MAE が左の条件の方が小さい・大きい・同じ日の数）と
                      そのセットの ±1 以内率（hit10 / ref_hit10）も（2026-12-01）
   plan_comparisons.csv  分析計画の比べ方（主な問い I − V と副の問い。T と A。S001 だけ。計画で決めたモデルどうし）の差・95 % 信頼区間・
                      各 MAE・±1 以内・日ごとの勝ち負け（2026-12-01。report.md の「分析計画の比べ方」）。
                      judgment = 分析計画 §5 の判定（時系列に沿った評価の I − V と V − P だけ。2026-12-04）。
                      ci_low / ci_high = t 分布の区間（se・t_crit つき。2026-12-13）、boot_ci_low / boot_ci_high /
                      boot_judgment = 前の版の区間（ブートストラップ）とその区間での判定
   fig_*.png          比較の棒グラフ、学習曲線、散布図、特徴量重要度
   <条件>__<モデル>.pkl, best.pkl   主結果の学習の範囲のセット全部で学習し直したモデル（predict_rpe.py 用。
                                    train_min_rpe = 学習に使った RPE の下限、pred_range = 予測を収める範囲、を持つ）。
                                    best.pkl = 本人専用の評価（A）でいちばん MAE が小さい条件・モデル（A が無ければ汎用の評価 B。
                                    2026-12-10 に A を先にした。散布図 fig_scatter_best.png と特徴量重要度も同じ評価で作る）

 使い方:
   python scripts\\train_rpe_model.py
   python scripts\\train_rpe_model.py --with-context
   python scripts\\train_rpe_model.py --input outputs\\features_all.csv --kmax 6
   python scripts\\train_rpe_model.py --train-min-rpe 5 --eval-min-rpe 6   # 既定値
   python scripts\\train_rpe_model.py --n-boot 5000 --seed 0               # ブートストラップの区間の選び直しの回数・乱数の種（既定値）
   python scripts\\train_rpe_model.py --score-from 2026-12-14 --score-to 2027-01-10   # 点数を付ける日（その日を含む）
                                       # ↑ 分析計画 §12 の 3 の、確かめの結果を出すコマンド（1/10 までは結果を本人に見せない）

 依存: pip install numpy pandas scipy scikit-learn matplotlib joblib
=============================================================================
"""

import sys
import json
import argparse
import warnings
import hashlib
import platform
import subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from scipy import stats

from quality_checks import exclusion_reasons     # 学習に使えないセットの基準（品質レポートと共通）

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]

SCRIPT_DIR = Path(__file__).resolve().parent
# プロジェクトルート: scripts/ 配下にあれば親、直下にあれば自分
PROJECT_ROOT = SCRIPT_DIR.parent if (SCRIPT_DIR.parent / "data").is_dir() else SCRIPT_DIR
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "features_all.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "models"

RPE_FLOOR, RPE_MAX = 1.0, 10.0   # RPE の目盛りの下限・上限（予測をこの範囲に収める）

# ---------------------------------------------------------------------------
# 特徴量セット（明示的に列挙する。記録長・品質指標・ドリフトを含む列は使わない）
#   使わない例: imu_n_samples / imu_total_time_s / imu_fs_hz / pose_n_frames（SPACE の押し方で変わる）
#              imu_bar_roll/pitch_range_deg（ジャイロ積分のドリフト込み）
#              imu_peak_velocity_up_mps 等のセット全体の統計（ラックの歩き出しを含む）
# ---------------------------------------------------------------------------
IMU_FEATURES = [
    "imu_first_rep_mcv_mps", "imu_last_rep_mcv_mps", "imu_mean_rep_mcv_mps",
    "imu_first_rep_mpv_mps", "imu_mean_rep_mpv_mps", "imu_velocity_loss_mcv_pct",
    "imu_first_rep_peak_v_mps", "imu_last_rep_peak_v_mps", "imu_mean_rep_peak_v_mps",
    "imu_velocity_loss_pct", "imu_first_rep_concentric_s", "imu_mean_rep_concentric_s",
]
VIDEO_FEATURES = [
    "pose_first_rep_mcv_bl", "pose_last_rep_mcv_bl", "pose_mean_rep_mcv_bl",
    "pose_first_rep_peak_v_bl", "pose_mean_rep_peak_v_bl", "pose_velocity_loss_pct",
    "pose_mean_descent_s", "pose_mean_ascent_s", "pose_mean_bottom_pause_s", "pose_ascent_time_ratio",
    "pose_mean_depth_bl", "pose_depth_change_bl", "pose_mean_hip_knee_dy_bl", "pose_mean_sticking_ratio",
    "pose_min_knee_ankle_ratio", "pose_knee_ankle_ratio_change",
    "pose_max_lateral_shift_bl", "pose_lateral_shift_change_bl",
    "pose_max_shoulder_tilt_deg", "pose_shoulder_tilt_change_deg",
    "pose_max_hip_tilt_deg", "pose_max_trunk_side_lean_deg",
]
IMU_KEY = "imu_first_rep_mcv_mps"      # これが無い試技は IMU 条件から外す
VIDEO_KEY = "pose_first_rep_mcv_bl"    # これが無い試技は動画条件から外す
# VBT でふつう使う速度の指標（1レップ目・最後・平均の MCV、速度低下）。回数は条件の側で足す
IMU_LRV, VIDEO_LRV = "imu_last_rep_mcv_mps", "pose_last_rep_mcv_bl"
IMU_VBT = [IMU_KEY, IMU_LRV, "imu_mean_rep_mcv_mps", "imu_velocity_loss_mcv_pct"]
VIDEO_VBT = [VIDEO_KEY, VIDEO_LRV, "pose_mean_rep_mcv_bl", "pose_velocity_loss_pct"]
BASELINE_COND = "mean_rpe"             # 比べる基準（特徴を使わず、学習データの RPE の平均を答える）
PREV_COND = "prev_e1rm"                # 前回の申告から 1RM を出して当てる（学習しない。分析計画 §3 の P）
P_MIN_RPE = 6.0                        # P が前回の日から使うセット（RPE 6 以上）
P_RANGE = (5.0, 10.0)                  # P の予測を収める範囲

# 分析計画（docs/分析計画.md。2026-11-29 確定）の当て方: 記号 → (条件, モデル)。モデルは後から選ばない（§3）
PLAN_METHODS = {"V": ("video_lrv", "linear"), "P": (PREV_COND, "epley"), "M": (BASELINE_COND, "mean"),
                "C": ("context", "linear"), "F": ("video_all", "ridge"), "I": ("imu_lrv", "linear")}
PLAN_PAIRS = [("I", "V"), ("V", "M"), ("V", "C"), ("F", "V"), ("V", "P")]   # 最初が主な問い（I − V）、続いて副の問い 1〜4（§1）
PLAN_MAIN = " − ".join(PLAN_PAIRS[0])   # 主な問い（"I − V"。2026-12-09 に V − P から入れ替えた。ユーザー「直す」）
PLAN_SCHEMES = ["T_timeseries", "A_within"]   # 主 = 時系列に沿った評価、副 = 日を 1 つずつ外す評価（§4）
PLAN_EQUIV_MARGIN = 0.25    # 主な問い（I − V）で「IMU と同じくらい当たる」と言う幅（§5。2026-12-04 ユーザー「0.25で進めて」）
PLAN_MIN_DAYS = 5           # 判定に要る、比べた日（両方で予測できた、点数を付けるセットがある日）の最低の数（§5）
# 確かめに使う日（§0・§12 の 3）: この 2 日を含む範囲に測った S001 の日。始まりは §1〜§6 を最後に変えたコミット（2026-12-13）の翌日、
# 終わりは中間審査の締めの日。11/30〜12/13 に測った日は無い（変更の記録）ので、前の版（2026-11-30）と使う日は変わらない
PLAN_CONFIRM_FIRST_DAY = "2026-12-14"
PLAN_CONFIRM_LAST_DAY = "2027-01-10"
PLAN_CI_LEVEL = 0.95        # 区間（§5）: 日を単位にした t 分布の 95 % 信頼区間。自由度 = 比べた日 − 1（2026-12-13）
PLAN_SUBJECT = "S001"       # 判定の表に使う人（§2「RPE を当てる評価は S001 だけ」）。協力者の日は混ぜない（2026-12-10）

# いちばん良いモデル（best.pkl・散布図）と特徴量重要度を、どの評価の成績で選ぶか（前ほど優先。selection_scheme）。
# 本人専用（A）を先にする（2026-12-10、ユーザー「直す」）。それまでは汎用（B）があれば B だった。S003 を入れて被験者が 3 人になると
# B が動き、B で本人を当てるモデルの学習が協力者の 6 セットだけになった（IMU の条件は IMU のある人が 2 人なので B に出ず、候補から外れる）
SELECT_SCHEMES = ["A_within", "B_loso"]

# report.md の「条件の説明」に出す文（スクリプトの中の名前を説明なしで使わないため）
COND_DESC = {
    "mean_rpe":       "比べる基準。学習データの RPE の平均をいつも答える（特徴は使わない）",
    "context":        "%1RM（無ければ重量）と回数だけ（RPE 早見表に相当）",
    PREV_COND:        "前回の申告から 1RM を出して当てる（学習しない。当てる日より前で RPE 6 以上のセットがある"
                      "いちばん近い日の推定 1RM から。日を 1 つずつ外す評価と時系列に沿った評価だけ）",
    "imu_velocity":   "IMU の 1 回目のレップの速度（MCV）だけ",
    "imu_lrv":        "IMU の最後のレップの速度だけ（VBT でよく使う最終レップの速度）",
    "imu_vbt":        "IMU の速度の指標一式（1 回目・最後・平均の速度、速度低下）＋ 回数",
    "imu_all":        "IMU のレップ単位の特徴すべて（12 個）",
    "video_velocity": "動画の 1 回目のレップの速度だけ",
    "video_lrv":      "動画の最後のレップの速度だけ",
    "video_vbt":      "動画の速度の指標一式（1 回目・最後・平均の速度、速度低下）＋ 回数",
    "video_all":      "動画（骨格）の特徴すべて（速度・深さ・左右の傾きなど 22 個）",
    "imu+video":      "IMU と動画の特徴すべて",
}


def build_conditions(df: pd.DataFrame, with_context: bool) -> dict:
    """条件名 → {cols, key, models}"""
    ctx_w = "pct_1rm" if ("pct_1rm" in df and df["pct_1rm"].notna().mean() >= 0.8) else "weight_kg"
    context = [ctx_w, "reps_completed"]
    # needs: その条件が使うデータ。学習に使えない（quality_checks.py で外す）セットはその条件から外す
    conds = {
        BASELINE_COND:    {"cols": [], "key": [], "models": ["mean"], "needs": [], "baseline": True},
        "context":        {"cols": context, "key": context, "models": ["linear", "hgb"], "needs": []},
        # P は学習しない（no_training）: 前回の日が決まらない汎用の評価（B）・学習曲線（C・D）には出さず、保存もしない。
        # IMU・動画を使わないので、品質の基準で外れたセットも使う（needs なし）
        PREV_COND:        {"cols": [], "key": ["weight_kg"], "models": ["epley"], "needs": [], "no_training": True},
        "imu_velocity":   {"cols": [IMU_KEY], "key": [IMU_KEY], "models": ["linear"], "needs": ["imu"]},
        "imu_lrv":        {"cols": [IMU_LRV], "key": [IMU_KEY], "models": ["linear"], "needs": ["imu"]},
        "imu_vbt":        {"cols": IMU_VBT + ["reps_completed"], "key": [IMU_KEY], "models": ["ridge"],
                           "needs": ["imu"]},
        "imu_all":        {"cols": IMU_FEATURES, "key": [IMU_KEY], "models": ["ridge", "rf", "hgb"],
                           "needs": ["imu"]},
        "video_velocity": {"cols": [VIDEO_KEY], "key": [VIDEO_KEY], "models": ["linear"], "needs": ["video"]},
        "video_lrv":      {"cols": [VIDEO_LRV], "key": [VIDEO_KEY], "models": ["linear"], "needs": ["video"]},
        "video_vbt":      {"cols": VIDEO_VBT + ["reps_completed"], "key": [VIDEO_KEY], "models": ["ridge"],
                           "needs": ["video"]},
        "video_all":      {"cols": VIDEO_FEATURES, "key": [VIDEO_KEY], "models": ["ridge", "rf", "hgb"],
                           "needs": ["video"]},
        "imu+video":      {"cols": IMU_FEATURES + VIDEO_FEATURES, "key": [IMU_KEY, VIDEO_KEY],
                           "models": ["ridge", "rf", "hgb"], "needs": ["imu", "video"]},
    }
    if with_context:
        for name in ["imu_velocity", "imu_all", "video_velocity", "video_all", "imu+video"]:
            c = conds[name]
            conds[f"{name}+ctx"] = {"cols": c["cols"] + context, "key": c["key"] + context,
                                   "models": ["ridge", "hgb"], "needs": c["needs"]}
    return conds


def make_model(name: str):
    if name == "mean":  # 比べる基準: 学習データの RPE の平均をいつも答える
        return DummyRegressor(strategy="mean")
    if name == "linear":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("m", LinearRegression())])
    if name == "ridge":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                         ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))])
    if name == "rf":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                     random_state=0, n_jobs=-1))])
    if name == "hgb":   # 欠損（1レップのセットの変化量など）をそのまま扱える
        return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                             min_samples_leaf=5, l2_regularization=1.0, random_state=0)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# 評価の部品
# ---------------------------------------------------------------------------
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return {"n": 0}
    e = p - y
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "hit05": float(np.mean(np.abs(e) <= 0.5)), "hit10": float(np.mean(np.abs(e) <= 1.0))}


def e1rm_reps(d: pd.DataFrame) -> pd.Series:
    """P が使う回数: 実際に挙げた回数（無ければ予定の回数）"""
    reps = d["reps_completed"] if "reps_completed" in d else pd.Series(np.nan, index=d.index)
    if "reps_planned" in d:
        reps = reps.fillna(d["reps_planned"])
    return reps.astype(float)


def predict_prev_e1rm(train: pd.DataFrame, test: pd.DataFrame):
    """P: 前回の申告から 1RM を出して当てる（学習しない。分析計画 §3。2026-12-01）。test は 1 日分。
    1. test の日より前の日のうち、RPE 6 以上で重さ・回数のあるセットがあるいちばん近い日（前回）を train から選ぶ
    2. 前回のそのセットごとに 推定 1RM = 重さ × (1 + (回数 + (10 − RPE)) ÷ 30) を出し、中央値を test の日の推定 1RM にする
    3. test の各セットで 予測 RPE = 10 − (30 × (推定 1RM ÷ 重さ − 1) − 回数) を出し、5〜10 に収める
    重さか回数が無いセットは NaN（当てない）。前回が無ければ None。当てる日の申告は使わない"""
    day = test["date"].min()
    w, n, r = train["weight_kg"].astype(float), e1rm_reps(train), train["rpe"].astype(float)
    ok = (train["date"] < day) & (r >= P_MIN_RPE) & w.notna() & n.notna()
    if not ok.any():
        return None
    prev = ok & (train["date"] == train.loc[ok, "date"].max())
    e1rm = float(np.median(w[prev] * (1 + (n[prev] + (10 - r[prev])) / 30)))
    tw, tn = test["weight_kg"].astype(float), e1rm_reps(test)
    return np.clip((10 - (30 * (e1rm / tw - 1) - tn)).to_numpy(float), *P_RANGE)   # NaN は NaN のまま


def fit_predict(model_name, cols, train, test, clip_lo=RPE_FLOOR):
    """列が学習データで全部欠損なら落としてから学習する。予測は [clip_lo, 10] に収める。
    model_name == "mean"（比べる基準）は列を使わない（学習データの RPE の平均を答える）。
    model_name == "epley"（P）は学習しない。train から前回の日を選んで当て、予測は 5〜10（分析計画 §3。clip_lo は使わない）。
    重さか回数が無いセットの予測は NaN"""
    if model_name == "epley":
        pred = predict_prev_e1rm(train, test)
        return (None if pred is None else (pred, None)), []
    use = [c for c in cols if c in train and train[c].notna().any()]
    if len(train) < 3 or (not use and model_name != "mean"):
        return None, use
    X = (lambda d: d[use].to_numpy(float) if use else np.zeros((len(d), 1)))
    m = make_model(model_name)
    m.fit(X(train), train["rpe"].to_numpy(float))
    pred = np.clip(m.predict(X(test)), clip_lo, RPE_MAX)
    return (pred, m), use


def restrict(train: pd.DataFrame, train_min) -> pd.DataFrame:
    """学習データだけを RPE で絞る（テストは絞らない）。train_min が None なら全部使う"""
    return train if train_min is None else train[train["rpe"] >= train_min]


def clip_low(train_min) -> float:
    """予測の下限: RPE 5 以上だけで学習したモデルは 5 未満を予測しない"""
    return RPE_FLOOR if train_min is None else float(train_min)


def eval_rows(base: dict, te: pd.DataFrame, pred, eval_sets: dict) -> list:
    """1 つのテストの予測を、評価の範囲ごとに集計した行にする"""
    y, p = te["rpe"].to_numpy(float), np.asarray(pred, float)
    out = []
    for ename, emin in eval_sets.items():
        sel = np.ones(len(y), bool) if emin is None else (y >= emin)
        if sel.any():
            out.append(dict(base, eval_set=ename, **metrics(y[sel], p[sel])))
    return out


def label_train(name: str) -> str:
    return "全 RPE" if name == "all" else name.replace("rpe>=", "RPE ") + " 以上"


def label_eval(name: str) -> str:
    return "全セット" if name == "all" else name.replace("rpe>=", "RPE ") + " 以上"


def eligible(df, cond) -> pd.DataFrame:
    """その条件で使えるセット: 要の列と RPE があり、使うデータ（IMU / 動画）が学習から外されていない"""
    d = df.dropna(subset=[c for c in cond["key"] if c in df] + ["rpe"])
    for part in cond.get("needs", []):
        col = f"excl_{part}"
        if col in d:
            d = d[d[col].fillna("") == ""]
    return d


def mark_unusable(df: pd.DataFrame) -> pd.DataFrame:
    """セットごとに、学習から外す理由を excl_imu / excl_video に入れる（空 = 使える）"""
    reasons = [exclusion_reasons(r) for r in df.to_dict("records")]
    df["excl_imu"] = [" / ".join(x["imu"]) for x in reasons]
    df["excl_video"] = [" / ".join(x["video"]) for x in reasons]
    return df


def sessions_in_order(d: pd.DataFrame) -> list:
    s = d.groupby("session_id")["date"].first().reset_index().sort_values(["date", "session_id"])
    return s["session_id"].tolist()


def mark_scored(df: pd.DataFrame, score_from=None, score_to=None) -> pd.DataFrame:
    """点数を付けるセットの印（列 scored）: 日付が score_from 以降・score_to まで（どちらもその日を含む。
    None なら端を決めない）。印を付けるだけで、学習に使う日は変えない（--score-to より後に測った日は、
    main が読み込んだところで外す。2026-12-01）"""
    s = pd.Series(True, index=df.index)
    if score_from or score_to:
        s &= df["date"].fillna("").astype(str) != ""
    if score_from:
        s &= df["date"] >= score_from
    if score_to:
        s &= df["date"] <= score_to
    df["scored"] = s
    return df


def scored_only(te: pd.DataFrame) -> pd.DataFrame:
    """点数を付けるセットだけ（列 scored が無ければ全部）"""
    return te[te["scored"]] if "scored" in te else te


# ---------------------------------------------------------------------------
# 評価方式
# ---------------------------------------------------------------------------
def scheme_within(df, conds, train_sets, min_sessions, log):
    """A. 本人専用: 被験者ごとに Leave-One-Session-Out（学習データの範囲ごと）"""
    rows = []
    for cname, cond in conds.items():
        d_all = eligible(df, cond)
        for sid, d in d_all.groupby("subject_id"):
            sess = sessions_in_order(d)
            day = d.groupby("session_id")["date"].first()
            if len(sess) < min_sessions:
                log.add(f"A 本人専用 / {cname} / {sid}: セッション {len(sess)} < {min_sessions} のためスキップ")
                continue
            for tname, tmin in train_sets.items():
                for mname in cond["models"]:
                    for s in sess:
                        te = scored_only(d[d["session_id"] == s])     # 点数を付ける日だけ（--score-from / --score-to）
                        if te.empty:
                            continue
                        holdout = d["session_id"] == s
                        if sid == PLAN_SUBJECT:
                            holdout |= d["date"] == day[s]
                        tr = restrict(d[~holdout], tmin)
                        res, _ = fit_predict(mname, cond["cols"], tr, te, clip_low(tmin))
                        if res is None:
                            continue
                        rows += [dict(scheme="A_within", condition=cname, model=mname, train_set=tname,
                                      subject_id=sid, session_id=s, set_no=r.set_no, fold=f"{sid}/{s}",
                                      analysis_day=r.date, rpe=r.rpe, pred=p)
                                 for r, p in zip(te.itertuples(), res[0]) if not np.isnan(p)]   # NaN = P が当てないセット
    return rows


def scheme_timeseries(df, conds, train_sets, log):
    """T. 時系列に沿った評価（分析計画 §4 の主。2026-12-01）: 被験者ごとに、日を 1 日ずつ、その日より前のすべての日だけで
    学習して当てる（学習データの範囲ごと）。後の日のデータで前の日を当てることがない。1 日目は前の日が無いので当てない。
    当て方は分析計画の 6 つ（PLAN_METHODS）だけで、モデルも計画で決めたもの"""
    rows = []
    for cname, mname in PLAN_METHODS.values():
        if cname not in conds:
            continue
        cond = conds[cname]
        for sid, d in eligible(df, cond).groupby("subject_id"):
            sess = sessions_in_order(d)
            if len(sess) < 2:
                log.add(f"T 時系列に沿った評価 / {sid}: 日が 1 日だけ（前の日が無い）のため当てない")
                continue
            day = d.groupby("session_id")["date"].first()
            for tname, tmin in train_sets.items():
                for s in sess:
                    te = scored_only(d[d["session_id"] == s])
                    tr = restrict(d[d["date"] < day[s]], tmin)       # その日より前の日だけ
                    if te.empty or tr.empty:
                        continue
                    res, _ = fit_predict(mname, cond["cols"], tr, te, clip_low(tmin))
                    if res is None:
                        continue
                    rows += [dict(scheme="T_timeseries", condition=cname, model=mname, train_set=tname,
                                  subject_id=sid, session_id=s, set_no=r.set_no, fold=f"{sid}/{s}",
                                  analysis_day=r.date, rpe=r.rpe, pred=p)
                             for r, p in zip(te.itertuples(), res[0]) if not np.isnan(p)]
    return rows


def scheme_loso(df, conds, train_sets, min_subjects, log):
    """B. 汎用: Leave-One-Subject-Out（学習データの範囲ごと）"""
    rows = []
    for cname, cond in conds.items():
        if cond.get("no_training"):          # P は人ごとの前回の日から当てるので、汎用の評価には出さない
            continue
        d = eligible(df, cond)
        subs = sorted(d["subject_id"].unique())
        if len(subs) < min_subjects:
            log.add(f"B 汎用 / {cname}: 被験者 {len(subs)} 人 < {min_subjects} 人のためスキップ")
            continue
        for tname, tmin in train_sets.items():
            for mname in cond["models"]:
                for sid in subs:
                    te = scored_only(d[d["subject_id"] == sid])
                    if te.empty:
                        continue
                    tr = restrict(d[d["subject_id"] != sid], tmin)
                    res, _ = fit_predict(mname, cond["cols"], tr, te, clip_low(tmin))
                    if res is None:
                        continue
                    rows += [dict(scheme="B_loso", condition=cname, model=mname, train_set=tname,
                                  subject_id=sid, session_id=r.session_id, set_no=r.set_no, fold=sid,
                                  rpe=r.rpe, pred=p)
                             for r, p in zip(te.itertuples(), res[0])]
    return rows


def curve_model(models: list) -> str:
    """学習曲線（C・D）で条件を代表させるモデル: 線形回帰があれば linear、無ければリッジ、どちらも無ければその条件のモデル。
    少ないセッションでも学習できるモデルにそろえる（2026-11-05 修正）。それまでは HGB がある条件（context・特徴すべて）を
    HGB で描いていたが、HGB は分けた先に 5 セット以上要る（min_samples_leaf=5）ので、学習が 10 セット未満だと分けられず
    平均を答えるだけになり、少ないセッションの曲線が基準（mean_rpe）の線と重なって実際より悪く見えていた"""
    for name in ("linear", "ridge"):
        if name in models:
            return name
    return models[0]


def selection_scheme(available) -> str | None:
    """いちばん良いモデル（best.pkl・散布図）と特徴量重要度に使う評価方式: SELECT_SCHEMES の順で、結果があるもの。無ければ None"""
    have = set(available)
    return next((s for s in SELECT_SCHEMES if s in have), None)


def scheme_curves(df, conds, train_sets, eval_sets, kmax, log):
    """C. 汎用＋本人 k セッション / D. 本人だけの学習曲線（各条件の代表モデル curve_model で、学習・評価の範囲ごと）"""
    rows = []
    for cname, cond in conds.items():
        if cond.get("no_training"):          # 学習しない P に学習曲線は無い
            continue
        mname = curve_model(cond["models"])
        d = eligible(df, cond)
        subs = sorted(d["subject_id"].unique())
        for sid in subs:
            me, others = d[d["subject_id"] == sid], d[d["subject_id"] != sid]
            sess = sessions_in_order(me)
            for k in range(0, min(len(sess) - 1, kmax) + 1):
                train_me = me[me["session_id"].isin(sess[:k])]
                te = scored_only(me[me["session_id"].isin(sess[k:])])   # 点数を付ける日だけ
                if te.empty:
                    continue
                for tname, tmin in train_sets.items():
                    tr_me = restrict(train_me, tmin)
                    base = dict(condition=cname, model=mname, train_set=tname, subject_id=sid, k=k,
                                n_train_me=len(tr_me))
                    # C: 他の人 ＋ 本人 k セッション（他の人が 2 人以上いるとき）
                    if others["subject_id"].nunique() >= 2:
                        res, _ = fit_predict(mname, cond["cols"], pd.concat([restrict(others, tmin), tr_me]),
                                             te, clip_low(tmin))
                        if res is not None:
                            rows += eval_rows(dict(base, scheme="C_general_plus_k"), te, res[0], eval_sets)
                    # D: 本人だけ（k ≥ 1）
                    if k >= 1 and len(tr_me) >= 3:
                        res, _ = fit_predict(mname, cond["cols"], tr_me, te, clip_low(tmin))
                        if res is not None:
                            rows += eval_rows(dict(base, scheme="D_personal_curve"), te, res[0], eval_sets)
    if not rows:
        log.add("C/D 学習曲線: 2セッション以上ある被験者がいないためスキップ")
    return rows


def summarize(pred: pd.DataFrame, eval_sets: dict) -> pd.DataFrame:
    """予測を 方式 × 条件 × モデル × 学習の範囲 × 評価の範囲 ごとに集計する"""
    out = []
    for ename, emin in eval_sets.items():
        p = pred if emin is None else pred[pred["rpe"] >= emin]
        if p.empty:
            continue
        r = (p.groupby(["scheme", "condition", "model", "train_set"])
             .apply(lambda g: pd.Series({**metrics(g["rpe"], g["pred"]),
                                         "subjects": g["subject_id"].nunique(),
                                         "folds": g["fold"].nunique()}))
             .reset_index())
        r.insert(4, "eval_set", ename)
        out.append(r)
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    for c in ("n", "subjects", "folds"):
        res[c] = res[c].astype(int)
    return res.sort_values(["scheme", "train_set", "eval_set", "mae"])


# ---------------------------------------------------------------------------
# MAE と、条件どうしの MAE の差の 95 % 信頼区間（2026-11-28）
#   フォールド（A = 人ごとの日、B = 人）を単位にしたブートストラップ: フォールドを、戻しながら同じ数だけ選び直して
#   MAE を計算し直すことをくり返し、真ん中の 95 % を区間にする。同じ日のセットは似るので、日をまとめて選び直す
#   （セットを 1 つずつ選び直すと区間が狭く出る）
# ---------------------------------------------------------------------------
PAIR_KEY = ["subject_id", "session_id", "set_no"]   # 条件どうしの差は、同じセットの予測どうしで比べる
CI_REFS = [BASELINE_COND, "context", "video_lrv"]   # report.md の表で差を出す相手（mae_diff_ci.csv はすべての組）
UNIT_NAME = {"A_within": "日", "B_loso": "人", "T_timeseries": "日"}   # 選び直す単位（= フォールド）
TIE_TOL = 1e-9   # 日ごとの MAE の差がこれ以下なら引き分け（計算の丸めの違いを勝ち負けにしない）


def boot_weights(n_units: int, n_boot: int, seed: int) -> np.ndarray:
    """選び直しの重み（n_boot × n_units）: 各回で、それぞれのフォールドが何回選ばれたか（1 回の合計は n_units）"""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=n_boot).astype(float)


def boot_interval(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int):
    """フォールドごとの合計 num とセットの数 den から、選び直した Σnum / Σden の 2.5・97.5 パーセンタイル。
    フォールドが 1 つだけなら選び直せないので NaN"""
    if len(den) < 2:
        return np.nan, np.nan
    w = boot_weights(len(den), n_boot, seed)
    lo, hi = np.percentile((w @ num) / (w @ den), [2.5, 97.5])
    return float(lo), float(hi)


def mae_ci(p: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> dict:
    """MAE と 95 % 信頼区間（フォールドを単位にしたブートストラップ）。p は predictions.csv の 1 条件・1 モデルの行
    （rpe・pred・fold）。n = セットの数、n_units = フォールドの数（A = 日、B = 人）"""
    g = p.assign(ae=(p["pred"] - p["rpe"]).abs()).groupby("fold")["ae"].agg(["sum", "size"])
    s, c = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    lo, hi = boot_interval(s, c, n_boot, seed)
    return {"n": int(c.sum()), "n_units": int(len(g)), "mae": float(s.sum() / c.sum()) if c.sum() else np.nan,
            "ci_low": lo, "ci_high": hi}


def paired_folds(px: pd.DataFrame, pr: pd.DataFrame):
    """両方で予測したセット（同じ人・日・セット番号）の表 m と、フォールド（日）ごとの外れの合計 s・sr とセットの数 c"""
    m = px[PAIR_KEY + ["fold", "rpe", "pred"]].merge(pr[PAIR_KEY + ["pred"]], on=PAIR_KEY, suffixes=("", "_ref"))
    m["ae"], m["ae_ref"] = (m["pred"] - m["rpe"]).abs(), (m["pred_ref"] - m["rpe"]).abs()
    return m, m.groupby("fold").agg(s=("ae", "sum"), sr=("ae_ref", "sum"), c=("ae", "size"))


def day_t_interval(num: np.ndarray, den: np.ndarray, level: float = PLAN_CI_LEVEL):
    """分析計画 §5 の区間（2026-12-13）: 日ごとの外れの差の合計 num とセットの数 den から、
    差 D = Σnum ÷ Σden（セットで重みを付けた差）、u = num − D × den、標準誤差 = √(k/(k−1) × Σu²) ÷ Σden、
    区間 = D ± t × 標準誤差（t = 自由度 k − 1 の t 分布の (1 + level)/2 点。k = 日の数）。
    返すのは (下の端, 上の端, 標準誤差, t)。丸めない。日が 2 日未満なら区間は出ない（NaN）"""
    num, den = np.asarray(num, float), np.asarray(den, float)
    k, n = len(den), den.sum()
    if k < 2 or not n:
        return np.nan, np.nan, np.nan, np.nan
    d = num.sum() / n
    se = float(np.sqrt(k / (k - 1) * np.sum((num - d * den) ** 2)) / n)
    t = float(stats.t.ppf((1 + level) / 2, k - 1))
    return d - t * se, d + t * se, se, t


def mae_diff_t_ci(px: pd.DataFrame, pr: pd.DataFrame) -> dict:
    """MAE の差（px − pr）の、日を単位にした t 分布の区間（分析計画 §5。両方で予測したセットだけ）"""
    _, g = paired_folds(px, pr)
    lo, hi, se, t = day_t_interval(g["s"].to_numpy(float) - g["sr"].to_numpy(float), g["c"].to_numpy(float))
    return {"ci_low": lo, "ci_high": hi, "se": se, "t_crit": t}


def mae_diff_ci(px: pd.DataFrame, pr: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> dict:
    """MAE の差（px の条件 − pr の条件）と 95 % 信頼区間。マイナスなら px の条件の方が当たる。
    両方で予測したセットだけを、同じセットの予測どうしで比べ、選び直しも両方に同じものを当てる（フォールドを単位に）。
    mae・ref_mae はそのセットだけで計算した MAE（片方にしか無いセットがあると results.csv の MAE と少し違う）。
    wins / losses / ties: フォールド（日）ごとの MAE が px の方が小さい・大きい・同じフォールドの数（日ごとの勝ち負け。
    分析計画 §5。2026-12-01）。hit10 / ref_hit10: そのセットの ±1 以内の割合"""
    m, g = paired_folds(px, pr)
    s, sr, c = (g[k].to_numpy(float) for k in ("s", "sr", "c"))
    n = c.sum()
    mae, ref = (float(s.sum() / n), float(sr.sum() / n)) if n else (np.nan, np.nan)
    lo, hi = boot_interval(s - sr, c, n_boot, seed)
    day_diff = (s - sr) / c                              # フォールドごとの MAE の差
    wins, losses = int((day_diff < -TIE_TOL).sum()), int((day_diff > TIE_TOL).sum())
    return {"n": int(n), "n_units": int(len(g)), "mae": mae, "ref_mae": ref, "diff": mae - ref,
            "ci_low": lo, "ci_high": hi, "wins": wins, "losses": losses, "ties": int(len(g)) - wins - losses,
            "hit10": float((m["ae"] <= 1.0).mean()) if n else np.nan,
            "ref_hit10": float((m["ae_ref"] <= 1.0).mean()) if n else np.nan}


def ci_tables(pred: pd.DataFrame, res_main: pd.DataFrame, train_set: str, eval_set: str, eval_min,
              n_boot: int, seed: int):
    """主結果の各条件（その条件でいちばん良いモデル）の MAE の 95 % 信頼区間（mae_ci.csv の表）と、
    条件どうしの差のすべての組の 95 % 信頼区間（mae_diff_ci.csv の表）"""
    ci_rows, diff_rows = [], []
    for sch in res_main["scheme"].unique():
        best = res_main[res_main["scheme"] == sch].sort_values("mae").groupby("condition").head(1)
        preds = {}
        for cond, model in zip(best["condition"], best["model"]):
            p = pred[(pred["scheme"] == sch) & (pred["condition"] == cond) & (pred["model"] == model)
                     & (pred["train_set"] == train_set)]
            preds[cond] = (model, p if eval_min is None else p[p["rpe"] >= eval_min])
        base = dict(scheme=sch, train_set=train_set, eval_set=eval_set)
        for cond, (model, p) in preds.items():
            ci_rows.append(dict(base, condition=cond, model=model, **mae_ci(p, n_boot, seed)))
            for ref, (ref_model, rp) in preds.items():
                if ref != cond:
                    diff_rows.append(dict(base, condition=cond, model=model, ref_condition=ref, ref_model=ref_model,
                                          **mae_diff_ci(p, rp, n_boot, seed)))
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


def plan_judgment(comparison: str, lo, hi, n_days) -> str:
    """分析計画 §5 の判定の文（主な問い I − V と、副の問い 4 の V − P だけ。ほかの組は ""）。
    I − V: 区間の両端が ±PLAN_EQUIV_MARGIN の中（端ちょうどは入らない）なら「IMU と同じくらい当たる」。
    V − P: 95 % 信頼区間がすべて 0 より下なら「V の方が当たる」、すべて上なら「P の方が当たる」、またげば「区別がつかない」。
    区間の端は丸める前の値で見る。比べた日が PLAN_MIN_DAYS 未満なら判定しない（日が少なすぎて、標準誤差が当てにならない）。
    区間は呼ぶ側が決める（plan_table: 判定は t 分布の区間、前の版のブートストラップの区間での判定も並べる）"""
    if comparison not in ("V − P", "I − V"):
        return ""
    if n_days < PLAN_MIN_DAYS:
        return f"判定しない（比べた日が {int(n_days)} 日で、{PLAN_MIN_DAYS} 日未満）"
    if pd.isna(lo) or pd.isna(hi):
        return "判定しない（区間が出ない）"
    if comparison == "V − P":
        return "V の方が当たる" if hi < 0 else ("P の方が当たる" if lo > 0 else "区別がつかない")
    m = PLAN_EQUIV_MARGIN
    return "IMU と同じくらい当たる" if -m < lo and hi < m else "IMU と同じくらいとは言えない"


def plan_table(pred: pd.DataFrame, train_set: str, eval_set: str, eval_min, n_boot: int = 5000,
               seed: int = 0) -> pd.DataFrame:
    """分析計画の比べ方（§1・§5。2026-12-01）: 時系列に沿った評価（主）・日を 1 つずつ外す評価（副）の順に、
    主な問い I − V と副の問い（V − M・V − C・F − V・V − P）の差・95 % 信頼区間・各 MAE・±1 以内・日ごとの勝ち負け。
    モデルは計画で決めたもの（いちばん良いモデルを選び直さない）。学習の範囲は train_set、点数は eval_min 以上の RPE。
    使うのは S001（PLAN_SUBJECT）のセットだけ（§2。協力者の日が予測にあっても混ぜない。2026-12-10）。
    judgment = §5 の判定（時系列に沿った評価の I − V と V − P だけ。日を 1 つずつ外す評価とほかの組は ""。2026-12-04）。
    区間（ci_low・ci_high）は日を単位にした t 分布の区間（§5。2026-12-13。se = 標準誤差、t_crit = t）で、判定もこれで出す。
    前の版の区間（日を単位にしたブートストラップ。n_boot 回・seed）は boot_ci_low・boot_ci_high、その区間での判定は boot_judgment"""
    rows = []
    pred = pred[pred["subject_id"] == PLAN_SUBJECT]       # §2: RPE を当てる評価は S001 だけ（2026-12-10）
    # 同じ日に複数のセッションがあっても、分析計画 §5 の区間と最低日数では暦日を1日と数える。
    if "analysis_day" in pred.columns:
        pred = pred.assign(fold=pred["analysis_day"].where(pred["analysis_day"].fillna("").ne(""), pred["fold"]))
    for sch in PLAN_SCHEMES:
        p = pred[(pred["scheme"] == sch) & (pred["train_set"] == train_set)]
        if eval_min is not None:
            p = p[p["rpe"] >= eval_min]
        of = {k: p[(p["condition"] == c) & (p["model"] == m)] for k, (c, m) in PLAN_METHODS.items()}
        for a, b in PLAN_PAIRS:
            if of[a].empty or of[b].empty:
                continue
            cmp = f"{a} − {b}"
            d = mae_diff_ci(of[a], of[b], n_boot, seed)
            d["boot_ci_low"], d["boot_ci_high"] = d.pop("ci_low"), d.pop("ci_high")
            d.update(mae_diff_t_ci(of[a], of[b]))
            main = sch == PLAN_SCHEMES[0]
            rows.append(dict(scheme=sch, train_set=train_set, eval_set=eval_set, comparison=cmp,
                             condition=PLAN_METHODS[a][0], model=PLAN_METHODS[a][1],
                             ref_condition=PLAN_METHODS[b][0], ref_model=PLAN_METHODS[b][1], **d,
                             judgment=plan_judgment(cmp, d["ci_low"], d["ci_high"], d["n_units"]) if main else "",
                             boot_judgment=plan_judgment(cmp, d["boot_ci_low"], d["boot_ci_high"], d["n_units"])
                             if main else ""))
    return pd.DataFrame(rows)


def plan_judgment_lines(plan_tab: pd.DataFrame, confirm_only: bool) -> list:
    """report.md の「分析計画の比べ方」に出す判定（§5。時系列に沿った評価の I − V と V − P）の行。plan_table の並びのまま（主な問いが先）。
    差と区間は小数第 3 位まで出す（第 2 位に丸めると、上の端 +0.002 が +0.00 になり、0 をまたぐかが見えなくなる）。
    判定は t 分布の区間（§5。2026-12-13）で出し、前の版の区間（ブートストラップ）とその区間での判定も並べる。
    confirm_only が偽（scored_days_are_confirmatory が偽）なら、確証的分析の結論ではないと書く"""
    r = plan_tab[(plan_tab["scheme"] == PLAN_SCHEMES[0]) & (plan_tab["judgment"].fillna("") != "")]
    if r.empty:
        return []
    names = {"I − V": f"主な問い（I − V。区間の両端が ±{PLAN_EQUIV_MARGIN:g} の中なら「同じくらい」）",
             "V − P": "副の問い 4（V − P）"}

    def ci(lo, hi):
        return "区間なし" if pd.isna(lo) or pd.isna(hi) else f"{lo:+.3f}〜{hi:+.3f}"
    lines = ["### 判定（`docs/分析計画.md` §5。時系列に沿った評価で）", "",
             "判定は日を単位にした t 分布の 95 % 信頼区間（自由度 = 比べた日 − 1）の、丸める前の両端で出した。"
             "かっこの後ろは前の版の区間（日を単位にしたブートストラップ）と、その区間で判定した結果（計画 §5・§7。判定には使わない）。", ""]
    for x in r.itertuples():
        if not x.n_units:      # 比べた日が 0 = 両方で予測したセットが無い（差も区間も出せない。2026-12-16、社員② の再監査）
            lines.append(f"- {names[x.comparison]}: **{x.judgment}**（対象 0 件のため集計なし）")
            continue
        lines.append(f"- {names[x.comparison]}: **{x.judgment}**（差 {x.diff:+.3f}、95 % 信頼区間 {ci(x.ci_low, x.ci_high)}、"
                     f"比べた日 {int(x.n_units)} 日）。前の版の区間 {ci(x.boot_ci_low, x.boot_ci_high)}: {x.boot_judgment}")
    lines.append("")
    window = f"{PLAN_CONFIRM_FIRST_DAY}〜{PLAN_CONFIRM_LAST_DAY} に測った日。計画 §0"
    if confirm_only:
        lines.append(f"点数を付けた {PLAN_SUBJECT} の日は、確かめに使う日（{window}）のすべて"
                     "（点数を付ける日の範囲がこの両端を含み、範囲の外の日が無い）。")
    else:
        lines.append(f"点数を付けた {PLAN_SUBJECT} の日が、確かめに使う日（{window}）と合わない"
                     "（範囲の外の日が入っている、点数を付ける日の範囲が両端を含まない、または点数を付けた日が無い）ので、"
                     "これは確証的分析の結論ではない（計画の決まりを当てはめただけ）。")
    return lines + [""]


def scored_days_are_confirmatory(df: pd.DataFrame, score_from=None, score_to=None) -> bool:
    """点数を付けたのが、確かめに使う日（PLAN_CONFIRM_FIRST_DAY〜PLAN_CONFIRM_LAST_DAY に測った S001 の日。両端を含む。
    分析計画 §0・§12 の 3）のすべてか。両端を見る:
    - S001 の点数を付けた日（列 scored）がすべて、この範囲の中にある（前にも後にも外れない）
    - 点数を付ける日の範囲（score_from〜score_to。--score-from / --score-to）が、この範囲を含む（中の日を落とさない。
      score_from を省くのは「最初から」なので可、score_to は締めの日を決めるために要る）
    見るのは S001（PLAN_SUBJECT）の日だけ（判定の表と同じ。協力者の日は見ない。2026-12-10）。
    S001 の点数を付けた日が無い・日付が無いときは偽"""
    if score_to is None or score_to < PLAN_CONFIRM_LAST_DAY or (score_from is not None and score_from > PLAN_CONFIRM_FIRST_DAY):
        return False
    d = df.loc[(df["subject_id"] == PLAN_SUBJECT) & df["scored"].astype(bool), "date"].fillna("").astype(str)
    return bool(len(d)) and bool(((d >= PLAN_CONFIRM_FIRST_DAY) & (d <= PLAN_CONFIRM_LAST_DAY)).all())


def file_sha256(path) -> str:
    """ファイルの SHA-256（中身が 1 バイトでも違えば変わる値。同じ値なら同じ入力。分析計画 §12 の 3）"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_version(root) -> str:
    """コードの版: git のコミット（40 文字）と、scripts/ にコミットしていない変更があるか。
    git で読めない（git が無い・リポジトリの外）なら「不明」で始まる文（分析計画 §12 の 3）"""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True,
                              timeout=60)
        if head.returncode != 0 or not head.stdout.strip():
            return "不明（git で読めない）"
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts"], cwd=str(root),
                               capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "不明（git が無い）"
    if dirty.returncode != 0:
        note = "コミットしていない変更があるかは不明"
    else:
        note = "コミットしていない変更あり" if dirty.stdout.strip() else "コミットしていない変更なし"
    return f"{head.stdout.strip()}（scripts/ に{note}）"


def library_versions() -> str:
    """Python と、数字に効くライブラリの版（乱数の出し方や計算はライブラリの版で変わりうる。分析計画 §12 の 3）"""
    import sklearn
    return (f"Python {platform.python_version()}、numpy {np.__version__}、pandas {pd.__version__}、"
            f"scikit-learn {sklearn.__version__}")


def ci_vs_zero(lo, hi) -> str:
    """区間と 0 の関係（丸める前の区間の端で見る。分析計画 §5）"""
    if pd.isna(lo) or pd.isna(hi):
        return "—"
    return "すべて 0 より下" if hi < 0 else ("すべて 0 より上" if lo > 0 else "0 をまたぐ")


def importance_on_folds(df, cond, scheme, min_sessions, train_min=None):
    """テスト側フォールドでの permutation importance の平均（学習データでの過大評価を避ける）。
    学習は主結果と同じ範囲（train_min 以上の RPE のセットだけ。None なら全部）"""
    d = eligible(df, cond)
    imps = []
    if scheme == "B_loso":
        folds = [(d[d["subject_id"] != s], d[d["subject_id"] == s]) for s in d["subject_id"].unique()]
    else:
        folds = []
        for sid, g in d.groupby("subject_id"):
            sess = sessions_in_order(g)
            if len(sess) >= min_sessions:
                folds += [(g[g["session_id"] != s], g[g["session_id"] == s]) for s in sess]
    for tr, te in folds:
        res, use = fit_predict("hgb", cond["cols"], restrict(tr, train_min), te, clip_low(train_min))
        if res is None or len(te) < 2:
            continue
        pi = permutation_importance(res[1], te[use].to_numpy(float), te["rpe"].to_numpy(float),
                                    n_repeats=10, random_state=0, scoring="neg_mean_absolute_error")
        imps.append(pd.Series(pi.importances_mean, index=use))
    if not imps:
        return None
    return pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
def fig_compare(res: pd.DataFrame, scheme: str, out: Path, title: str):
    r = res[res["scheme"] == scheme].copy()
    if r.empty:
        return None
    best = r.sort_values("mae").groupby("condition").head(1).sort_values("mae")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(best) + 1.5))
    colors = ["#999999" if c == BASELINE_COND else "#4C72B0" for c in best["condition"]]   # 基準は灰色
    ax.barh(best["condition"] + " (" + best["model"] + ")", best["mae"], color=colors)
    for i, (m, h, n) in enumerate(zip(best["mae"], best["hit10"], best["n"])):
        ax.text(m, i, f"  MAE {m:.2f} / ±1以内 {h:.0%} (n={n})", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("MAE [RPE]（小さいほど良い）")
    ax.set_title(title)
    ax.set_xlim(0, max(best["mae"].max() * 1.8, 1.0))
    plt.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out.name


# 学習曲線の線の色: 特徴の種類ごとに決まった色（条件が増えても色が一巡して重ならないように、
# データ（IMU / 動画 / IMU＋動画）ごとに図を分け、1 枚の中は種類で色を分ける）
CURVE_KINDS = [  # (種類, 凡例の説明, 色)
    ("velocity", "1 回目のレップの速度", "#2a78d6"),
    ("lrv", "最後のレップの速度", "#eb6834"),
    ("vbt", "速度の指標一式＋回数", "#1baf7a"),
    ("all", "特徴すべて", "#eda100"),
    ("context", "%1RM・回数", "#e87ba4"),
]
BASELINE_COLOR = "#8a8a8a"
CURVE_SOURCES = {"imu": "IMU", "video": "動画", "imu+video": "IMU＋動画"}
MODEL_JA = {"linear": "線形回帰", "ridge": "リッジ", "hgb": "HGB", "rf": "ランダムフォレスト"}


def curve_parts(cond: str):
    """条件名 → (データ, 種類, %1RM・回数を足した版か)。context と mean_rpe はデータを問わず全部の図に出す"""
    base = cond.removesuffix("+ctx")
    if base in ("context", BASELINE_COND):
        return None, base, False
    if base == "imu+video":
        return "imu+video", "all", cond.endswith("+ctx")
    src, kind = base.split("_", 1)                  # imu_lrv → ("imu", "lrv")
    return src, kind, cond.endswith("+ctx")


def fig_curve(curves: pd.DataFrame, scheme: str, out: Path, title: str):
    c = curves[curves["scheme"] == scheme]
    if c.empty:
        return None
    # 被験者をまたいで n で重み付け平均
    agg = (c.assign(w_mae=c["mae"] * c["n"], w_hit=c["hit10"] * c["n"])
           .groupby(["condition", "k"]).agg(n=("n", "sum"), w_mae=("w_mae", "sum"),
                                            w_hit=("w_hit", "sum"), n_train=("n_train_me", "mean"))
           .reset_index())
    agg["mae"], agg["hit10"] = agg["w_mae"] / agg["n"], agg["w_hit"] / agg["n"]
    parts = {cond: curve_parts(cond) for cond in agg["condition"].unique()}
    srcs = [s for s in CURVE_SOURCES if any(p[0] == s for p in parts.values())] or [None]
    color = {k: col for k, _, col in CURVE_KINDS} | {BASELINE_COND: BASELINE_COLOR}

    def style(kind, ctx):
        return dict(color=color.get(kind, "#444444"), lw=2, marker="o", ms=5,
                    ls="--" if kind == BASELINE_COND else (":" if ctx else "-"),
                    mfc="white" if ctx else color.get(kind, "#444444"))

    fig, axes = plt.subplots(2, len(srcs), figsize=(4.3 * len(srcs) + 0.8, 7.6),
                             sharex=True, sharey="row", squeeze=False)
    for j, src in enumerate(srcs):
        for cond, g in agg.groupby("condition"):
            s, kind, ctx = parts[cond]
            if s in (src, None):
                axes[0, j].plot(g["k"], g["mae"], **style(kind, ctx))
                axes[1, j].plot(g["k"], g["hit10"], **style(kind, ctx))
        axes[0, j].set_title(CURVE_SOURCES.get(src, ""))
        axes[1, j].axhline(0.8, color="#bbbbbb", lw=0.8, ls=":")
        axes[1, j].set_xlabel("学習に使った本人のセッション数 k")
    axes[0, 0].set_ylabel("MAE [RPE]（小さいほど良い）")
    axes[1, 0].set_ylabel("±1 RPE 以内の割合")
    for a in axes.flat:
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        a.grid(alpha=0.3)
    # 凡例は図の下に 1 つだけ（線に重ねない）。種類の名前は条件名の後半（imu_lrv の lrv）。
    # 線を描いたモデルも添える（A・B の表のいちばん良いモデルとは違うことがある）
    model_of = c.groupby("condition")["model"].first()

    def with_models(text: str, match) -> str:
        ms = sorted({MODEL_JA.get(model_of[cd], model_of[cd]) for cd, p in parts.items() if match(p)})
        return f"{text}／{'・'.join(ms)}" if ms else text

    kinds = {p[1] for p in parts.values()}
    handles = [Line2D([], [], label=f"{k}（{with_models(desc, lambda p, k=k: p[1] == k and not p[2])}）",
                      **style(k, False)) for k, desc, _ in CURVE_KINDS if k in kinds]
    if BASELINE_COND in kinds:
        handles.append(Line2D([], [], label=f"{BASELINE_COND}（平均を答える基準）", **style(BASELINE_COND, False)))
    if any(p[2] for p in parts.values()):
        handles.append(Line2D([], [], label="点線・白抜き = " + with_models("＋%1RM・回数", lambda p: p[2]),
                              **style(None, True)))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.035 * ((len(handles) + 2) // 3) + 0.02, 1, 1))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out.name


def fig_scatter(pred: pd.DataFrame, out: Path, title: str):
    fig, ax = plt.subplots(figsize=(5, 5))
    jitter = np.random.default_rng(0).normal(0, 0.05, len(pred))
    for sid, g in pred.groupby("subject_id"):
        ax.scatter(g["rpe"] + jitter[:len(g)], g["pred"], s=18, alpha=0.7, label=sid)
    lo = float(np.floor(min(pred["rpe"].min(), pred["pred"].min())))
    ax.plot([lo, RPE_MAX], [lo, RPE_MAX], "k--", lw=0.8)
    ax.fill_between([lo, RPE_MAX], [lo - 1, RPE_MAX - 1], [lo + 1, RPE_MAX + 1],
                    color="gray", alpha=0.12, label="±1 RPE")
    ax.set_xlabel("申告 RPE")
    ax.set_ylabel("推定 RPE")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out.name


def fig_importance(imp: pd.Series, out: Path, title: str, top=15):
    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(s) + 1.2))
    ax.barh(s.index, s.values, color="#55A868")
    ax.set_xlabel("MAE の悪化量（permutation importance）")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out.name


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------
class Log(list):
    def add(self, msg):
        if msg not in self:
            self.append(msg)


def fmt_ci(v, lo, hi, signed=False) -> str:
    """「0.53（0.38〜0.70）」の形（signed なら + / − を付ける）。区間が無ければ値だけ"""
    f = "{:+.2f}" if signed else "{:.2f}"
    if pd.isna(lo) or pd.isna(hi):
        return f.format(v)
    return f"{f.format(v)}（{f.format(lo)}〜{f.format(hi)}）"


def date_arg(s: str) -> str:
    """引数の日付（YYYY-MM-DD。features_all.csv の date 列と同じ書き方にそろえる）"""
    try:
        return datetime.strptime(s, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"日付は YYYY-MM-DD で書いてください（例: 2026-11-30）: {s}")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="RPE 推定モデルの学習・評価")
    ap.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTDIR))
    ap.add_argument("--with-context", action="store_true", help="%%1RM・回数を足した条件も出す")
    ap.add_argument("--min-sessions", type=int, default=3, help="本人専用の評価に必要なセッション数")
    ap.add_argument("--min-subjects", type=int, default=3, help="汎用の評価に必要な被験者数")
    ap.add_argument("--kmax", type=int, default=8, help="学習曲線の k の上限")
    ap.add_argument("--train-min-rpe", type=float, default=5.0,
                    help="比較用に「この RPE 以上だけで学習」した版も作る（既定 5）")
    ap.add_argument("--eval-min-rpe", type=float, default=6.0,
                    help="主結果の評価範囲: この RPE 以上のセット（既定 6）")
    ap.add_argument("--n-boot", type=int, default=5000, help="MAE の 95 %% 信頼区間の選び直しの回数（既定 5000）")
    ap.add_argument("--seed", type=int, default=0, help="〃 の乱数の種（既定 0。同じ種なら同じ区間）")
    ap.add_argument("--score-from", type=date_arg, default=None,
                    help="点数を付ける日の始まり（YYYY-MM-DD、その日を含む。学習には前の日も使う）")
    ap.add_argument("--score-to", type=date_arg, default=None,
                    help="点数を付ける日の終わり（YYYY-MM-DD、その日を含む。この日より後に測った日はどの評価にも使わない。"
                         f"省くと、--score-from が {PLAN_CONFIRM_FIRST_DAY}〜{PLAN_CONFIRM_LAST_DAY} の中なら {PLAN_CONFIRM_LAST_DAY} で締める）")
    args = ap.parse_args()
    # 終わりの日を付け忘れても、確かめに使う日（§0）より後の日を本番の評価に混ぜない（2026-12-15）。
    # 後の日まで点数を付けたいときは --score-to を書く（そのときは「確証的分析の結論ではない」と書かれる）
    end_note = ""
    if args.score_to is None and args.score_from and PLAN_CONFIRM_FIRST_DAY <= args.score_from <= PLAN_CONFIRM_LAST_DAY:
        args.score_to = PLAN_CONFIRM_LAST_DAY
        end_note = f"--score-to が無いので、確かめに使う日の終わり（{PLAN_CONFIRM_LAST_DAY}。計画 §0）で締めた。"
        print(f"[点数] {end_note}")
    if args.score_from and args.score_to and args.score_from > args.score_to:
        sys.exit(f"[ERROR] --score-from（{args.score_from}）が --score-to（{args.score_to}）より後です")

    df = pd.read_csv(args.input)
    df = df.dropna(subset=["rpe"]).copy()
    df["rpe"] = df["rpe"].astype(float)
    if "date" not in df:
        df["date"] = ""
    df["date"] = df["date"].fillna("").astype(str)
    # 締めの日（--score-to）より後に測った日は、どの評価にも使わない（学習にも、保存するモデルにも。
    # いつ回しても、締めの日までのデータで同じ数字が出るように。2026-12-01 ユーザー「後の日を外す」）
    cut_note = ""
    if args.score_to:
        late = df["date"] > args.score_to
        if late.any():
            cut_note = (f"{args.score_to} より後に測った {df[late].groupby(['subject_id', 'date']).ngroups} 日・"
                        f"{int(late.sum())} セットは使わない（学習にも）。")
        df = df[~late].copy()
    if len(df) < 5:
        sys.exit(f"[ERROR] RPE のある試技が {len(df)} 件しかありません（最低 5 件）")

    # 学習に使えないセット（データの欠け・レップの取り違え）: そのデータを使う条件だけから外す
    df = mark_unusable(df)
    excluded = df[(df["excl_imu"] != "") | (df["excl_video"] != "")]
    if len(excluded):
        print(f"[除外] 学習に使えないデータ: IMU {int((df['excl_imu'] != '').sum())} セット、"
              f"動画 {int((df['excl_video'] != '').sum())} セット（そのデータを使う条件だけから外す）")
        for r in excluded.to_dict("records"):
            for part, name in (("imu", "IMU"), ("video", "動画")):
                if r[f"excl_{part}"]:
                    print(f"  {r['subject_id']}/{r['session_id']} set{int(r['set_no']):02d}"
                          f"（RPE {r['rpe']:g}）{name}: {r[f'excl_{part}']}")
    # 点数を付ける日（--score-from / --score-to）。学習には範囲より前の日も使う
    df = mark_scored(df, args.score_from, args.score_to)
    confirm_only = scored_days_are_confirmatory(df, args.score_from, args.score_to)   # §5 の判定に添える（両端を見る）
    score_note = ""
    if args.score_from or args.score_to:
        sc = df[df["scored"]]
        score_note = (end_note + f"点数を付けた日: {args.score_from or '最初'}〜{args.score_to or '最後'}（その日を含む。"
                      f"{sc.groupby(['subject_id', 'date']).ngroups} 日・{len(sc)} セット。同じ日の 2 回目の計測は同じ日に数える）。"
                      "学習には範囲より前の日も使う（時系列に沿った評価では、その日より前の日だけ）。" + cut_note)
        print(f"[点数] {score_note}")

    out_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = build_conditions(df, args.with_context)
    log = Log()

    # 学習データの範囲（全 RPE ／ RPE 5 以上だけ）と評価の範囲（全セット ／ RPE 6 以上）。入力の RPE にかかわらず両方を作り、
    # 主結果と分析計画の判定はいつも後ろの方（計画 §2。入力全体の RPE で選ぶと、ほかの人の RPE で本人の判定が変わる。2026-12-16、監査 A4・D3）
    train_sets = {"all": None, f"rpe>={args.train_min_rpe:g}": args.train_min_rpe}
    eval_sets = {"all": None, f"rpe>={args.eval_min_rpe:g}": args.eval_min_rpe}
    main_eval = list(eval_sets)[-1]          # RPE 6 以上
    # 主結果の学習の範囲: RPE 5 以上だけ。2026-11-17 に全 RPE から変えた
    main_train = list(train_sets)[-1]
    main_tmin = train_sets[main_train]
    print(f"[範囲] 学習: {', '.join(label_train(t) for t in train_sets)}　"
          f"評価: {', '.join(label_eval(e) for e in eval_sets)}"
          f"（主結果: 学習 {label_train(main_train)}／評価 {label_eval(main_eval)}）")

    # データの内訳（imu / video = 学習に使えるセット数、*_excluded = データの欠けなどで外したセット数）
    df["use_imu"] = (df[IMU_KEY].notna() if IMU_KEY in df else False) & (df["excl_imu"] == "")
    df["use_video"] = (df[VIDEO_KEY].notna() if VIDEO_KEY in df else False) & (df["excl_video"] == "")
    inv = (df.groupby("subject_id")
           .agg(sessions=("session_id", "nunique"), trials=("rpe", "size"),
                imu=("use_imu", "sum"), video=("use_video", "sum"),
                imu_excluded=("excl_imu", lambda s: int((s != "").sum())),
                video_excluded=("excl_video", lambda s: int((s != "").sum())),
                rpe_min=("rpe", "min"), rpe_max=("rpe", "max"))
           .reset_index())
    print("[DATA]\n" + inv.to_string(index=False))

    pred = pd.DataFrame(scheme_within(df, conds, train_sets, args.min_sessions, log)
                        + scheme_loso(df, conds, train_sets, args.min_subjects, log)
                        + scheme_timeseries(df, conds, train_sets, log))
    curves = pd.DataFrame(scheme_curves(df, conds, train_sets, eval_sets, args.kmax, log))

    res = summarize(pred, eval_sets) if not pred.empty else pd.DataFrame()
    if not res.empty:
        res.to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")
        pred.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    if not curves.empty:
        curves.to_csv(out_dir / "curves.csv", index=False, encoding="utf-8-sig")

    # 主結果（図・保存モデル・表）: 学習 = RPE 5 以上だけ、評価 = RPE 6 以上（RPE 6 以上のセットが無ければ主結果は空）
    def main_view(t: pd.DataFrame) -> pd.DataFrame:
        if t.empty:
            return t
        return t[(t["train_set"] == main_train) & (t["eval_set"] == main_eval)]
    res_main, curves_main = main_view(res), main_view(curves)
    # MAE と差の 95 % 信頼区間（フォールド = 日 / 人を単位にしたブートストラップ。2026-11-28）
    ci_tab = diff_tab = plan_tab = pd.DataFrame()
    if not res_main.empty:
        ci_tab, diff_tab = ci_tables(pred, res_main, main_train, main_eval, eval_sets[main_eval],
                                     args.n_boot, args.seed)
        ci_tab.to_csv(out_dir / "mae_ci.csv", index=False, encoding="utf-8-sig")
        diff_tab.to_csv(out_dir / "mae_diff_ci.csv", index=False, encoding="utf-8-sig")
        # 分析計画の比べ方（計画で決めたモデルどうし。日ごとの勝ち負けつき。2026-12-01）
        plan_tab = plan_table(pred, main_train, main_eval, eval_sets[main_eval], args.n_boot, args.seed)
        if not plan_tab.empty:
            plan_tab.to_csv(out_dir / "plan_comparisons.csv", index=False, encoding="utf-8-sig")
    # 図の題と表の見出しに、学習と評価の範囲を書く（学習の範囲が違う図・表を取り違えないため。2026-11-17。
    # それまでは評価の範囲だけだった）。幅の狭い図（棒グラフ・散布図）は題が長くなるので改行する
    eval_note = f"（学習: {label_train(main_train)}／評価: {label_eval(main_eval)}）"
    fig_note = "\n" + eval_note

    # 図
    figs = {}
    titles = {"A_within": "A. 本人専用（被験者内 Leave-One-Session-Out）",
              "B_loso": "B. 汎用（Leave-One-Subject-Out）",
              "T_timeseries": "T. 時系列に沿った評価（その日より前の日だけで学習して当てる）"}
    for sch, t in titles.items():
        if not res_main.empty and (f := fig_compare(res_main, sch, out_dir / f"fig_compare_{sch}.png",
                                                    t + fig_note)):
            figs[sch] = f
    if not curves_main.empty:
        if f := fig_curve(curves_main, "D_personal_curve", out_dir / "fig_curve_personal.png",
                          "D. 本人のデータだけで学習（学習曲線）" + eval_note):
            figs["D"] = f
        if f := fig_curve(curves_main, "C_general_plus_k", out_dir / "fig_curve_general_plus_k.png",
                          "C. 汎用モデル ＋ 本人 k セッション" + eval_note):
            figs["C"] = f
    primary = selection_scheme(res_main["scheme"]) if not res_main.empty else None
    best_row = None
    no_fit = [c for c, v in conds.items() if v.get("no_training")]   # 学習しない P は保存できないので候補にしない
    cand = (res_main[(res_main["scheme"] == primary) & (res_main["condition"] != BASELINE_COND)
                     & ~res_main["condition"].isin(no_fit)]
            if not res_main.empty else res_main)                 # 比べる基準は最良モデルの候補にしない
    if not cand.empty:
        best_row = cand.sort_values("mae").iloc[0]
        bp = pred[(pred["scheme"] == primary) & (pred["condition"] == best_row["condition"])
                  & (pred["model"] == best_row["model"]) & (pred["train_set"] == main_train)]
        if eval_sets[main_eval] is not None:
            bp = bp[bp["rpe"] >= eval_sets[main_eval]]
        figs["scatter"] = fig_scatter(bp, out_dir / "fig_scatter_best.png",
                                      f"{titles[primary]}{fig_note}\n{best_row['condition']} ({best_row['model']})")
    # 特徴量重要度: いちばん良いモデルと同じく、本人専用の評価（A）があればそれで、無ければ汎用の評価（B）で（selection_scheme。2026-12-10）
    for cname in ["video_all", "imu+video"]:
        if cname not in conds or res.empty:
            continue
        done = set(res[res["condition"] == cname]["scheme"])
        sch = selection_scheme(done)
        if sch is None:
            continue
        imp = importance_on_folds(df, conds[cname], sch, args.min_sessions, main_tmin)
        if imp is not None:
            figs[f"imp_{cname}"] = fig_importance(imp, out_dir / f"fig_importance_{cname.replace('+', '_')}.png",
                                                  f"特徴量重要度: {cname}（{sch}）")
            imp.to_csv(out_dir / f"importance_{cname.replace('+', '_')}.csv", encoding="utf-8-sig")

    # 主結果の学習の範囲のセット全部で学習し直したモデル（predict_rpe.py 用）。
    # train_min_rpe = 学習に使った RPE の下限（None = 全 RPE）、pred_range = 予測を収める範囲（評価のときと同じ）
    saved = []
    for cname, cond in conds.items():
        if cond.get("baseline") or cond.get("no_training"):   # 比べる基準・学習しない P は保存しない
            continue
        d = restrict(eligible(df, cond), main_tmin)
        for mname in cond["models"]:
            res_fit, use = fit_predict(mname, cond["cols"], d, d.head(1), clip_low(main_tmin))
            if res_fit is None:
                continue
            bundle = {"model": res_fit[1], "feature_cols": use, "condition": cname, "model_name": mname,
                      "n_train": int(len(d)), "train_min_rpe": main_tmin,
                      "pred_range": [clip_low(main_tmin), RPE_MAX],
                      "trained_at": datetime.now().isoformat(timespec="seconds")}
            fname = f"{cname.replace('+', '_')}__{mname}.pkl"
            joblib.dump(bundle, out_dir / fname)
            saved.append(fname)
            if best_row is not None and cname == best_row["condition"] and mname == best_row["model"]:
                joblib.dump(bundle, out_dir / "best.pkl")

    # レポート
    lines = [f"# RPE 推定 評価レポート（{datetime.now():%Y-%m-%d %H:%M}）", "",
             f"入力: `{Path(args.input).name}`　試技 {len(df)}　被験者 {df['subject_id'].nunique()} 人", "",
             f"コードの版（git のコミット）: {code_version(PROJECT_ROOT)}。入力の SHA-256: `{file_sha256(args.input)}`"
             "（中身が 1 バイトでも違えば変わる値。同じなら同じ入力。分析計画 §12 の 3）", "",
             f"コマンド: `python scripts\\train_rpe_model.py {subprocess.list2cmdline(sys.argv[1:])}`", "",
             f"Python とライブラリの版: {library_versions()}", "",
             f"主結果は「学習: {label_train(main_train)}／評価: {label_eval(main_eval)}」。"
             f"学習データの範囲の比較は後半の表。", ""]
    if score_note:
        lines += [score_note, ""]
    lines += ["## データの内訳", "",
             "imu / video は学習に使えるセット数、*_excluded はデータの欠けなどで外したセット数。", "",
             md_table(inv), ""]
    if len(excluded):
        tab = excluded[["subject_id", "session_id", "date", "set_no", "rpe", "excl_imu", "excl_video"]]
        tab = tab.rename(columns={"excl_imu": "IMU を外した理由", "excl_video": "動画を外した理由"})
        lines += ["## 学習から外したセット", "",
                  "データが欠けている・レップを取り違えているセットは、そのデータ（IMU / 動画）を使う条件の"
                  "学習とテストから外した（context の条件には残る）。基準は `quality_checks.py`（品質レポートと同じ）。",
                  "", md_table(tab), ""]
    # 条件の説明（表に出る条件名の意味。MCV = 上昇局面の平均速度）
    desc = pd.DataFrame([{"condition": c, "使うもの": COND_DESC.get(c.removesuffix("+ctx"), "")
                          + ("（＋ %1RM・回数）" if c.endswith("+ctx") else ""),
                          "models": " / ".join(conds[c]["models"])} for c in conds])
    lines += ["## 条件の説明", "",
              f"`{BASELINE_COND}` は比べる基準。これより MAE が小さくなければ、その条件の特徴は RPE を当てるのに"
              "役立っていない。速度は MCV（上昇局面の平均速度）。", "", md_table(desc), ""]
    if not res_main.empty:
        for sch, t in titles.items():
            r = res_main[res_main["scheme"] == sch]
            if r.empty:
                continue
            lines += [f"## {t}{eval_note}", "", md_table(r[["condition", "model", "n", "subjects", "folds",
                                                             "mae", "rmse", "hit05", "hit10"]]), ""]
            if sch in figs:
                lines += [f"![]({figs[sch]})", ""]
    # 分析計画の比べ方（docs/分析計画.md §1・§5。計画で決めたモデルどうし。2026-12-01）
    if not plan_tab.empty:
        lines += [f"## 分析計画の比べ方（`docs/分析計画.md` §1・§5）{eval_note}", "",
                  "当て方: V = 動画の最後のレップの速度（線形回帰）、I = IMU の最後のレップの速度（線形回帰）、"
                  "P = 前回の申告から 1RM を出して当てる（学習しない）、M = 平均を答えるだけ、C = %1RM と回数（線形回帰）、"
                  "F = 動画の特徴すべて（リッジ）。モデルは計画で決めたもの（いちばん良いモデルを選び直さない）。"
                  f"比べるのは {PLAN_SUBJECT} のセットだけ（計画 §2。協力者のデータがあっても混ぜない）。", "",
                  "差は「左 − 右」の MAE（マイナスなら左の方が当たる）。両方で予測したセットだけを、同じセットの予測どうしで比べる。"
                  "区間は日を単位にした t 分布の 95 % 信頼区間（計画 §5。2026-12-13。差 ± t × 標準誤差、自由度 = 日 − 1）。"
                  f"前の版の区間（日を単位にしたブートストラップ。{args.n_boot} 回、乱数の種 {args.seed}）も並べる。"
                  "「区間と 0」は丸める前の区間の端で見た（値は `plan_comparisons.csv`。前の版は boot_ci_low・boot_ci_high）。"
                  "日ごとの勝ち負けは、その日の MAE が左の方が小さい日・大きい日・同じ日の数。", ""]
        lines += plan_judgment_lines(plan_tab, confirm_only)       # §5 の判定（2026-12-04）
        for sch in PLAN_SCHEMES:
            r = plan_tab[plan_tab["scheme"] == sch]
            if r.empty:
                continue
            tab = pd.DataFrame({
                "比べ方": [c + ("（主な問い）" if c == PLAN_MAIN else "") for c in r["comparison"]],
                "セット": r["n"].to_numpy(), "日": r["n_units"].to_numpy(),
                "差（95 % 信頼区間）": [fmt_ci(*v, signed=True) for v in zip(r["diff"], r["ci_low"], r["ci_high"])],
                "区間と 0": [ci_vs_zero(lo, hi) for lo, hi in zip(r["ci_low"], r["ci_high"])],
                "前の版の区間（ブートストラップ）": [fmt_ci(*v, signed=True)
                                          for v in zip(r["diff"], r["boot_ci_low"], r["boot_ci_high"])],
                "MAE（左 / 右）": [f"{x:.2f} / {y:.2f}" for x, y in zip(r["mae"], r["ref_mae"])],
                "±1 以内（左 / 右）": [f"{round(x * n)}/{n} / {round(y * n)}/{n}" if n else "—"
                                     for x, y, n in zip(r["hit10"], r["ref_hit10"], r["n"])],
                "日ごとの勝ち負け（左が小さい・大きい・同じ）": [f"{win}・{lose}・{tie}" for win, lose, tie
                                                      in zip(r["wins"], r["losses"], r["ties"])]})
            # 両方で予測したセットが無い組は、差・MAE・率が出せない（率を 0 % としない。2026-12-16、社員② の再監査）
            zero = (r["n"] == 0).to_numpy()
            tab.loc[zero, "差（95 % 信頼区間）"] = "対象 0 件のため集計なし"
            tab.loc[zero, ["前の版の区間（ブートストラップ）", "MAE（左 / 右）"]] = "—"
            role = "主" if sch == PLAN_SCHEMES[0] else "副"
            lines += [f"### {titles[sch]}（{role}）", "", md_table(tab), ""]
    # MAE と差の 95 % 信頼区間（2026-11-28）
    if not ci_tab.empty:
        lines += [f"## MAE の 95 % 信頼区間（ブートストラップ）{eval_note}", "",
                  "MAE（予測と申告の差の平均）が、どの日（汎用の評価では人）のデータだったかでどのくらい変わるかを見た。"
                  f"日（人）を、戻しながら同じ数だけ選び直して MAE を計算し直すことを {args.n_boot} 回くり返し"
                  f"（乱数の種 {args.seed}）、真ん中の 95 % を区間にした。同じ日のセットは似るので、日をまとめて選び直す"
                  "（セットを 1 つずつ選び直すと区間が狭く出る）。各条件は上の表でいちばん良いモデル。", "",
                  "「− mean_rpe」などの列は、その条件の MAE から相手の MAE を引いた差（マイナスならその条件の方が当たる）と、"
                  "その 95 % 信頼区間。両方で予測したセットだけを同じセットの予測どうしで比べ、選び直しも両方に同じものを当てる。"
                  "区間が 0 をまたいでいれば、どちらが良いとは言えない。すべての組は `mae_diff_ci.csv`。", ""]
        for sch, t in titles.items():
            r = ci_tab[ci_tab["scheme"] == sch]
            if r.empty:
                continue
            unit = UNIT_NAME[sch]
            d = diff_tab[diff_tab["scheme"] == sch] if not diff_tab.empty else diff_tab
            tab = pd.DataFrame({"condition": r["condition"].to_numpy(), "model": r["model"].to_numpy(),
                                "n": r["n"].to_numpy(), f"{unit}の数": r["n_units"].to_numpy(),
                                "MAE（95 % 信頼区間）": [fmt_ci(*v) for v in zip(r["mae"], r["ci_low"], r["ci_high"])]})
            for ref in ([c for c in CI_REFS if c in set(r["condition"])] if not d.empty else []):
                cell = {x.condition: fmt_ci(x.diff, x.ci_low, x.ci_high, signed=True) if x.n else "対象 0 件のため集計なし"
                        for x in d[d["ref_condition"] == ref].itertuples()}
                tab[f"− {ref}"] = [cell.get(c, "—") for c in tab["condition"]]
            lines += [f"### {t}（{unit}を単位に選び直す）", "", md_table(tab), ""]
        lines += ["- 区間は粗い（参考値）。選び直す単位（日・人）が少ないと、区間はやや狭く出やすい。",
                  "- 各条件のいちばん良いモデルを同じデータで選んでいるので、MAE も差も実際より少し良く見える。",
                  "- 比べる組が多いと、たまたま 0 をまたがない組も出る。結論には前もって決めた比べ方だけを使う。", ""]
    # 学習データの範囲 × 評価の範囲（各条件で、主結果がいちばん良いモデル）
    if not res.empty and (len(train_sets) > 1 or len(eval_sets) > 1):
        lines += ["## 学習データの範囲の比較（RPE 5 未満の軽いセットを学習に入れるか）", "",
                  "セルは MAE / ±1 RPE 以内率（n）。テストに使うセットはどちらの学習でも同じ。"
                  f"分析計画の判定は「学習 {label_train(main_train)} → 評価 {label_eval(main_eval)}」の組だけで、"
                  "ほかの列（全 RPE で学習したもの・全セットで評価したもの）は参考。", ""]
        for sch, t in titles.items():
            r = res[res["scheme"] == sch]
            if r.empty or res_main.empty:
                continue
            best_m = (res_main[res_main["scheme"] == sch].sort_values("mae")
                      .groupby("condition").head(1)[["condition", "model"]])
            tab = r.merge(best_m, on=["condition", "model"])
            if tab.empty:
                continue
            tab["cell"] = [f"{m:.2f} / {h:.0%}（{int(n)}）" for m, h, n in zip(tab["mae"], tab["hit10"], tab["n"])]
            piv = tab.pivot_table(index=["condition", "model"], columns=["train_set", "eval_set"],
                                  values="cell", aggfunc="first")
            piv = piv.reindex(columns=[(tr, ev) for tr in train_sets for ev in eval_sets]).fillna("—")
            piv.columns = [f"学習 {label_train(tr)} → 評価 {label_eval(ev)}" for tr, ev in piv.columns]
            lines += [f"### {t}", "", md_table(piv.reset_index()), ""]
    curve_note = ("曲線は各条件を線形回帰（無ければリッジ）で描いている（凡例に表示）。少ないセッションでも学習できる"
                  "モデルにそろえるためで、上の表のいちばん良いモデルとは違うことがある。")
    for key, t in [("D", "## D. 本人のデータだけで学習（何セッションで実用水準か）"),
                   ("C", "## C. 汎用モデル ＋ 本人 k セッション（パーソナライズの効果）")]:
        if key in figs:
            lines += [t, "", curve_note, "", f"![]({figs[key]})", ""]
    if "scatter" in figs:
        lines += ["## 最良モデルの予測", "",
                  f"選んだ評価: {titles[primary]}。その成績で MAE がいちばん小さい条件とモデル（比べる基準と、学習しない P は除く）。"
                  "汎用の評価（B）があっても、本人専用の評価（A）があれば A で選ぶ（2026-12-10）。",
                  "", f"![]({figs['scatter']})", ""]
    for k in [k for k in figs if k.startswith("imp_")]:
        lines += [f"## 特徴量重要度（{k[4:]}）", "", f"![]({figs[k]})", ""]
    lines += ["## 注意", "",
              "- n が小さい結果は参考値。MAE の差が小さいときは結論を出さない。",
              "- IMU の条件は IMU が使える試技（本人）だけ、動画の条件は動画が使える試技だけで評価しているので、"
              "条件ごとに n が違う。",
              "- 同じセッションのセットが学習とテストにまたがることはない。",
              "- T（時系列に沿った評価）は、その日より前の日だけで学習する（後の日のデータで前の日を当てない）。1 日目は当てない。"
              "当て方は分析計画の 6 つだけ。",
              f"- `{PREV_COND}`（P）は学習しない。日を 1 つずつ外す評価（A）でも当てる日より前の日の申告だけを使うので、"
              "予測は T と同じ。汎用の評価（B）・学習曲線（C・D）には出さない。",
              f"- RPE {args.eval_min_rpe:g} 未満は申告がぶれやすい（限界から遠いほど RIR の見積もりがずれる）ので、"
              "主結果の評価から外している。",
              f"- 「RPE {args.train_min_rpe:g} 以上だけで学習」したモデルは {args.train_min_rpe:g} 未満を予測しない"
              f"（予測を {args.train_min_rpe:g}〜10 に収める。{args.train_min_rpe:g} と出たら"
              f"「{args.train_min_rpe:g} 以下」の意味）。"]
    if main_tmin is not None:
        lines += [f"- 主結果の学習には RPE {main_tmin:g} 未満の軽いセットを使わない（2026-11-17 から。それまでは全 RPE で学習）。"
                  "軽いセットの RPE は目安で付けていて、数字の違いに意味がないため。全 RPE で学習した結果は"
                  "「学習データの範囲の比較」の表にある。結果を見て範囲を選び直さない。"]
    lines += [""]
    if log:
        lines += ["## スキップした評価", ""] + [f"- {m}" for m in log] + [""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[OK] {out_dir}")
    if not res_main.empty:
        print(f"主結果（学習: {label_train(main_train)}／評価: {label_eval(main_eval)}）")
        print(res_main[["scheme", "condition", "model", "n", "mae", "hit10"]].to_string(index=False))
    if len(train_sets) > 1:
        print("  学習データの範囲の比較は report.md の後半の表")
    if not plan_tab.empty:
        print(f"  分析計画の比べ方: report.md の節と {out_dir / 'plan_comparisons.csv'}")
    for m in log:
        print(f"  [SKIP] {m}")
    print(f"  レポート: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
