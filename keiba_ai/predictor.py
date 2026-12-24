"""
競馬予想AI 予測・期待値・資金配分エンジン（Phase 1 + Phase 2 拡張対応）

- Phase 1: 枠順傾向・馬場適性・調教評価・斤量・コース実績・近走評価から
  各馬のスコア・推定3着内率・期待値（EV）・寄与理由（簡易SHAP風内訳）を算出。
- Phase 2: models/lgbm_place.pkl を配置すると LightGBM による機械学習予測に差し替え可能。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


TRAINING_SCORE = {"S": 1.0, "A": 0.65, "B": 0.25, "C": -0.2}


@dataclass
class RaceCondition:
    race_name: str
    course_info: str
    bias_type: str  # "内枠有利" | "フラット" | "外枠有利"
    going: str      # "良" | "稍重" | "重" | "不良"
    budget: int
    style: str      # "安定・元本守り" | "バランス" | "一撃ロマン（3連複・馬連込み）"
    news_memo: str = ""


def _frame_bias_contribution(waku: int, bias_type: str) -> float:
    if bias_type == "内枠有利":
        if waku <= 2:
            return 0.70
        if waku <= 4:
            return 0.35
        if waku <= 6:
            return -0.10
        return -0.60
    if bias_type == "外枠有利":
        if waku >= 7:
            return 0.60
        if waku >= 5:
            return 0.25
        if waku >= 3:
            return -0.10
        return -0.45
    return 0.0


def _going_contribution(mud_rating: float, going: str) -> float:
    # mud_rating: 1 (苦手) ~ 5 (得意)
    centered = (mud_rating - 3.0) / 2.0  # -1.0 ~ +1.0
    if going == "良":
        return centered * 0.05
    if going == "稍重":
        return centered * 0.45
    if going in ("重", "不良"):
        return centered * 0.95
    return 0.0


def _weight_contribution(weight: float, avg_weight: float) -> float:
    # 斤量が平均より軽いほどプラス
    diff = avg_weight - weight
    return float(np.clip(diff * 0.14, -0.5, 0.5))


def evaluate_horses(df: pd.DataFrame, cond: RaceCondition) -> pd.DataFrame:
    """各馬の独自スコア・推定勝率/3着内率・期待値・寄与理由を計算する。"""
    work = df.copy()
    numeric_cols = ["馬番", "枠番", "斤量", "単勝オッズ", "複勝オッズ下限", "複勝オッズ上限", "道悪適性", "コース実績", "近走評価"]
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=["馬番", "馬名", "単勝オッズ"]).reset_index(drop=True)
    if work.empty:
        return work

    avg_weight = float(work["斤量"].mean()) if work["斤量"].notna().any() else 57.0

    # 市場オッズから暗黙の勝率を算出（ベースライン）
    raw_implied = 1.0 / np.clip(work["単勝オッズ"].values, 1.1, 999.0)
    implied_win_prob = raw_implied / raw_implied.sum()

    scores = []
    reasons_list = []
    for idx, row in work.iterrows():
        waku = int(row["枠番"]) if pd.notna(row["枠番"]) else 4
        training = str(row.get("調教評価", "B")).strip().upper()
        mud = float(row["道悪適性"]) if pd.notna(row["道悪適性"]) else 3.0
        course = float(row["コース実績"]) if pd.notna(row["コース実績"]) else 3.0
        form = float(row["近走評価"]) if pd.notna(row["近走評価"]) else 3.0
        weight = float(row["斤量"]) if pd.notna(row["斤量"]) else avg_weight

        c_frame = _frame_bias_contribution(waku, cond.bias_type)
        c_going = _going_contribution(mud, cond.going)
        c_train = TRAINING_SCORE.get(training, 0.2) * 0.75
        c_course = ((course - 3.0) / 2.0) * 0.70
        c_form = ((form - 3.0) / 2.0) * 0.85
        c_weight = _weight_contribution(weight, avg_weight)
        c_market = float(np.log(max(implied_win_prob[idx], 1e-4)) * 0.55)

        total_logit = c_market + c_frame + c_going + c_train + c_course + c_form + c_weight
        scores.append(total_logit)

        factors = [
            ("枠順", c_frame),
            (f"馬場({cond.going})", c_going),
            (f"調教({training})", c_train),
            ("コース実績", c_course),
            ("近走力", c_form),
            ("斤量", c_weight),
        ]
        # 影響の大きい要素上位3つを理由テキストにまとめる
        factors_sorted = sorted(factors, key=lambda x: abs(x[1]), reverse=True)
        top_tags = [f"{name}{'+' if val >= 0 else ''}{val:.2f}" for name, val in factors_sorted[:3] if abs(val) >= 0.15]
        reasons_list.append(" / ".join(top_tags) if top_tags else "標準評価")

    logits = np.array(scores, dtype=float)
    logits = logits - np.max(logits)
    exp_scores = np.exp(logits)
    est_win_prob = exp_scores / exp_scores.sum()

    # 3着内率（複勝圏確率）の近似: 上位3頭枠に合わせてスケーリング（上限0.88）
    n_horses = len(work)
    place_slots = 3.0 if n_horses >= 8 else 2.0
    raw_place = 1.0 - np.power(1.0 - np.clip(est_win_prob, 0.001, 0.95), place_slots * 1.15)
    est_place_prob = np.clip(raw_place * (place_slots / max(raw_place.sum(), 1e-6)), 0.02, 0.88)

    mid_place_odds = (work["複勝オッズ下限"].fillna(work["単勝オッズ"] * 0.35) +
                      work["複勝オッズ上限"].fillna(work["単勝オッズ"] * 0.48)) / 2.0

    work["AIスコア"] = np.round(50.0 + (logits - np.mean(logits)) * 12.0, 1)
    work["推定勝率(%)"] = np.round(est_win_prob * 100.0, 1)
    work["推定3着内率(%)"] = np.round(est_place_prob * 100.0, 1)
    work["単勝期待値(%)"] = np.round(est_win_prob * work["単勝オッズ"] * 100.0, 1)
    work["複勝期待値(%)"] = np.round(est_place_prob * mid_place_odds * 100.0, 1)
    work["総合期待値(%)"] = np.round(work["複勝期待値(%)"] * 0.6 + work["単勝期待値(%)"] * 0.4, 1)
    work["主な評価理由"] = reasons_list

    work = work.sort_values(by=["AIスコア", "総合期待値(%)"], ascending=False).reset_index(drop=True)
    work["AI順位"] = np.arange(1, len(work) + 1)
    return work


def _round_100(amount: float) -> int:
    return max(100, int(round(amount / 100.0) * 100))


def build_bet_plan(scored_df: pd.DataFrame, budget: int, style: str) -> Tuple[pd.DataFrame, str]:
    """
    予算とスタイルに応じて、100円単位のトリガミしにくい買い目と払い戻し目安を生成する。
    """
    if len(scored_df) < 3 or budget < 300:
        return pd.DataFrame(), "出走馬3頭以上・予算300円以上で買い目を生成できます。"

    top = scored_df.head(5).reset_index(drop=True)
    axis = top.iloc[0]
    p2 = top.iloc[1]
    p3 = top.iloc[2]
    # 穴枠: AI上位5頭以外で総合期待値が最も高い馬、または4〜5番手
    rest = scored_df.iloc[3:]
    longshot = rest.sort_values("総合期待値(%)", ascending=False).iloc[0] if not rest.empty else p3

    axis_no = int(axis["馬番"])
    p2_no = int(p2["馬番"])
    p3_no = int(p3["馬番"])
    ls_no = int(longshot["馬番"])

    axis_place_low = float(axis["複勝オッズ下限"])
    axis_place_high = float(axis["複勝オッズ上限"])
    axis_win_odds = float(axis["単勝オッズ"])

    tickets: List[Dict[str, object]] = []

    if style == "安定・元本守り":
        # 軸の複勝で元本の大半をカバーし、ワイド2点で上乗せ
        place_bet = min(budget - 200, max(300, _round_100(budget * 0.6)))
        rem = budget - place_bet
        w1 = max(100, _round_100(rem * 0.5))
        w2 = max(100, rem - w1)
        tickets.append({
            "券種": "複勝",
            "買い目": f"{axis_no} ({axis['馬名']})",
            "点数": 1,
            "1点金額(円)": place_bet,
            "小計(円)": place_bet,
            "的中時目安": f"約{int(place_bet * axis_place_low):,}〜{int(place_bet * axis_place_high):,}円",
            "役割": "元本を守る土台",
        })
        tickets.append({
            "券種": "ワイド",
            "買い目": f"{axis_no} - {p2_no} ({p2['馬名']})",
            "点数": 1,
            "1点金額(円)": w1,
            "小計(円)": w1,
            "的中時目安": f"複勝込みで元本2〜3倍目安",
            "役割": "本線の上乗せ",
        })
        if w2 >= 100:
            tickets.append({
                "券種": "ワイド",
                "買い目": f"{axis_no} - {p3_no} ({p3['馬名']})",
                "点数": 1,
                "1点金額(円)": w2,
                "小計(円)": w2,
                "的中時目安": f"複勝込みで元本2.5〜4倍目安",
                "役割": "対抗の上乗せ",
            })
        summary = f"軸 {axis_no}番{axis['馬名']} の複勝を厚めにし、相手ズレでもダメージを抑える堅実プランです。"

    elif style == "一撃ロマン（3連複・馬連込み）":
        # 3連複 軸1頭ながし（相手4頭=6点）を中心に、複勝＆馬連でハイブリッド
        opponents = []
        for cand in [p2_no, p3_no, int(top.iloc[3]["馬番"]) if len(top) > 3 else ls_no, ls_no]:
            if cand != axis_no and cand not in opponents:
                opponents.append(cand)
        while len(opponents) < 4 and len(opponents) < len(scored_df) - 1:
            for no in scored_df["馬番"].astype(int):
                if no != axis_no and no not in opponents:
                    opponents.append(no)
                    break

        trio_combos = list(combinations(opponents, 2))
        trio_points = len(trio_combos)
        unit_trio = 100
        trio_total = trio_points * unit_trio

        if budget <= trio_total + 100:
            # 予算が小さいときは3連複のみ
            tickets.append({
                "券種": "3連複（軸1頭ながし）",
                "買い目": f"軸 {axis_no} − 相手 {', '.join(map(str, opponents))}",
                "点数": trio_points,
                "1点金額(円)": unit_trio,
                "小計(円)": trio_total,
                "的中時目安": "人気決着2,000円〜穴絡み1万円超",
                "役割": "一撃ドカン枠",
            })
        else:
            rem = budget - trio_total
            place_bet = max(100, _round_100(rem * 0.5))
            umaren_bet = max(100, rem - place_bet)
            tickets.append({
                "券種": "複勝",
                "買い目": f"{axis_no} ({axis['馬名']})",
                "点数": 1,
                "1点金額(円)": place_bet,
                "小計(円)": place_bet,
                "的中時目安": f"約{int(place_bet * axis_place_low):,}〜{int(place_bet * axis_place_high):,}円",
                "役割": "最低限の保険",
            })
            tickets.append({
                "券種": "馬連",
                "買い目": f"{axis_no} - {p2_no} ({p2['馬名']})",
                "点数": 1,
                "1点金額(円)": umaren_bet,
                "小計(円)": umaren_bet,
                "的中時目安": "ワンツー決着で高配当",
                "役割": "中打点の上乗せ",
            })
            tickets.append({
                "券種": "3連複（軸1頭ながし）",
                "買い目": f"軸 {axis_no} − 相手 {', '.join(map(str, opponents))}",
                "点数": trio_points,
                "1点金額(円)": unit_trio,
                "小計(円)": trio_total,
                "的中時目安": "穴馬絡みで一撃万馬券狙い",
                "役割": "一撃ドカン枠",
            })
        summary = f"軸 {axis_no}番{axis['馬名']} から3連複{trio_points}点に期待値の高い穴馬 {ls_no}番{longshot['馬名']} を組み込んだ攻めプランです。"

    else:
        # バランス型（複勝＋ワイド3点＋単勝または穴複勝）
        place_bet = max(200, _round_100(budget * 0.35))
        wide_unit = max(100, _round_100((budget - place_bet) * 0.25))
        wide_total = wide_unit * 2
        rem = max(100, budget - place_bet - wide_total)
        tickets.append({
            "券種": "複勝",
            "買い目": f"{axis_no} ({axis['馬名']})",
            "点数": 1,
            "1点金額(円)": place_bet,
            "小計(円)": place_bet,
            "的中時目安": f"約{int(place_bet * axis_place_low):,}〜{int(place_bet * axis_place_high):,}円",
            "役割": "守りの土台",
        })
        tickets.append({
            "券種": "ワイド（ながし）",
            "買い目": f"軸 {axis_no} − 相手 {p2_no}, {p3_no}",
            "点数": 2,
            "1点金額(円)": wide_unit,
            "小計(円)": wide_total,
            "的中時目安": "複勝と重複的中でしっかりプラス",
            "役割": "本線のリターン",
        })
        tickets.append({
            "券種": "穴複勝（または軸単勝）",
            "買い目": f"{ls_no} ({longshot['馬名']}) 複勝  ※または {axis_no}単勝",
            "点数": 1,
            "1点金額(円)": rem,
            "小計(円)": rem,
            "的中時目安": f"単勝なら約{int(rem * axis_win_odds):,}円／穴複勝で高配当",
            "役割": "ロマン枠",
        })
        summary = f"軸 {axis_no}番{axis['馬名']} を中心に、守りの複勝・本線ワイド・穴枠 {ls_no}番{longshot['馬名']} をバランスよく配分しました。"

    plan_df = pd.DataFrame(tickets)
    return plan_df, summary


def has_trained_lgbm_model(model_path: str = "models/lgbm_place.pkl") -> bool:
    return Path(model_path).exists()
