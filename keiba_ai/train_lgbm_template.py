"""
Phase 2 拡張用テンプレート: 過去レースCSVから LightGBM で3着内率予測モデルを学習＆回収率検証するスクリプト

使い方:
1. Kaggle 等で入手した過去レースCSVを data/history.csv に配置
2. pip install lightgbm scikit-learn shap
3. python train_lgbm_template.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    csv_path = Path("data/history.csv")
    if not csv_path.exists():
        print("data/history.csv が見つかりません。Kaggle等の過去レースCSVを配置してから実行してください。")
        return

    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    df = pd.read_csv(csv_path)
    # 必須列の例: race_date, waku, umaban, kinryo, odds, pop, prev_rank, rank
    df["target_place"] = (df["rank"] <= 3).astype(int)
    df = df.sort_values("race_date").reset_index(drop=True)

    features = ["waku", "umaban", "kinryo", "odds", "pop", "prev_rank"]
    split_idx = int(len(df) * 0.8)  # 未来リーク防止のため時系列分割
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        random_state=42,
    )
    model.fit(train_df[features], train_df["target_place"])

    preds = model.predict_proba(test_df[features])[:, 1]
    auc = roc_auc_score(test_df["target_place"], preds)
    print(f"テストAUC（3着内予測）: {auc:.4f}")

    # 簡易バックテスト: 期待値が高い馬だけ単勝100円買いした場合の回収率
    test_df = test_df.copy()
    test_df["pred_place"] = preds
    test_df["ev_proxy"] = test_df["pred_place"] * test_df["odds"]
    bet_df = test_df[test_df["ev_proxy"] >= 2.2]
    if not bet_df.empty:
        total_bet = len(bet_df) * 100
        total_return = (bet_df.loc[bet_df["rank"] == 1, "odds"] * 100).sum()
        roi = total_return / total_bet * 100.0
        print(f"簡易単勝バックテスト: {len(bet_df)}点購入 / 回収率 {roi:.1f}%")

    Path("models").mkdir(exist_ok=True)
    with open("models/lgbm_place.pkl", "wb") as f:
        pickle.dump(model, f)
    print("models/lgbm_place.pkl に保存しました。")


if __name__ == "__main__":
    main()
