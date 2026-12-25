"""
競馬予想AI パートナー（Streamlit + Gemini API）
起動コマンド: streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from predictor import RaceCondition, build_bet_plan, evaluate_horses

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


DATA_DIR = Path(__file__).parent / "data"
SAMPLE_CSV = DATA_DIR / "arima_2026_sample.csv"

st.set_page_config(
    page_title="競馬予想AIパートナー",
    page_icon="🏇",
    layout="wide",
)

st.title("🏇 競馬予想AIパートナー（月額0円・会話対応）")
st.caption("出馬表・最新オッズ・馬場条件から期待値と買い目を計算し、Geminiと理由を相談できるローカルアプリ")


# --- サイドバー設定 ---
with st.sidebar:
    st.header("レース条件＆設定")
    race_name = st.text_input("レース名", value="第71回 有馬記念（GⅠ）")
    course_info = st.text_input("コース", value="中山 芝2500m（右）")
    bias_type = st.selectbox("枠順傾向", ["内枠有利", "フラット", "外枠有利"], index=0)
    going = st.selectbox("当日の馬場状態", ["良", "稍重", "重", "不良"], index=0)
    budget = st.number_input("予算（円）", min_value=300, max_value=100000, value=3000, step=100)
    style = st.selectbox(
        "買い方スタイル",
        ["バランス", "安定・元本守り", "一撃ロマン（3連複・馬連込み）"],
        index=0,
    )

    st.divider()
    st.subheader("Gemini API設定（チャット用）")
    api_key = st.text_input(
        "GEMINI_API_KEY",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Google AI Studio で無料発行したAPIキーを入力（環境変数 GEMINI_API_KEY でも可）",
    )
    model_name = st.selectbox("使用モデル", ["gemini-3.5-flash-lite", "gemini-2.5-pro"], index=0)

    news_memo = st.text_area(
        "最新ニュース・追い切りメモ",
        value="公開枠順抽選の結果が出たら、出馬表の枠番・馬番と最新オッズを書き換えて再計算してください。",
        height=110,
    )


# --- セッション状態の初期化 ---
if "horses_df" not in st.session_state:
    if SAMPLE_CSV.exists():
        st.session_state.horses_df = pd.read_csv(SAMPLE_CSV)
    else:
        st.session_state.horses_df = pd.DataFrame(
            columns=["馬番", "枠番", "馬名", "騎手", "斤量", "単勝オッズ", "複勝オッズ下限", "複勝オッズ上限", "調教評価", "道悪適性", "コース実績", "近走評価", "メモ"]
        )

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


cond = RaceCondition(
    race_name=race_name,
    course_info=course_info,
    bias_type=bias_type,
    going=going,
    budget=int(budget),
    style=style,
    news_memo=news_memo,
)

tab1, tab2, tab3 = st.tabs(["1. 出馬表・オッズ入力", "2. AIスコア＆買い目提案", "3. AIと予想を相談（チャット）"])

# --- Tab 1: 出馬表入力 ---
with tab1:
    st.subheader("出走馬データ（表を直接クリックして編集できます）")
    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        uploaded = st.file_uploader("CSVファイルを読み込む（任意）", type=["csv"])
        if uploaded is not None:
            st.session_state.horses_df = pd.read_csv(uploaded)
            st.success("CSVを読み込みました！")
    with col_u2:
        csv_bytes = st.session_state.horses_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "今の出馬表をCSV保存",
            data=csv_bytes,
            file_name=f"{race_name}_entry.csv",
            mime="text/csv",
        )

    st.caption("調教評価: S / A / B / C ｜ 道悪適性・コース実績・近走評価: 1（低い）〜 5（高い）")
    edited_df = st.data_editor(
        st.session_state.horses_df,
        num_rows="dynamic",
        use_container_width=True,
        key="horse_editor",
    )
    st.session_state.horses_df = edited_df


# --- 予測計算 ---
scored_df = evaluate_horses(st.session_state.horses_df, cond)
plan_df, plan_summary = build_bet_plan(scored_df, cond.budget, cond.style)

# --- Tab 2: AIスコア＆買い目提案 ---
with tab2:
    if scored_df.empty:
        st.warning("Tab 1 で出走馬データを入力してください。")
    else:
        st.subheader(f"{race_name}｜AI評価ランキング（馬場: {going} / 傾向: {bias_type}）")
        display_cols = [
            "AI順位", "馬番", "枠番", "馬名", "単勝オッズ",
            "AIスコア", "推定3着内率(%)", "複勝期待値(%)", "単勝期待値(%)", "主な評価理由",
        ]
        st.dataframe(scored_df[display_cols], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader(f"おすすめ買い目（予算 {cond.budget:,}円 ／ {cond.style}）")
        st.info(plan_summary)
        if not plan_df.empty:
            st.dataframe(plan_df, use_container_width=True, hide_index=True)
            total_cost = int(plan_df["小計(円)"].sum())
            st.caption(f"合計購入金額: **{total_cost:,}円**（ウインズのスマッピー入力そのまま対応）")


# --- Tab 3: Gemini チャット相談 ---
with tab3:
    st.subheader("AI予想パートナーとチャット相談")
    st.caption("上のAIスコア・期待値・買い目・最新メモをすべて共有した状態で、理由の深掘りや条件変更を相談できます。")

    if not GENAI_AVAILABLE:
        st.error("google-genai パッケージが未インストールです。`pip install -r requirements.txt` を実行してください。")
    elif not api_key:
        st.warning("左サイドバーに無料の Gemini API キー（Google AI Studio で取得）を入力するとチャットが使えます。")
    else:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input("例：なんで1位がこの馬なの？／雨になったら買い目どう変える？／1500円に削るなら？")
        if user_prompt:
            st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            context_table = scored_df[
                ["AI順位", "馬番", "枠番", "馬名", "騎手", "斤量", "単勝オッズ", "複勝オッズ下限", "複勝オッズ上限",
                 "AIスコア", "推定3着内率(%)", "総合期待値(%)", "主な評価理由", "メモ"]
            ].to_markdown(index=False) if not scored_df.empty else "データなし"
            plan_table = plan_df.to_markdown(index=False) if not plan_df.empty else "未生成"

            system_instruction = f"""あなたはデータ根拠と冷静な資金管理を重視する競馬予想パートナーです。
以下の最新レース条件・AI計算結果・買い目案を前提に、ユーザーの質問に具体的かつ分かりやすく日本語で答えてください。
不確実なことは断定せず、リスク（過剰人気・外枠ロス・トリガミなど）も正直に伝えてください。

【レース条件】
- レース名: {cond.race_name} ({cond.course_info})
- 枠順傾向: {cond.bias_type} / 馬場状態: {cond.going}
- 予算: {cond.budget}円 / スタイル: {cond.style}
- 最新メモ: {cond.news_memo}

【AI評価テーブル】
{context_table}

【現在の買い目案】
{plan_table}
"""

            with st.chat_message("assistant"):
                with st.spinner("予想を分析中..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        contents = []
                        for m in st.session_state.chat_messages:
                            role = "user" if m["role"] == "user" else "model"
                            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))

                        response = client.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                system_instruction=system_instruction,
                                temperature=0.5,
                            ),
                        )
                        reply = response.text or "回答を生成できませんでした。"
                    except Exception as e:
                        reply = f"API呼び出しでエラーが発生しました: {e}"
                st.markdown(reply)
            st.session_state.chat_messages.append({"role": "assistant", "content": reply})

        if st.session_state.chat_messages and st.button("チャット履歴をリセット"):
            st.session_state.chat_messages = []
            st.rerun()
