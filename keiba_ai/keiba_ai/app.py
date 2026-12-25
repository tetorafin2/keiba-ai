"""
競馬予想AI パートナー（Streamlit + Gemini API + 今週のレース自動取得対応）
起動コマンド: streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from fetcher import fetch_race_list, fetch_shutuba, get_upcoming_weekend_dates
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

st.title("🏇 競馬予想AIパートナー（URL不要・自動取得対応）")
st.caption("今週のJRAレースを選ぶだけで出馬表・枠順・最新オッズを自動取得し、期待値計算とGemini相談ができるアプリ")


# --- セッション状態の初期化 ---
if "horses_df" not in st.session_state:
    if SAMPLE_CSV.exists():
        st.session_state.horses_df = pd.read_csv(SAMPLE_CSV)
    else:
        st.session_state.horses_df = pd.DataFrame(
            columns=["馬番", "枠番", "馬名", "騎手", "斤量", "単勝オッズ", "複勝オッズ下限", "複勝オッズ上限", "調教評価", "道悪適性", "コース実績", "近走評価", "メモ"]
        )

if "race_name" not in st.session_state:
    st.session_state.race_name = "第71回 有馬記念（GⅠ）"
if "course_info" not in st.session_state:
    st.session_state.course_info = "中山 芝2500m（右）"
if "bias_type" not in st.session_state:
    st.session_state.bias_type = "内枠有利"
if "going" not in st.session_state:
    st.session_state.going = "良"
if "race_list_cache" not in st.session_state:
    st.session_state.race_list_cache = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# --- サイドバー設定 ---
with st.sidebar:
    st.header("1. 今週のレース自動取得")
    weekend_dates = get_upcoming_weekend_dates()
    selected_date = st.date_input("開催日（デフォルトは今週の土日）", value=weekend_dates[1])

    if st.button("今週のレース一覧を読み込む", use_container_width=True):
        with st.spinner("JRAレース一覧を取得中..."):
            try:
                races = fetch_race_list(selected_date)
                if races:
                    st.session_state.race_list_cache = races
                    st.success(f"{len(races)}レース取得しました！")
                else:
                    st.warning("該当日の開催が見つかりませんでした。土日を選んでください。")
            except Exception as e:
                st.error(f"取得に失敗しました: {e}")

    if st.session_state.race_list_cache:
        race_labels = [r["label"] for r in st.session_state.race_list_cache]
        chosen_idx = st.selectbox("レースを選択（重賞が先頭）", range(len(race_labels)), format_func=lambda i: race_labels[i])
        if st.button("このレースの出馬表＆最新オッズを取得", type="primary", use_container_width=True):
            target = st.session_state.race_list_cache[chosen_idx]
            with st.spinner(f"{target['race_name']} を取得中..."):
                try:
                    fetched_df, meta = fetch_shutuba(target["race_id"])
                    if not fetched_df.empty:
                        st.session_state.horses_df = fetched_df
                        st.session_state.race_name = meta["race_name"]
                        st.session_state.course_info = meta["course_info"]
                        st.session_state.going = meta["going"]
                        st.session_state.bias_type = meta["bias_type"]
                        st.session_state.chat_messages = []
                        st.success(f"{meta['race_name']}（{len(fetched_df)}頭）を自動反映しました！")
                        st.rerun()
                    else:
                        st.warning("出馬表がまだ公開されていない可能性があります。")
                except Exception as e:
                    st.error(f"出馬表の取得に失敗しました: {e}")

    st.divider()
    st.header("2. レース条件＆予算")
    race_name = st.text_input("レース名", value=st.session_state.race_name)
    course_info = st.text_input("コース", value=st.session_state.course_info)
    bias_options = ["内枠有利", "フラット", "外枠有利"]
    bias_type = st.selectbox("枠順傾向", bias_options, index=bias_options.index(st.session_state.bias_type))
    going_options = ["良", "稍重", "重", "不良"]
    going = st.selectbox("当日の馬場状態", going_options, index=going_options.index(st.session_state.going))
    budget = st.number_input("予算（円）", min_value=300, max_value=100000, value=3000, step=100)
    style = st.selectbox(
        "買い方スタイル",
        ["バランス", "安定・元本守り", "一撃ロマン（3連複・馬連込み）"],
        index=0,
    )

    st.divider()
    st.subheader("Gemini API設定")
    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    if not default_key:
        default_key = os.environ.get("GEMINI_API_KEY", "")

    api_key = st.text_input(
        "GEMINI_API_KEY",
        value=default_key,
        type="password",
        help="Streamlit Secrets または環境変数に設定済みなら自動入力されます",
    )
    model_name = st.selectbox("使用モデル", ["gemini-2.5-flash", "gemini-2.5-pro"], index=0)

    news_memo = st.text_area(
        "追い切り・天気・展開メモ（チャットに反映）",
        value="気になる追い切り評価や天気予報があればここに書くとAIが踏まえて予想します。",
        height=90,
    )


cond = RaceCondition(
    race_name=race_name,
    course_info=course_info,
    bias_type=bias_type,
    going=going,
    budget=int(budget),
    style=style,
    news_memo=news_memo,
)

tab1, tab2, tab3 = st.tabs(["1. 出馬表・オッズ", "2. AIスコア＆買い目提案", "3. AIと予想を相談（チャット）"])

# --- Tab 1: 出馬表 ---
with tab1:
    st.subheader(f"{race_name}｜出走馬データ（セルを直接編集も可）")
    st.caption("左サイドバーの「今週のレース一覧を読み込む」からURL不要で自動取得できます。調教評価(S/A/B/C)やメモだけ軽く書き足すと精度が上がります。")

    with st.expander("予備：CSV読み込み／保存を使う場合"):
        col_u1, col_u2 = st.columns([2, 1])
        with col_u1:
            uploaded = st.file_uploader("CSVファイルを読み込む", type=["csv"])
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
        st.warning("左サイドバーからレースを取得するか、Tab 1で出走馬を入力してください。")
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
    st.caption("上のAIスコア・期待値・買い目・最新メモをすべて共有した状態で相談できます。")

    if not GENAI_AVAILABLE:
        st.error("google-genai パッケージが未インストールです。")
    elif not api_key:
        st.warning("左サイドバーまたは Streamlit Secrets に GEMINI_API_KEY を設定してください。")
    else:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input("例：なんで1位がこの馬なの？／雨になったらどう変える？／3連複の穴馬は？")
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
