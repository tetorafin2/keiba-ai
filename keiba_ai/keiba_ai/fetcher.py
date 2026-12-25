"""
JRAレース一覧・出馬表・オッズ自動取得モジュール（URL入力不要）
netkeibaの公開ページから開催日のレース一覧と出馬表データを自動取得する。
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Dict, List, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
}

VENUE_MAP = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}


def get_upcoming_weekend_dates(today: dt.date | None = None) -> List[dt.date]:
    """直近の土日（開催中ならその土日、平日なら次の土日）の日付を返す。"""
    if today is None:
        today = dt.date.today()
    weekday = today.weekday()  # Mon=0 ... Sat=5, Sun=6
    if weekday == 5:
        sat, sun = today, today + dt.timedelta(days=1)
    elif weekday == 6:
        sat, sun = today - dt.timedelta(days=1), today
    else:
        days_to_sat = 5 - weekday
        sat = today + dt.timedelta(days=days_to_sat)
        sun = sat + dt.timedelta(days=1)
    return [sat, sun]


def fetch_race_list(kaisai_date: dt.date) -> List[Dict[str, str]]:
    """指定日(YYYYMMDD)のJRAレース一覧を自動取得する。重賞・メインレースを上位に並べる。"""
    ymd = kaisai_date.strftime("%Y%m%d")
    url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={ymd}"
    resp = requests.get(url, headers=HEADERS, timeout=12)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    soup = BeautifulSoup(resp.text, "html.parser")
    races: List[Dict[str, str]] = []
    seen = set()

    for a in soup.select('a[href*="race_id="]'):
        href = a.get("href", "")
        m = re.search(r"race_id=(\d{12})", href)
        if not m:
            continue
        race_id = m.group(1)
        if race_id in seen:
            continue
        seen.add(race_id)

        venue_code = race_id[4:6]
        venue = VENUE_MAP.get(venue_code, "JRA")
        race_num = int(race_id[10:12])

        title_el = a.select_one(".ItemTitle")
        raw_title = title_el.get_text(" ", strip=True) if title_el else a.get_text(" ", strip=True)
        raw_title = re.sub(r"\s+", " ", raw_title).strip()
        if not raw_title:
            raw_title = f"{venue}{race_num}R"

        # 重賞バッジ判定
        grade = ""
        if a.select_one(".Icon_GradeType1") or "G1" in raw_title or "GⅠ" in raw_title:
            grade = "G1"
        elif a.select_one(".Icon_GradeType2") or "G2" in raw_title or "GⅡ" in raw_title:
            grade = "G2"
        elif a.select_one(".Icon_GradeType3") or "G3" in raw_title or "GⅢ" in raw_title:
            grade = "G3"

        grade_tag = f"[{grade}] " if grade else ""
        label = f"{kaisai_date.strftime('%m/%d')} {venue}{race_num}R {grade_tag}{raw_title}"
        priority = (0 if grade == "G1" else 1 if grade == "G2" else 2 if grade == "G3" else 3 if race_num == 11 else 4, race_num, venue_code)

        races.append({
            "race_id": race_id,
            "label": label,
            "race_name": raw_title,
            "venue": venue,
            "race_num": str(race_num),
            "grade": grade,
            "_priority": str(priority),
        })

    # G1 -> G2 -> G3 -> 11Rメイン -> その他の順にソート
    grade_rank = {"G1": 0, "G2": 1, "G3": 2, "": 3}
    races.sort(key=lambda r: (grade_rank.get(r["grade"], 3), 0 if r["race_num"] == "11" else 1, r["race_id"]))
    return races


def _parse_float(text: str, default: float) -> float:
    m = re.search(r"\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else default


def _fetch_live_odds_map(race_id: str) -> Dict[int, Tuple[float, float, float]]:
    """
    netkeibaのオッズAPIから最新の単勝・複勝オッズを取得する。
    戻り値: {馬番: (単勝オッズ, 複勝下限, 複勝上限)}
    """
    odds_map: Dict[int, Tuple[float, float, float]] = {}
    try:
        api_url = f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type=1&action=init"
        r = requests.get(api_url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return odds_map
        data = r.json()
        odds_root = data.get("data", {}).get("odds", {})
        win_dict = odds_root.get("1", {})   # 単勝
        place_dict = odds_root.get("2", {}) # 複勝
        for k, v in win_dict.items():
            try:
                umaban = int(k)
                win_val = float(v[0]) if isinstance(v, list) and v else 0.0
                p_vals = place_dict.get(k, [])
                p_low = float(p_vals[0]) if isinstance(p_vals, list) and len(p_vals) >= 1 and p_vals[0] else round(win_val * 0.35, 1)
                p_high = float(p_vals[1]) if isinstance(p_vals, list) and len(p_vals) >= 2 and p_vals[1] else round(win_val * 0.48, 1)
                if win_val > 0:
                    odds_map[umaban] = (win_val, p_low, p_high)
            except (ValueError, TypeError):
                continue
    except Exception:
        pass
    return odds_map


def fetch_shutuba(race_id: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    指定race_idの出馬表（枠番・馬番・馬名・騎手・斤量・最新オッズ）とレース情報を自動取得する。
    """
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    resp = requests.get(url, headers=HEADERS, timeout=12)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "euc-jp"

    soup = BeautifulSoup(resp.text, "html.parser")

    race_name_el = soup.select_one(".RaceName")
    race_name = race_name_el.get_text(" ", strip=True) if race_name_el else f"レース {race_id}"

    race_data1 = soup.select_one(".RaceData01")
    course_text = race_data1.get_text(" ", strip=True) if race_data1 else ""
    venue = VENUE_MAP.get(race_id[4:6], "")
    course_info = f"{venue} {course_text}".strip()

    # 馬場状態の自動検出
    going = "良"
    for g in ("不良", "稍重", "重", "良"):
        if f"馬場:{g}" in course_text or f"馬場：{g}" in course_text:
            going = g
            break

    # コース傾向の簡易デフォルト推定
    bias_type = "内枠有利" if any(k in course_info for k in ("中山", "小倉", "福島", "中京")) else "フラット"

    live_odds = _fetch_live_odds_map(race_id)

    rows = []
    for idx, tr in enumerate(soup.select("tr.HorseList"), start=1):
        waku_el = tr.select_one("td[class*='Waku']")
        umaban_el = tr.select_one("td[class*='Umaban']")
        name_el = tr.select_one(".HorseName a") or tr.select_one(".HorseName")
        jockey_el = tr.select_one(".Jockey a") or tr.select_one(".Jockey")

        if not name_el:
            continue

        waku_txt = waku_el.get_text(strip=True) if waku_el else ""
        umaban_txt = umaban_el.get_text(strip=True) if umaban_el else ""
        waku = int(waku_txt) if waku_txt.isdigit() else ((idx - 1) // 2 + 1)
        umaban = int(umaban_txt) if umaban_txt.isdigit() else idx
        horse_name = name_el.get_text(strip=True)
        jockey = jockey_el.get_text(strip=True) if jockey_el else "未定"

        # 斤量取得（48.0〜65.0の数値セルを探す）
        weight = 57.0
        for td in tr.select("td.Txt_C"):
            t = td.get_text(strip=True)
            if re.fullmatch(r"\d{2}\.\d", t):
                val = float(t)
                if 48.0 <= val <= 65.0:
                    weight = val
                    break

        # オッズ取得（ライブAPI優先、なければHTML表記から取得）
        if umaban in live_odds:
            win_odds, p_low, p_high = live_odds[umaban]
        else:
            odds_el = tr.select_one("td.Popular span") or tr.select_one("td.Txt_R.Popular")
            win_odds = _parse_float(odds_el.get_text(strip=True), 15.0) if odds_el else 15.0
            p_low = round(max(1.1, win_odds * 0.34), 1)
            p_high = round(max(1.2, win_odds * 0.48), 1)

        rows.append({
            "馬番": umaban,
            "枠番": waku,
            "馬名": horse_name,
            "騎手": jockey,
            "斤量": weight,
            "単勝オッズ": win_odds,
            "複勝オッズ下限": p_low,
            "複勝オッズ上限": p_high,
            "調教評価": "B",
            "道悪適性": 3,
            "コース実績": 3,
            "近走評価": 3,
            "メモ": "",
        })

    df = pd.DataFrame(rows)
    meta = {
        "race_name": race_name,
        "course_info": course_info,
        "going": going,
        "bias_type": bias_type,
        "source_url": url,
    }
    return df, meta
