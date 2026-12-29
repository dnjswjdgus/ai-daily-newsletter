#!/usr/bin/env python3
"""Daily AI/ML/DL newsletter multi-agent pipeline (zero-cost GitHub Actions edition).

Pipeline:
  1. Load history.csv (issue number, deduplication, category rotation)
  2. Research Agent (gemini-helium + Google Search) -> Source QA Gate
  3. Translation Agent -> Translation QA Gate
  4. Commentary Writer Agent (Won Jeong-hyun column style) -> Fact/Readability/Style QA Gate
  5. Render approved mobile-responsive Wikipedia-style HTML
  6. Save archive/YYYY-MM/YYYY-MM-DD_NNN.html & append data/history.csv
  7. Send via Gmail SMTP SSL (free, app password)
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import json
import os
import re
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai

REPO_ROOT = Path(__file__).resolve().parent.parent
HISTORY_CSV = REPO_ROOT / "data" / "history.csv"
ARCHIVE_DIR = REPO_ROOT / "archive"
STYLE_GUIDE_PATH = REPO_ROOT / "scripts" / "style_guide.md"

KST = ZoneInfo("Asia/Seoul")
MODEL_NAME = "gemini-helium"
MAX_QA_RETRIES = 2

CATEGORIES = [
    "기계학습(ML) 이론·알고리즘",
    "딥러닝(DL) 아키텍처",
    "컴퓨터 비전(CV)",
    "멀티모달(이미지/영상/음성/음악)",
    "강화학습(RL)",
    "학습·추론 효율화/최적화",
    "AI 에이전트",
    "과학·바이오 AI",
    "오픈웨이트 모델",
    "안전성·평가 벤치마크",
    "프론티어 LLM",
]


def load_history() -> list[dict[str, str]]:
    if not HISTORY_CSV.exists():
        return []
    with HISTORY_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def next_issue_number(rows: list[dict[str, str]]) -> int:
    max_num = 0
    for row in rows:
        raw = row.get("이슈번호", "").replace("#", "").strip()
        if raw.isdigit():
            max_num = max(max_num, int(raw))
    return max_num + 1


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def call_gemini(
    client: genai.Client,
    prompt: str,
    *,
    use_search: bool = False,
    system_instruction: str | None = None,
) -> str:
    kwargs: dict = {
        "model": MODEL_NAME,
        "input": prompt,
    }
    if use_search:
        kwargs["tools"] = [{"type": "google_search"}]
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    interaction = client.interactions.create(**kwargs)
    if not interaction.output_text:
        raise RuntimeError("Empty response from Gemini API")
    return interaction.output_text.strip()


def research_and_qa(client: genai.Client, history: list[dict[str, str]], today_str: str) -> dict:
    recent_titles = [f"- {r.get('이슈번호')} [{r.get('분야')}] {r.get('제목')}" for r in history[-15:]]
    recent_categories = [r.get("분야", "") for r in history[-3:]]
    avoid_text = "\n".join(recent_titles) if recent_titles else "(없음)"
    preferred = [c for c in CATEGORIES if c not in recent_categories]

    feedback = ""
    for attempt in range(MAX_QA_RETRIES + 1):
        research_prompt = f"""오늘 날짜(KST): {today_str}

당신은 AI·머신러닝·딥러닝 데일리 뉴스레터의 **리서치 에이전트**입니다.
Google Search를 사용해 실제 1차 출처(공식 블로그, arXiv, Hugging Face, 신뢰 가능한 기술 매체)를 찾고, 오늘 다룰 **핵심 주제 1건**을 선정하세요.

### 선정 기준
- **24~72시간 제한 없음**: 최근 트렌드를 놓치지 않으면서도, 시간이 조금 지난 발표·논문이라도 산업·연구 흐름을 바꾸는 정말 중요한 내용을 우선 선정하세요.
- **AI 전반으로 폭넓게**: 아래 우선 순환 분야 중에서 고르세요 (최근 3호와 겹치는 분야는 가급적 피함):
  {", ".join(preferred)}
- **기존 발송 이력 (중복 절대 금지)**:
{avoid_text}

{f"### 이전 검수 반려 사유 (반드시 반영해 수정){chr(10)}{feedback}" if feedback else ""}

### 출력 형식 (반드시 순수 JSON만 출력)
{{
  "category": "선택한 분야명",
  "topic_title": "주제 원문/핵심 제목",
  "source_name": "1차 출처 매체/기관명",
  "source_url": "실제 확인된 URL",
  "published_date": "발행일 (YYYY-MM-DD 또는 확인된 표기)",
  "keywords": ["키워드1", "키워드2", "키워드3"],
  "key_facts": ["검증된 핵심 사실·수치 1", "사실 2", "사실 3", "사실 4"],
  "key_quote_en": "원문의 가장 중요한 짧은 영어 문장 1개 (없으면 빈 문자열)",
  "table_rows": [
    {{"label": "항목/모델명", "col1": "값1", "col2": "값2", "col3": "값3"}}
  ],
  "table_headers": ["대상", "지표1", "지표2", "비고"],
  "limitations": ["한계/주의할 점/변수 1", "한계 2"],
  "why_important": "오늘 이 주제를 읽어야 하는 이유 한두 문장"
}}"""

        raw_research = call_gemini(client, research_prompt, use_search=True)
        qa_prompt = f"""당신은 **검수 1 (출처·중복·중요도 QA)** 에이전트입니다.
아래 리서치 결과를 엄격히 점검하세요.

기존 발송 이력:
{avoid_text}

리서치 결과:
{raw_research}

점검 항목:
1. source_url이 실제 URL 형식이고 공신력 있는 1차 출처/분석 매체인가?
2. 기존 발송 이력과 중복되지 않는가?
3. key_facts에 구체적인 수치·비교 기준이 포함되어 있는가?
4. limitations(한계/변수)가 포함되어 있는가?
5. AI/ML/DL 트렌드를 이해하는 데 실질적으로 중요한 주제인가?

반드시 아래 JSON만 출력하세요:
{{"pass": true, "feedback": "통과 또는 구체적 수정 요청"}}"""

        qa_res = extract_json(call_gemini(client, qa_prompt))
        if qa_res.get("pass"):
            return extract_json(raw_research)
        feedback = qa_res.get("feedback", "출처와 수치를 보강하고 중복을 피하세요.")
        print(f"[QA1 retry {attempt + 1}] {feedback}")

    return extract_json(raw_research)


def translate_and_qa(client: genai.Client, research: dict) -> dict:
    feedback = ""
    raw_trans = ""
    for attempt in range(MAX_QA_RETRIES + 1):
        prompt = f"""당신은 AI/ML/DL 전문 **번역 에이전트**입니다.
아래 영문/원문 기반 리서치 팩트를 정확한 한국어로 번역·정리하세요.
전문 용어는 `한국어(영문 원어)` 원칙으로 표기하고, 숫자·단위·비교 대상을 절대 바꾸지 마세요.

원문 리서치 JSON:
{json.dumps(research, ensure_ascii=False, indent=2)}

{f"### 이전 검수 반려 사유{chr(10)}{feedback}" if feedback else ""}

반드시 아래 JSON만 출력하세요:
{{
  "facts_ko": ["정확히 번역된 핵심 사실 1", "..."],
  "quote_ko": "key_quote_en의 정확한 한국어 번역 (원문 없으면 빈 문자열)",
  "quote_en": "원문 그대로 유지",
  "limitations_ko": ["번역된 한계/변수 1", "..."],
  "terms": [
    {{"term": "용어명 (영문)", "desc": "비전공자도 이해할 수 있는 한두 문장 설명"}}
  ]
}}"""
        raw_trans = call_gemini(client, prompt)
        qa_prompt = f"""당신은 **검수 2 (번역·수치 1:1 대조 QA)** 에이전트입니다.
원문 데이터와 한국어 번역을 1:1로 비교해 숫자, 단위, 부호, 비교 대상(A vs B), 오역, 과장/축소, 어색한 번역투가 없는지 검수하세요.

원문:
{json.dumps(research, ensure_ascii=False, indent=2)}

번역:
{raw_trans}

반드시 아래 JSON만 출력하세요:
{{"pass": true, "feedback": "통과 또는 수정이 필요한 정확한 문장"}}"""
        qa_res = extract_json(call_gemini(client, qa_prompt))
        if qa_res.get("pass"):
            return extract_json(raw_trans)
        feedback = qa_res.get("feedback", "수치와 비교 대상을 원문과 1:1 대조해 수정하세요.")
        print(f"[QA2 retry {attempt + 1}] {feedback}")

    return extract_json(raw_trans)


def write_commentary_and_qa(
    client: genai.Client,
    research: dict,
    translated: dict,
    style_guide: str,
) -> dict:
    feedback = ""
    raw_article = ""
    for attempt in range(MAX_QA_RETRIES + 1):
        prompt = f"""당신은 야구공작소 원정현 칼럼니스트의 문체로 AI/ML/DL 트렌드를 쉽게 풀어쓰는 **해설 작성 에이전트**입니다.

### 반드시 준수할 문체 가이드
{style_guide}

### 검증된 리서치 팩트 & 번역
리서치:
{json.dumps(research, ensure_ascii=False, indent=2)}

번역:
{json.dumps(translated, ensure_ascii=False, indent=2)}

{f"### 이전 검수 반려 사유 (반드시 반영){chr(10)}{feedback}" if feedback else ""}

### 작성 지침
- 일반인도 따라올 수 있을 만큼 쉽게 설명하되, 핵심 기술 원리와 수치는 정확하게 담으세요.
- 과장된 감탄사, 이모지, AI 뉴스레터 특유의 호들갑 금지.
- 본문은 담백한 평어체(`~다.`, `~했다.`)로 통일하고 2~4문장 단위 짧은 문단으로 나누세요.
- 반드시 `다만 우려되는 부분도 있다` 성격의 한계·변수 섹션을 포함하세요.

### 출력 형식 (순수 JSON만 출력)
{{
  "title": "짧고 분석적인 한글 제목 (예: 단가는 두 배인데 왜 더 쌀까? — 12월 프론티어 모델 3파전)",
  "lead_paragraphs": ["도입부 문단 1 (무엇이 나왔는지/핵심 맥락)", "도입부 문단 2 (표면 지표)", "도입부 문단 3 (핵심 전환 한 줄)"],
  "infobox_title": "인포박스 상단 1줄 제목 (예: 핵심 요약 항목)",
  "infobox_rows": [
    {{"label": "분야", "value": "{research.get('category', '')}"}},
    {{"label": "주요 대상", "value": "간결한 요약"}},
    {{"label": "핵심 지표", "value": "핵심 수치"}},
    {{"label": "출처", "value": "{research.get('source_name', '')}"}},
    {{"label": "핵심 쟁점", "value": "한 줄 요약"}}
  ],
  "section1_heading": "핵심 원리·데이터 분석 소제목",
  "section1_paragraphs": ["문단 1", "문단 2", "문단 3"],
  "table_caption": "< 비교 표 캡션 >",
  "section2_heading": "다만 우려되는 부분도 있다",
  "section2_paragraphs": ["한계·변수 분석 문단 1", "문단 2"],
  "section3_heading": "전망",
  "section3_paragraphs": ["전망 및 실무/트렌드 시사점 문단 1", "마무리 문단 2"]
}}"""

        raw_article = call_gemini(client, prompt)
        qa_prompt = f"""당신은 **검수 3 (팩트·난이도·문체 QA)** 에이전트입니다.
아래 해설 기사를 번역된 팩트와 대조해 검수하세요.

팩트/번역:
{json.dumps(translated, ensure_ascii=False, indent=2)}

기사 초안:
{raw_article}

점검 항목:
1. 팩트/수치가 검증된 데이터와 모순되거나 지어낸 수치가 없는가?
2. 모든 본문이 담백한 평어체(`~다.`)로 일관되며, 과장된 감탄사/이모지가 없는가?
3. 비전공자가 읽기에 지나치게 불친절하거나 설명 없이 넘어간 개념이 없는가?
4. 한계·우려 섹션(`다만 우려되는 부분도 있다`)이 충실히 들어갔는가?

반드시 아래 JSON만 출력하세요:
{{"pass": true, "feedback": "통과 또는 구체적 수정 지시"}}"""

        qa_res = extract_json(call_gemini(client, qa_prompt))
        if qa_res.get("pass"):
            return extract_json(raw_article)
        feedback = qa_res.get("feedback", "평어체 일관성과 팩트 정확도를 점검해 다시 작성하세요.")
        print(f"[QA3 retry {attempt + 1}] {feedback}")

    return extract_json(raw_article)


def render_html(
    issue_num: int,
    date_str: str,
    research: dict,
    translated: dict,
    article: dict,
    archive_url: str,
) -> str:
    esc = html.escape
    issue_tag = f"#{issue_num:03d}"
    display_date = date_str.replace("-", ".")
    title = esc(article["title"])
    source_name = esc(research.get("source_name", "원문"))
    source_url = esc(research.get("source_url", "#"))
    pub_date = esc(research.get("published_date", ""))

    lead_html = "\n".join(
        f'                    <p style="margin:0 0 14px 0;">{esc(p)}</p>'
        for p in article.get("lead_paragraphs", [])
    )

    infobox_rows = article.get("infobox_rows", [])
    ib_html_parts = []
    for i, row in enumerate(infobox_rows):
        border = "border-bottom:1px solid #eaecf0;" if i < len(infobox_rows) - 1 else ""
        ib_html_parts.append(
            f'<tr valign="top">'
            f'<th align="left" width="84" style="padding:7px 6px 7px 10px; font-weight:bold; color:#202122; {border} white-space:nowrap;">{esc(str(row.get("label", "")))}</th>'
            f'<td style="padding:7px 10px 7px 6px; color:#202122; {border}">{esc(str(row.get("value", "")))}</td>'
            f'</tr>'
        )
    infobox_html = "\n                      ".join(ib_html_parts)

    sec1_html = "\n".join(
        f'              <p class="prose" style="margin:0 0 14px 0;">{esc(p)}</p>'
        for p in article.get("section1_paragraphs", [])
    )

    table_block = ""
    rows = research.get("table_rows") or []
    headers = research.get("table_headers") or []
    if rows and headers:
        caption = esc(article.get("table_caption") or "< 주요 지표 비교 >")
        th_cells = "".join(
            f'<th align="{"left" if idx == 0 else "right"}" style="border:1px solid #a2a9b1; font-weight:bold; color:#202122; white-space:nowrap;">{esc(str(h))}</th>'
            for idx, h in enumerate(headers[:4])
        )
        body_rows = []
        for r_idx, r in enumerate(rows[:8]):
            bg = "#ffffff" if r_idx % 2 == 0 else "#f8f9fa"
            vals = [r.get("label", ""), r.get("col1", ""), r.get("col2", ""), r.get("col3", "")]
            tds = "".join(
                f'<td align="{"left" if c_idx == 0 else "right"}" style="border:1px solid #a2a9b1; background-color:{bg}; white-space:nowrap;">{esc(str(v))}</td>'
                for c_idx, v in enumerate(vals[: len(headers[:4])])
            )
            body_rows.append(f"<tr>{tds}</tr>")
        table_block = f"""
              <div style="font-size:12.5px; color:#54595d; margin:14px 0 6px 0;">
                {caption}
              </div>
              <div style="width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; margin:0 0 14px 0;">
                <table role="presentation" width="100%" cellspacing="0" cellpadding="7" border="0" class="wiki-table" style="border-collapse:collapse; border:1px solid #a2a9b1; background-color:#f8f9fa; font-size:13px; min-width:420px;">
                  <thead>
                    <tr style="background-color:#eaecf0;">{th_cells}</tr>
                  </thead>
                  <tbody>
                    {"".join(body_rows)}
                  </tbody>
                </table>
              </div>"""

    sec2_html = "\n".join(
        f'              <p class="prose" style="margin:0 0 14px 0;">{esc(p)}</p>'
        for p in article.get("section2_paragraphs", [])
    )

    quote_block = ""
    quote_ko = (translated.get("quote_ko") or "").strip()
    quote_en = (translated.get("quote_en") or "").strip()
    if quote_ko:
        en_line = (
            f'<div style="margin-top:4px; font-size:12px; color:#54595d;">원문: “{esc(quote_en)}”</div>'
            if quote_en
            else ""
        )
        quote_block = f"""
              <blockquote style="margin:12px 0 16px 0; padding:8px 14px; border-left:2px solid #c8ccd1; color:#202122; font-size:14px; line-height:1.68;">
                “{esc(quote_ko)}”
                {en_line}
              </blockquote>"""

    sec3_html = "\n".join(
        f'              <p class="prose" style="margin:0 0 14px 0;">{esc(p)}</p>'
        for p in article.get("section3_paragraphs", [])
    )

    terms_html = "\n".join(
        f'                <li style="margin-bottom:5px;"><strong>{esc(str(t.get("term", "")))}</strong>: {esc(str(t.get("desc", "")))}</li>'
        for t in (translated.get("terms") or [])[:5]
    )

    archive_line = (
        f'저장본: <a href="{esc(archive_url)}" style="color:#3366cc; text-decoration:none;">{esc(date_str)}_{issue_num:03d}.html</a>'
        if archive_url
        else f"저장본: archive/{date_str[:7]}/{date_str}_{issue_num:03d}.html"
    )
    pub_suffix = f" ({pub_date})" if pub_date else ""

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} — AI Model Daily {issue_tag}</title>
  <style type="text/css">
    body, table, td, th, p, div, li {{
      -webkit-text-size-adjust: 100%;
      -ms-text-size-adjust: 100%;
    }}
    @media only screen and (max-width: 620px) {{
      .outer-pad {{
        padding: 0 !important;
        background-color: #ffffff !important;
      }}
      .sheet {{
        border: none !important;
      }}
      .sheet-pad {{
        padding: 20px 16px 24px 16px !important;
      }}
      .article-title {{
        font-size: 21px !important;
        line-height: 1.38 !important;
      }}
      .stack-col {{
        display: block !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        padding-right: 0 !important;
        padding-left: 0 !important;
      }}
      .infobox-wrap {{
        padding-top: 8px !important;
        padding-bottom: 6px !important;
      }}
      .prose {{
        font-size: 15px !important;
        line-height: 1.78 !important;
      }}
      .section-h2 {{
        font-size: 17px !important;
        margin-top: 26px !important;
      }}
      .wiki-table {{
        font-size: 12px !important;
      }}
      .wiki-table th,
      .wiki-table td {{
        padding: 7px 6px !important;
      }}
    }}
  </style>
</head>
<body style="margin:0; padding:0; background-color:#f8f9fa; font-family:-apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif; color:#202122; font-size:14.5px; line-height:1.72;">

  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" class="outer-pad" style="background-color:#f8f9fa; padding:24px 12px;">
    <tr>
      <td align="center">

        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" class="sheet" style="max-width:740px; background-color:#ffffff; border:1px solid #a2a9b1;">
          <tr>
            <td class="sheet-pad" style="padding:28px 32px 24px 32px;">

              <h1 class="article-title" style="margin:0; padding:0 0 6px 0; font-family:-apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif; font-size:24px; line-height:1.35; font-weight:700; color:#000000; border-bottom:1px solid #a2a9b1;">
                {title}
              </h1>
              <div style="margin:6px 0 20px 0; font-size:12px; color:#54595d;">
                {issue_tag} · {display_date}
              </div>

              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="border-collapse:collapse;">
                <tr valign="top">
                  <td class="stack-col prose" style="padding:0 24px 12px 0; font-size:14.5px; line-height:1.75; color:#202122; vertical-align:top;">
{lead_html}
                  </td>
                  <td width="252" class="stack-col infobox-wrap" style="width:252px; padding:0 0 14px 0; vertical-align:top;">
                    <div style="text-align:center; font-size:13px; font-weight:bold; color:#000000; margin-bottom:4px;">
                      핵심 요약
                    </div>
                    <table role="presentation" width="100%" cellspacing="0" cellpadding="6" border="0" style="border:1px solid #a2a9b1; background-color:#f8f9fa; font-size:12.5px; line-height:1.5; border-collapse:collapse;">
                      <tr>
                        <td colspan="2" align="center" style="border-bottom:1px solid #a2a9b1; background-color:#eaecf0; padding:8px; font-weight:bold; color:#000000;">
                          {esc(article.get("infobox_title", research.get("category", "핵심 요약")))}
                        </td>
                      </tr>
                      {infobox_html}
                    </table>
                  </td>
                </tr>
              </table>

              <h2 class="section-h2" style="margin:22px 0 12px 0; padding:0 0 4px 0; font-family:-apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif; font-size:18px; font-weight:700; color:#000000; border-bottom:1px solid #a2a9b1;">
                {esc(article.get("section1_heading", "핵심 분석"))}
              </h2>
{sec1_html}
{table_block}

              <h2 class="section-h2" style="margin:24px 0 12px 0; padding:0 0 4px 0; font-family:-apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif; font-size:18px; font-weight:700; color:#000000; border-bottom:1px solid #a2a9b1;">
                {esc(article.get("section2_heading", "다만 우려되는 부분도 있다"))}
              </h2>
{sec2_html}
{quote_block}

              <h2 class="section-h2" style="margin:24px 0 12px 0; padding:0 0 4px 0; font-family:-apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif; font-size:18px; font-weight:700; color:#000000; border-bottom:1px solid #a2a9b1;">
                {esc(article.get("section3_heading", "전망"))}
              </h2>
{sec3_html}

              <h2 id="glossary" class="section-h2" style="margin:24px 0 10px 0; padding:0 0 4px 0; font-family:-apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', 'Malgun Gothic', sans-serif; font-size:18px; font-weight:700; color:#000000; border-bottom:1px solid #a2a9b1;">
                용어 설명
              </h2>
              <ul style="margin:0 0 18px 0; padding-left:18px; font-size:14px; line-height:1.72;">
{terms_html}
              </ul>

              <div style="margin-top:24px; padding-top:12px; border-top:1px solid #a2a9b1; font-size:12px; line-height:1.65; color:#54595d;">
                <div style="margin-bottom:4px;">
                  [1] <a href="{source_url}" style="color:#3366cc; text-decoration:none;">{source_name}</a>{pub_suffix}
                </div>
                <div>
                  {archive_line}
                </div>
              </div>

            </td>
          </tr>
        </table>

      </td>
    </tr>
  </table>

</body>
</html>
"""


def send_gmail_smtp(subject: str, html_body: str, sender: str, password: str, recipient: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content("HTML을 지원하는 메일 클라이언트에서 확인해 주세요.")
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)


def append_history(row: dict[str, str]) -> None:
    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["날짜", "이슈번호", "분야", "제목", "핵심키워드", "출처", "원문URL", "파일경로", "상태"]
    exists = HISTORY_CSV.exists()
    with HISTORY_CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    dry_run = os.getenv("DRY_RUN", "false").lower() == "true"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gmail_user = os.getenv("GMAIL_USER", "").strip()
    gmail_app_password = os.getenv("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.getenv("RECIPIENT_EMAIL", "").strip() or gmail_user
    gh_repo = os.getenv("GITHUB_REPOSITORY", "dnjswjdgus/ai-daily-newsletter").strip()

    if not api_key:
        print("ERROR: GEMINI_API_KEY is missing.", file=sys.stderr)
        return 1
    if not dry_run and (not gmail_user or not gmail_app_password or not recipient):
        print("ERROR: GMAIL_USER / GMAIL_APP_PASSWORD / RECIPIENT_EMAIL must be set.", file=sys.stderr)
        return 1

    now_kst = dt.datetime.now(KST)
    date_str = now_kst.strftime("%Y-%m-%d")
    month_str = now_kst.strftime("%Y-%m")

    history = load_history()
    issue_num = next_issue_number(history)
    style_guide = STYLE_GUIDE_PATH.read_text(encoding="utf-8")

    client = genai.Client(api_key=api_key)

    print(f"[1/4] Research + QA for issue #{issue_num:03d} ({date_str})...")
    research = research_and_qa(client, history, date_str)
    print(f"      Selected: [{research.get('category')}] {research.get('topic_title')}")

    print("[2/4] Translation + QA...")
    translated = translate_and_qa(client, research)

    print("[3/4] Commentary (Won Jeong-hyun style) + QA...")
    article = write_commentary_and_qa(client, research, translated, style_guide)

    rel_path = f"archive/{month_str}/{date_str}_{issue_num:03d}.html"
    archive_url = f"https://github.com/{gh_repo}/blob/main/{rel_path}"
    html_body = render_html(issue_num, date_str, research, translated, article, archive_url)

    out_file = REPO_ROOT / rel_path
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(html_body, encoding="utf-8")
    print(f"      Saved HTML: {rel_path}")

    subject = f"[AI #{issue_num:03d}] {article['title']}"
    if dry_run:
        print(f"[4/4] DRY_RUN=true — skipping email send. Subject: {subject}")
        return 0

    print(f"[4/4] Sending email to {recipient}...")
    send_gmail_smtp(subject, html_body, gmail_user, gmail_app_password, recipient)

    append_history(
        {
            "날짜": date_str,
            "이슈번호": f"#{issue_num:03d}",
            "분야": research.get("category", ""),
            "제목": article.get("title", ""),
            "핵심키워드": ",".join(research.get("keywords", [])),
            "출처": research.get("source_name", ""),
            "원문URL": research.get("source_url", ""),
            "파일경로": rel_path,
            "상태": "발송완료",
        }
    )
    print(f"DONE: Sent {subject}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
