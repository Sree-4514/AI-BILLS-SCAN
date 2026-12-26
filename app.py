"""Streamlit web application for fair, multi-language resume ranking."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import streamlit as st

from evaluator import (
    DEFAULT_GEMINI_MODEL,
    REQUEST_TIMEOUT_SECONDS,
    SCORE_LIMITS,
    create_gemini_client,
    evaluate_resume,
    get_gemini_config,
)
from extractor import (
    extract_resume_text,
    get_available_ocr_languages,
    is_tesseract_available,
)
from i18n import LANGUAGES, ai_confidence_text, ai_label_text, t

MAX_RESUMES = 10

CATEGORY_KEYS: list[str] = list(SCORE_LIMITS.keys())

AI_BADGE_COLORS: dict[str, str] = {
    "Likely human": "green",
    "Mixed": "orange",
    "Likely AI-written": "red",
}

st.set_page_config(
    page_title="Resume Ranker",
    page_icon=":material/description:",
    layout="wide",
)


def _cat_label(lang: str, key: str) -> str:
    return t(lang, f"cat_{key}")


def _ai_badge_markdown(lang: str, canonical_label: str) -> str:
    color = AI_BADGE_COLORS.get(canonical_label, "gray")
    text = ai_label_text(lang, canonical_label)
    return f":{color}-badge[{text}]"


def _render_badges(items: list[str], color: str, empty_text: str) -> None:
    if not items:
        st.caption(empty_text)
        return
    # Escape brackets so Streamlit badge markdown renders cleanly.
    badges = " ".join(
        f":{color}-badge[{str(item).replace('[', '(').replace(']', ')')}]"
        for item in items
    )
    st.markdown(badges)


def _build_ranked_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort valid resumes descending by score. AI-content estimate NEVER affects rank."""
    valid = [r for r in results if not r.get("error")]
    failed = [r for r in results if r.get("error")]

    valid.sort(
        key=lambda r: (
            r["total_score"],
            r["scores"]["skills_and_keyword_match"]["score"],
            r["scores"]["projects"]["score"],
        ),
        reverse=True,
    )

    ranked: list[dict[str, Any]] = []
    for idx, item in enumerate(valid, start=1):
        entry = dict(item)
        entry["rank"] = idx
        ranked.append(entry)

    for item in failed:
        entry = dict(item)
        entry["rank"] = None
        ranked.append(entry)

    return ranked


def _short_label(name: str, limit: int = 24) -> str:
    return name if len(name) <= limit else f"{name[:limit - 1]}…"


def _build_comparison_chart_spec(
    ranked_valid: list[dict[str, Any]],
    lang: str,
    mode: str,
) -> dict[str, Any]:
    """Build an Apache ECharts option dict comparing all scored resumes."""
    names = [f"#{r['rank']} {_short_label(r['filename'], 20)}" for r in ranked_valid]

    if mode == "total":
        scores = [r["total_score"] for r in ranked_valid]
        return {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": "3%", "right": "4%", "bottom": "14%", "top": "10%", "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": names,
                "axisLabel": {"interval": 0, "rotate": 18 if len(names) > 4 else 0},
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 100,
                "name": t(lang, "chart_y_axis"),
            },
            "series": [
                {
                    "name": t(lang, "col_total"),
                    "type": "bar",
                    "barMaxWidth": 52,
                    "label": {"show": True, "position": "top", "formatter": "{c}/100"},
                    "data": [
                        {
                            "value": score,
                            "itemStyle": {"borderRadius": [6, 6, 0, 0]},
                        }
                        for score in scores
                    ],
                }
            ],
        }

    # Stacked category breakdown
    series = []
    for key in CATEGORY_KEYS:
        series.append(
            {
                "name": _cat_label(lang, key),
                "type": "bar",
                "stack": "total",
                "barMaxWidth": 52,
                "emphasis": {"focus": "series"},
                "data": [r["scores"][key]["score"] for r in ranked_valid],
            }
        )

    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0, "type": "scroll"},
        "grid": {"left": "3%", "right": "4%", "bottom": "14%", "top": "16%", "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": names,
            "axisLabel": {"interval": 0, "rotate": 18 if len(names) > 4 else 0},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "name": t(lang, "chart_y_axis"),
        },
        "series": series,
    }


def _build_display_dataframe(ranked: list[dict[str, Any]], lang: str) -> pd.DataFrame:
    """Create the ranked summary table shown on screen."""
    rows: list[dict[str, Any]] = []
    for r in ranked:
        if r.get("error"):
            rows.append(
                {
                    t(lang, "col_rank"): "—",
                    t(lang, "col_file"): r["filename"],
                    t(lang, "col_total"): None,
                    t(lang, "col_skills"): None,
                    t(lang, "col_projects"): None,
                    t(lang, "col_exp"): None,
                    t(lang, "col_sections"): None,
                    t(lang, "col_edu"): None,
                    t(lang, "col_clarity"): None,
                    t(lang, "col_matched_kw"): None,
                    t(lang, "col_missing_kw"): None,
                    t(lang, "col_ai_est"): "—",
                    t(lang, "col_extraction"): r.get("method", "Error"),
                    t(lang, "col_status"): f"{t(lang, 'status_failed')}: {r['error'][:55]}",
                }
            )
            continue

        s = r["scores"]
        ai = r.get("ai_assessment", {})
        ai_txt = ai_label_text(lang, ai.get("label", "")) if ai else "—"
        rows.append(
            {
                t(lang, "col_rank"): f"#{r['rank']}",
                t(lang, "col_file"): r["filename"],
                t(lang, "col_total"): r["total_score"],
                t(lang, "col_skills"): s["skills_and_keyword_match"]["score"],
                t(lang, "col_projects"): s["projects"]["score"],
                t(lang, "col_exp"): s["experience_or_internships"]["score"],
                t(lang, "col_sections"): s["section_completeness"]["score"],
                t(lang, "col_edu"): s["certificates_and_education"]["score"],
                t(lang, "col_clarity"): s["clarity_and_length"]["score"],
                t(lang, "col_matched_kw"): len(r["matched_keywords"]),
                t(lang, "col_missing_kw"): len(r["missing_keywords"]),
                t(lang, "col_ai_est"): ai_txt,
                t(lang, "col_extraction"): r["method"],
                t(lang, "col_status"): t(lang, "status_best") if r["rank"] == 1 else t(lang, "status_scored"),
            }
        )
    return pd.DataFrame(rows)


def _build_export_dataframe(ranked: list[dict[str, Any]]) -> pd.DataFrame:
    """Create the flat English-header DataFrame used for CSV export."""
    rows: list[dict[str, Any]] = []
    for r in ranked:
        if r.get("error"):
            rows.append(
                {
                    "Rank": "",
                    "File Name": r["filename"],
                    "Status": "Failed",
                    "Total Score (/100)": "",
                    **{f"{_cat_label('en', k)} (/{SCORE_LIMITS[k]})": "" for k in CATEGORY_KEYS},
                    **{f"{_cat_label('en', k)} Reason": "" for k in CATEGORY_KEYS},
                    "Matched Keywords": "",
                    "Missing Keywords": "",
                    "Present Sections": "",
                    "Missing Sections": "",
                    "Extras Found": "",
                    "AI Estimate (Does Not Affect Score)": "",
                    "AI Confidence (Estimate Only)": "",
                    "AI Estimate Reasons": "",
                    "Overall Summary": "",
                    "Bias Check Note": "",
                    "Extraction Method": r.get("method", ""),
                    "Word Count": r.get("word_count", 0),
                    "Error": r["error"],
                }
            )
            continue

        ai = r.get("ai_assessment", {})
        row: dict[str, Any] = {
            "Rank": r["rank"],
            "File Name": r["filename"],
            "Status": "Scored",
            "Total Score (/100)": r["total_score"],
        }
        for key in CATEGORY_KEYS:
            row[f"{_cat_label('en', key)} (/{SCORE_LIMITS[key]})"] = r["scores"][key]["score"]
        for key in CATEGORY_KEYS:
            row[f"{_cat_label('en', key)} Reason"] = r["scores"][key]["reason"]

        row.update(
            {
                "Matched Keywords": ", ".join(r["matched_keywords"]),
                "Missing Keywords": ", ".join(r["missing_keywords"]),
                "Present Sections": ", ".join(r["sections_present"]),
                "Missing Sections": ", ".join(r["sections_missing"]),
                "Extras Found": ", ".join(r["extras_found"]),
                "AI Estimate (Does Not Affect Score)": ai.get("label", ""),
                "AI Confidence (Estimate Only)": ai.get("confidence", ""),
                "AI Estimate Reasons": " | ".join(ai.get("reasons", [])),
                "Overall Summary": r["overall_summary"],
                "Bias Check Note": r["bias_check_note"],
                "Extraction Method": r["method"],
                "Word Count": r["word_count"],
                "Error": "",
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Session state initialization & language selector
# ---------------------------------------------------------------------------
if "ui_lang" not in st.session_state:
    st.session_state["ui_lang"] = "en"

# Configuration read safely (API key value is never displayed or printed)
api_key, gemini_model, key_source = get_gemini_config()
tesseract_ok, tesseract_path = is_tesseract_available()
available_ocr_langs = get_available_ocr_languages()

# Header row with global language switcher
head_col, lang_col = st.columns([3, 1.4], vertical_alignment="bottom")
with lang_col:
    selected_lang = st.segmented_control(
        "Language / மொழி / भाषा",
        options=list(LANGUAGES.keys()),
        format_func=lambda code: LANGUAGES[code]["native_label"],
        key="ui_lang",
        width="stretch",
    )
lang = selected_lang if selected_lang in LANGUAGES else "en"

with head_col:
    st.title(f":material/description: {t(lang, 'app_title')}")
    st.caption(t(lang, "app_subtitle"))


# ---------------------------------------------------------------------------
# Sidebar: config status, OCR mode, rubric, fairness note
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header(f":material/settings: {t(lang, 'sidebar_config')}")

    if api_key:
        st.success(t(lang, "api_key_loaded", source=key_source))
    else:
        st.error(t(lang, "api_key_missing"))

    st.info(
        f"**{t(lang, 'model_label')}:** `{gemini_model}`\n\n"
        f"Default: `{DEFAULT_GEMINI_MODEL}` · Timeout: `{int(REQUEST_TIMEOUT_SECONDS)}s`"
    )

    if tesseract_ok:
        langs_display = ", ".join(available_ocr_langs) if available_ocr_langs else "eng"
        st.success(
            f"**{t(lang, 'ocr_ready')}**\n\n"
            f"{t(lang, 'ocr_langs_available')}: `{langs_display}`"
        )
    else:
        st.warning(t(lang, "ocr_missing"))

    ocr_options = {
        "eng+tam+hin": t(lang, "ocr_lang_auto"),
        "eng": t(lang, "ocr_lang_eng"),
        "tam+eng": t(lang, "ocr_lang_tam"),
        "hin+eng": t(lang, "ocr_lang_hin"),
    }
    selected_ocr_lang = st.selectbox(
        t(lang, "ocr_lang_selector"),
        options=list(ocr_options.keys()),
        format_func=lambda code: ocr_options[code],
        index=0,
        key="ocr_lang_choice",
    )

    call_delay = st.number_input(
        t(lang, "pause_label"),
        min_value=0.0,
        max_value=30.0,
        value=1.0,
        step=0.5,
        help=t(lang, "pause_help"),
    )

    st.divider()
    st.subheader(f":material/checklist: {t(lang, 'rubric_title')}")
    rubric_df = pd.DataFrame(
        [
            {
                t(lang, "rubric_col_cat"): _cat_label(lang, key),
                t(lang, "rubric_col_max"): SCORE_LIMITS[key],
            }
            for key in CATEGORY_KEYS
        ]
    )
    st.dataframe(rubric_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader(f":material/verified_user: {t(lang, 'fairness_title')}")
    st.caption(t(lang, "fairness_body"))


# ---------------------------------------------------------------------------
# Input section
# ---------------------------------------------------------------------------
with st.container(border=True):
    col_role, col_info = st.columns([2.6, 1], vertical_alignment="bottom")
    with col_role:
        job_role = st.text_input(
            t(lang, "job_role_label"),
            placeholder=t(lang, "job_role_placeholder"),
            key="job_role_input",
        )
    with col_info:
        st.metric(
            t(lang, "max_batch_label"),
            f"{MAX_RESUMES}",
            help=t(lang, "max_batch_help"),
        )

    job_description = st.text_area(
        t(lang, "job_desc_label"),
        height=170,
        placeholder=t(lang, "job_desc_placeholder"),
        key="job_desc_input",
    )

    uploaded_files = st.file_uploader(
        t(lang, "uploader_label"),
        type=["pdf", "docx", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="resume_uploader",
    )

    if uploaded_files:
        count = len(uploaded_files)
        if count > MAX_RESUMES:
            st.error(
                t(
                    lang,
                    "too_many_files",
                    count=count,
                    extra=count - MAX_RESUMES,
                    max=MAX_RESUMES,
                )
            )
        else:
            st.caption(t(lang, "files_selected", count=count, max=MAX_RESUMES))

    with st.container(horizontal=True):
        run_clicked = st.button(
            t(lang, "rank_button"),
            type="primary",
            icon=":material/rocket_launch:",
        )
        clear_clicked = bool(
            st.session_state.get("ranking_results")
            and st.button(
                t(lang, "clear_button"),
                icon=":material/delete_sweep:",
            )
        )

if clear_clicked:
    st.session_state.pop("ranking_results", None)
    st.session_state.pop("ranking_meta", None)
    st.rerun()


# ---------------------------------------------------------------------------
# Processing pipeline
# ---------------------------------------------------------------------------
if run_clicked:
    validation_errors: list[str] = []
    if not api_key:
        validation_errors.append(t(lang, "err_missing_key"))
    if not job_role.strip():
        validation_errors.append(t(lang, "err_missing_role"))
    if not job_description.strip():
        validation_errors.append(t(lang, "err_missing_jd"))
    if not uploaded_files:
        validation_errors.append(t(lang, "err_no_files"))
    elif len(uploaded_files) > MAX_RESUMES:
        validation_errors.append(t(lang, "err_max_files", max=MAX_RESUMES))

    if validation_errors:
        for err in validation_errors:
            st.error(err)
    else:
        client = create_gemini_client(api_key)
        progress_bar = st.progress(0.0)
        status_box = st.empty()
        raw_results: list[dict[str, Any]] = []
        total_files = len(uploaded_files)

        try:
            for idx, uploaded in enumerate(uploaded_files):
                step_prefix = f"[{idx + 1}/{total_files}] **{uploaded.name}** — "
                status_box.info(f"{step_prefix}{t(lang, 'status_extracting')}")

                extraction = extract_resume_text(
                    uploaded.name,
                    uploaded.getvalue(),
                    ocr_lang=selected_ocr_lang,
                )
                if extraction.error or not extraction.text:
                    raw_results.append(
                        {
                            "filename": uploaded.name,
                            "method": extraction.method,
                            "word_count": extraction.word_count,
                            "page_count": extraction.page_count,
                            "ocr_pages": extraction.ocr_pages,
                            "warning": extraction.warning,
                            "extracted_text": extraction.text,
                            "error": extraction.error or "No readable text found.",
                        }
                    )
                    progress_bar.progress((idx + 1) / total_files)
                    continue

                def _on_status(msg: str, _prefix: str = step_prefix) -> None:
                    status_box.warning(f"{_prefix}{msg}")

                status_box.info(
                    f"{step_prefix}{t(lang, 'status_evaluating', model=gemini_model)}"
                )
                try:
                    evaluation = evaluate_resume(
                        client=client,
                        model=gemini_model,
                        job_role=job_role,
                        job_description=job_description,
                        resume_text=extraction.text,
                        word_count=extraction.word_count,
                        feedback_language=lang,
                        api_key_for_redaction=api_key,
                        status_callback=_on_status,
                    )
                    raw_results.append(
                        {
                            "filename": uploaded.name,
                            "method": extraction.method,
                            "word_count": extraction.word_count,
                            "page_count": extraction.page_count,
                            "ocr_pages": extraction.ocr_pages,
                            "warning": extraction.warning,
                            "extracted_text": extraction.text,
                            "error": None,
                            **evaluation,
                        }
                    )
                except Exception as exc:
                    raw_results.append(
                        {
                            "filename": uploaded.name,
                            "method": extraction.method,
                            "word_count": extraction.word_count,
                            "page_count": extraction.page_count,
                            "ocr_pages": extraction.ocr_pages,
                            "warning": extraction.warning,
                            "extracted_text": extraction.text,
                            "error": str(exc),
                        }
                    )

                progress_bar.progress((idx + 1) / total_files)
                if idx < total_files - 1 and call_delay > 0:
                    time.sleep(float(call_delay))
        finally:
            try:
                client.close()
            except Exception:
                pass

        ranked = _build_ranked_results(raw_results)
        st.session_state["ranking_results"] = ranked
        st.session_state["ranking_meta"] = {
            "job_role": job_role.strip(),
            "model": gemini_model,
            "feedback_lang": lang,
        }

        if any(r.get("error") for r in ranked) and any(not r.get("error") for r in ranked):
            status_box.warning(t(lang, "status_partial_err"))
        elif not any(not r.get("error") for r in ranked):
            status_box.error(t(lang, "status_none_scored"))
        else:
            status_box.success(t(lang, "status_done"))


# ---------------------------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------------------------
ranked_results: list[dict[str, Any]] | None = st.session_state.get("ranking_results")
if ranked_results:
    meta = st.session_state.get("ranking_meta", {})
    valid_results = [r for r in ranked_results if not r.get("error")]
    failed_results = [r for r in ranked_results if r.get("error")]

    st.divider()
    st.subheader(f":material/analytics: {t(lang, 'results_heading', role=meta.get('job_role', ''))}")

    # KPI Score Cards Row
    kpi_cols = st.columns(4)
    best_score_val = f"{valid_results[0]['total_score']}/100" if valid_results else "—"
    avg_score_val = (
        f"{sum(r['total_score'] for r in valid_results) / len(valid_results):.1f}/100"
        if valid_results
        else "—"
    )
    kpis = [
        (t(lang, "kpi_scored"), str(len(valid_results))),
        (t(lang, "kpi_best"), best_score_val),
        (t(lang, "kpi_average"), avg_score_val),
        (t(lang, "kpi_failed"), str(len(failed_results))),
    ]
    for col, (label, value) in zip(kpi_cols, kpis):
        with col:
            with st.container(border=True):
                st.metric(label, value)

    # Best candidate highlighted card
    if valid_results:
        best = valid_results[0]
        best_ai = best.get("ai_assessment", {})
        with st.container(border=True):
            top_left, top_right = st.columns([3, 1], vertical_alignment="center")
            with top_left:
                st.markdown(f":green-badge[{t(lang, 'best_badge')}]")
                st.markdown(f"## {best['filename']}")
                st.markdown(best["overall_summary"])
                st.caption(
                    f"**{t(lang, 'top_keywords')}:** "
                    + (", ".join(best["matched_keywords"][:8]) or t(lang, "none_listed"))
                )
            with top_right:
                st.metric(
                    t(lang, "kpi_best"),
                    f"{best['total_score']}/100",
                )
                st.progress(best["total_score"] / 100.0)
                if best_ai:
                    st.markdown(_ai_badge_markdown(lang, best_ai["label"]))
                    st.caption(t(lang, "ai_detector_heading"))

        # Comparison Bar Chart (Apache ECharts)
        st.markdown(f"### :material/bar_chart: {t(lang, 'chart_heading')}")
        with st.container(border=True):
            chart_mode = st.segmented_control(
                t(lang, "chart_mode_label"),
                options=["total", "breakdown"],
                format_func=lambda m: (
                    t(lang, "chart_mode_total") if m == "total" else t(lang, "chart_mode_breakdown")
                ),
                default="total",
                key="comparison_chart_mode",
            )
            mode_val = chart_mode or "total"
            chart_spec = _build_comparison_chart_spec(valid_results, lang, mode_val)
            st.echarts_chart(
                chart_spec,
                height=360,
                alt=(
                    t(lang, "chart_alt_total")
                    if mode_val == "total"
                    else t(lang, "chart_alt_breakdown")
                ),
            )
    else:
        st.error(t(lang, "status_none_scored"))

    # Ranked Summary Table
    st.markdown(f"### :material/table_chart: {t(lang, 'table_heading')}")
    display_df = _build_display_dataframe(ranked_results, lang)
    total_col = t(lang, "col_total")
    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
        alt=t(lang, "table_alt"),
        column_config={
            total_col: st.column_config.ProgressColumn(
                total_col,
                min_value=0,
                max_value=100,
                format="%d",
            ),
        },
    )

    # CSV Download
    export_df = _build_export_dataframe(ranked_results)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    safe_role = "".join(
        c if c.isalnum() else "_" for c in meta.get("job_role", "resumes")
    ).strip("_")
    st.download_button(
        label=t(lang, "download_csv"),
        data=csv_bytes,
        file_name=f"resume_rankings_{safe_role or 'results'}.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )

    # Detailed per-resume breakdown
    st.markdown(f"### :material/fact_check: {t(lang, 'details_heading')}")
    for r in ranked_results:
        if r.get("error"):
            with st.expander(
                f":material/error: {r['filename']} — {t(lang, 'failed_label')}",
                expanded=True,
            ):
                st.error(r["error"])
                st.caption(f"{t(lang, 'col_extraction')}: `{r.get('method', 'Error')}`")
            continue

        rank_text = t(lang, "rank_prefix", rank=r["rank"])
        icon_prefix = ":material/workspace_premium: " if r["rank"] == 1 else ""
        expander_title = f"{icon_prefix}{rank_text} — {r['filename']} ({r['total_score']}/100)"
        with st.expander(expander_title, expanded=(r["rank"] == 1)):
            st.markdown(f"**{t(lang, 'overall_summary')}:** {r['overall_summary']}")
            st.caption(
                t(
                    lang,
                    "meta_line",
                    method=r["method"],
                    pages=r["page_count"],
                    ocr=r["ocr_pages"],
                    words=r["word_count"],
                )
            )
            if r.get("warning"):
                st.warning(r["warning"])

            # Score cards & progress bars (2 columns)
            st.markdown(f"#### :material/speed: {t(lang, 'breakdown_heading')}")
            score_col1, score_col2 = st.columns(2)
            for idx, key in enumerate(CATEGORY_KEYS):
                info = r["scores"][key]
                max_pts = info["max"]
                target_col = score_col1 if idx % 2 == 0 else score_col2
                with target_col:
                    with st.container(border=True):
                        c_title, c_val = st.columns([3, 1], vertical_alignment="center")
                        with c_title:
                            st.markdown(f"**{_cat_label(lang, key)}**")
                        with c_val:
                            st.markdown(f"**`{info['score']} / {max_pts}`**")
                        st.progress(info["score"] / max_pts if max_pts else 0.0)
                        st.caption(info["reason"])

            # Keywords
            kw_col1, kw_col2 = st.columns(2)
            with kw_col1:
                with st.container(border=True):
                    st.markdown(f"**{t(lang, 'matched_kw_heading')}**")
                    _render_badges(r["matched_keywords"], "green", t(lang, "no_matched_kw"))
            with kw_col2:
                with st.container(border=True):
                    st.markdown(f"**{t(lang, 'missing_kw_heading')}**")
                    _render_badges(r["missing_keywords"], "red", t(lang, "no_missing_kw"))

            # Sections
            sec_col1, sec_col2, sec_col3 = st.columns(3)
            with sec_col1:
                with st.container(border=True):
                    st.markdown(f"**{t(lang, 'present_sec_heading')}**")
                    _render_badges(r["sections_present"], "green", t(lang, "none_detected"))
            with sec_col2:
                with st.container(border=True):
                    st.markdown(f"**{t(lang, 'missing_sec_heading')}**")
                    _render_badges(
                        r["sections_missing"], "red", t(lang, "all_sections_present")
                    )
            with sec_col3:
                with st.container(border=True):
                    st.markdown(f"**{t(lang, 'extras_heading')}**")
                    _render_badges(r["extras_found"], "blue", t(lang, "no_extras"))

            # AI-content detector (estimate only — does NOT affect score or rank)
            ai = r.get("ai_assessment")
            if ai:
                with st.container(border=True):
                    st.markdown(f"#### :material/psychology: {t(lang, 'ai_detector_heading')}")
                    st.markdown(
                        f"{_ai_badge_markdown(lang, ai['label'])} &nbsp; "
                        f":gray-badge[{t(lang, 'ai_confidence', level=ai_confidence_text(lang, ai['confidence']))}]"
                    )
                    st.caption(t(lang, "ai_detector_disclaimer"))
                    if ai.get("reasons"):
                        st.markdown(f"**{t(lang, 'ai_reasons_label')}:**")
                        for reason in ai["reasons"]:
                            st.markdown(f"- {reason}")

            if r.get("bias_check_note"):
                st.info(r["bias_check_note"], title=t(lang, "fairness_check_title"))

            with st.expander(t(lang, "preview_text_label"), expanded=False):
                st.text_area(
                    f"{t(lang, 'preview_text_label')} — {r['filename']}",
                    value=r.get("extracted_text", ""),
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"preview_{r['filename']}_{r['rank']}",
                )
