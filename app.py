"""Executive Streamlit UI for the Campus Policy & Academic FAQ Assistant."""

from __future__ import annotations

import html
import re
import streamlit as st

from agent import CampusFAQAgent, list_loaded_pdfs

st.set_page_config(
    page_title="Campus Policy & Academic FAQ Assistant",
    layout="wide",
)

QUICK_ASK_QUESTIONS = [
    "What is the minimum attendance required for exams?",
    "What is the plagiarism cap for capstone projects?",
    "What is today's cafeteria lunch menu?",
]


@st.cache_resource(show_spinner=False)
def load_agent() -> CampusFAQAgent:
    """Initialize and cache the TF-IDF policy index and LLM client."""
    return CampusFAQAgent()


def inject_styles() -> None:
    """Apply clean SaaS navy/slate executive styling."""
    st.markdown(
        """
        <style>
        /* App background & typography */
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        [data-testid="stSidebar"] {
            background-color: #0f172a;
            color: #e2e8f0;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        .sidebar-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #ffffff !important;
            letter-spacing: -0.01em;
            margin-bottom: 0.35rem;
        }
        .sidebar-desc {
            font-size: 0.9rem;
            line-height: 1.45;
            color: #cbd5e1 !important;
            margin-bottom: 1rem;
        }
        .grounded-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background-color: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #6ee7b7 !important;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.4rem 0.75rem;
            border-radius: 9999px;
            margin-bottom: 1.25rem;
        }
        .grounded-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #34d399;
            display: inline-block;
        }
        .sidebar-section-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8 !important;
            font-weight: 600;
            margin-top: 0.5rem;
            margin-bottom: 0.5rem;
        }
        .pdf-pill {
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-size: 0.84rem;
            color: #f1f5f9 !important;
            margin-bottom: 0.45rem;
            word-break: break-word;
        }
        .hero-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #ffffff;
            padding: 1.35rem 1.6rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.45rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: -0.015em;
        }
        .hero-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #cbd5e1;
        }
        .quick-label {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569;
            margin-bottom: 0.4rem;
        }
        /* Quick-ask buttons styled as executive pills */
        div[data-testid="stHorizontalBlock"] .stButton > button {
            border-radius: 9999px;
            border: 1px solid #cbd5e1;
            background-color: #ffffff;
            color: #1e293b;
            font-size: 0.84rem;
            font-weight: 500;
            padding: 0.45rem 0.95rem;
            width: 100%;
            transition: all 0.15s ease;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stHorizontalBlock"] .stButton > button:hover {
            border-color: #0f172a;
            background-color: #f1f5f9;
            color: #0f172a;
        }
        .citation-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background-color: #e2e8f0;
            color: #1e293b;
            border: 1px solid #cbd5e1;
            border-radius: 9999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.45rem;
            margin-bottom: 0.5rem;
        }
        .refusal-card {
            background-color: #fffbeb;
            border: 1px solid #f59e0b;
            border-left: 5px solid #d97706;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            color: #78350f;
            margin-top: 0.2rem;
            margin-bottom: 0.4rem;
        }
        .refusal-title {
            font-weight: 700;
            font-size: 0.9rem;
            color: #92400e;
            margin-bottom: 0.25rem;
        }
        .refusal-body {
            font-size: 0.95rem;
            line-height: 1.5;
            color: #78350f;
        }
        .excerpt-box {
            background-color: #f8fafc;
            border-left: 3px solid #334155;
            padding: 0.75rem 0.95rem;
            border-radius: 6px;
            font-size: 0.88rem;
            line-height: 1.55;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_display_filename(value: str) -> str:
    """Strip any leading AIT_ prefix from displayed PDF filenames and citation labels."""
    return re.sub(r"(?i)\bAIT_", "", value.strip())


def render_sidebar(loaded_pdfs: list[str]) -> None:
    """Render minimal executive sidebar with verified handbooks."""
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Campus Policy Assistant</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-desc">'
            "Answers academic, exam, and project policy questions strictly from verified handbooks."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="grounded-badge">'
            '<span class="grounded-dot"></span>Grounded &amp; Zero-Hallucination Mode'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-section-label">Verified Policy Documents</div>', unsafe_allow_html=True)
        if loaded_pdfs:
            for pdf_name in loaded_pdfs:
                safe_name = html.escape(format_display_filename(pdf_name))
                st.markdown(f'<div class="pdf-pill">📄 {safe_name}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="pdf-pill">No policy PDFs loaded</div>', unsafe_allow_html=True)


def render_assistant_message(msg: dict) -> None:
    """Render an assistant response with citation pill, excerpt expander, or amber refusal card."""
    refused = bool(msg.get("refused", False))
    answer = str(msg.get("answer", ""))
    cited_source = str(msg.get("cited_source", "None"))
    matched_excerpt = str(msg.get("matched_excerpt", ""))

    if refused:
        safe_answer = html.escape(answer)
        st.markdown(
            f"""
            <div class="refusal-card">
                <div class="refusal-title">Outside Verified Policy Scope</div>
                <div class="refusal-body">{safe_answer}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(answer)
    if cited_source and cited_source.lower() != "none":
        safe_source = html.escape(format_display_filename(cited_source))
        st.markdown(
            f'<div class="citation-pill">✓ Verified Source: {safe_source}</div>',
            unsafe_allow_html=True,
        )
    if matched_excerpt:
        with st.expander("View Matched Document Excerpt"):
            safe_excerpt = html.escape(matched_excerpt)
            st.markdown(f'<div class="excerpt-box">{safe_excerpt}</div>', unsafe_allow_html=True)


def main() -> None:
    inject_styles()
    loaded_pdfs = list_loaded_pdfs()
    render_sidebar(loaded_pdfs)

    agent = load_agent()

    st.markdown(
        """
        <div class="hero-header">
            <h1>Campus Policy &amp; Academic FAQ Assistant</h1>
            <p>Ask about attendance rules, ATKT credit progression, examinations, or capstone project policies.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown('<div class="quick-label">Quick Ask</div>', unsafe_allow_html=True)
    pill_cols = st.columns(3)
    selected_prompt: str | None = None
    for idx, q in enumerate(QUICK_ASK_QUESTIONS):
        with pill_cols[idx]:
            if st.button(q, key=f"quick_ask_{idx}"):
                selected_prompt = q

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_assistant_message(message)

    user_input = st.chat_input("Ask a question about official campus academic policies...")
    prompt = selected_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching verified policy handbooks..."):
                result = agent.answer_question(prompt)
            assistant_payload = {
                "role": "assistant",
                "answer": result.answer,
                "cited_source": result.cited_source,
                "refused": result.refused,
                "matched_excerpt": result.matched_excerpt,
            }
            render_assistant_message(assistant_payload)
        st.session_state.messages.append(assistant_payload)


if __name__ == "__main__":
    main()
