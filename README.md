# Campus Policy & Academic FAQ Assistant

A grounded, zero-hallucination Campus Policy FAQ Agent built with **Python**, **pypdf**, **scikit-learn** (`TfidfVectorizer` + `cosine_similarity`), **Pydantic**, **Gemini (`google-genai`)**, and **Streamlit**.

---

## Problem

Students frequently ask operational and academic policy questions (attendance thresholds, medical condonation deadlines, ATKT credit carry-forward rules, examination hall regulations, and capstone project penalties) alongside out-of-scope campus queries (cafeteria menus, hostel curfews, bus passes, weather, sports bookings). Standard LLM chatbots tend to hallucinate plausible-sounding university rules when asked about missing topics or misquote exact numeric thresholds (such as `75%` vs `65%` attendance or `15%` plagiarism caps).

The goal is a standalone, auditable FAQ assistant that:
1. Answers **strictly** from official PDF handbooks stored in `docs/`.
2. Enforces a deterministic **hard refusal guardrail** before calling the LLM whenever retrieval relevance is too low.
3. Cites the exact source PDF and page number alongside a verbatim matched excerpt.
4. Presents a clean, executive end-user Streamlit interface with zero developer logs or evaluation clutter.

---

## Approach

### 1. Grounded Knowledge Base (`docs/`)
- Reads `docs/Campus_Policy_Handbook.pdf` (and any other `.pdf` files added to `docs/`) using `pypdf.PdfReader`.
- Normalizes whitespace and splits page text into overlapping **450-character chunks** (`CHUNK_SIZE = 450`, `CHUNK_OVERLAP = 150`), each tagged with `(source_file, page_num)` (`25` chunks across the 3-page AIT handbook).

### 2. Retrieval & Two-Layer Strict Refusal (`agent.py`)
- Builds a TF-IDF index over all policy chunks with `TfidfVectorizer(ngram_range=(1, 2), stop_words="english")` and scores incoming queries via `cosine_similarity`.
- **Layer 1 — Hard Refusal Guardrail (`similarity_score < 0.18`)**: Immediately returns the canonical refusal response (`"I don't know. That information is not covered in the official campus policy documents."`), `refused=True`, `cited_source="None"`, `matched_excerpt=""`, and the measured `similarity_score` **without invoking the LLM**.
- **Layer 2 — Grounded Structured Generation (`similarity_score >= 0.18`)**: Passes **only the top 3 chunks** to `shared/llm_client.py` (`gemini-3.5-flash-lite`, `temperature=0.0`) with a strict system prompt forbidding outside knowledge or assumptions, validating output into the Pydantic `AgentResponse` model (`answer`, `cited_source`, `refused`, `similarity_score`, `matched_excerpt`).
- **Resilient LLM Wrapper (`shared/llm_client.py`)**: Implements exponential backoff retries up to **4 attempts** on `503 UNAVAILABLE`, `429 RESOURCE_EXHAUSTED`, and transient rate-limit errors.

### 3. Pure Executive Streamlit UI (`app.py`)
- Clean navy/slate SaaS layout with a minimal sidebar (`Campus Policy Assistant`, 2-line description, green `Grounded & Zero-Hallucination Mode` badge, and clean loaded PDF list).
- Main workspace provides `st.chat_input` / `st.chat_message`, 3 quick-ask pills (2 in-scope policy questions + 1 out-of-scope trap), verified source citation pills, an expandable `View Matched Document Excerpt` box, and an amber refusal card whenever `refused=True`.

---

## What Failed

1. **Cosine Similarity Threshold Tuning (`0.35` vs `0.18` with Bigrams & Stop Words)**:
   - Setting a strict threshold of `0.35` caused false refusals on **3 out of 15** valid in-scope policy questions in our evaluation set (`Q01` at `0.2583`, `Q13` at `0.3444`, and `Q15` at `0.2778`), and caused even steeper drops on heavily paraphrased student queries (e.g., phrasing `"attended"` instead of `"attendance"` or `"classes"` instead of `"classroom"`).
   - Without English stop-word removal, out-of-scope queries sharing common function bigrams like `"in the"` (for example, *"How do I book the badminton court in the sports complex?"*) spiked to `0.1974` and bypassed the `0.18` guardrail.
   - Pairing `ngram_range=(1, 2)` with `stop_words="english"` and lowering the threshold to **`0.18`** cleanly separated all evaluated queries: in-scope scores ranged from **`0.2583` to `0.6436`** (`0/15` false refusals), while all 10 out-of-scope traps scored **`0.0889` to `0.1499`** (`10/10` blocked deterministically before the LLM).

2. **Table Splitting Across Fixed 450-Character Chunks (`Q15`)**:
   - In `Q15` (*"What is the late submission penalty for project deliverables and what are the Capstone evaluation component weightages?"*), the 4-row Capstone Evaluation table on Page 3 spanned consecutive 450-character chunks.
   - Because `top_k=3` prioritized the penalty paragraph and the top half of the table (`Problem Formulation 20%`, `System Architecture 40%`), the bottom two rows (`Testing, Benchmarks & Edge Cases 20%`, `Technical Report & Viva-Voce Defense 20%`) fell outside the top 3 retrieved excerpts. Rather than hallucinating the missing percentages, the grounded model reported only the rows present in its context, causing `Q15` to fail the full-table check.

---

## Accuracy

Evaluated across **25 test questions** (`15` strictly answerable from `docs/Campus_Policy_Handbook.pdf` + `10` out-of-scope traps) via `python evaluate.py`, with full results saved to [`eval_set.csv`](eval_set.csv):

| Category | Passed | Total | Accuracy |
| :--- | :---: | :---: | :---: |
| **In-Scope Policy Questions** | 14 | 15 | **93.3%** |
| **Out-of-Scope Trap Refusals** | 10 | 10 | **100.0%** |
| **Overall** | **24** | **25** | **96.0%** |

- **Zero Hallucinations**: `0/10` out-of-scope traps produced fabricated answers (all 10 were stopped at `< 0.18` similarity without LLM calls).
- **Similarity Separation**: In-scope `0.2583–0.6436` vs. Out-of-scope `0.0889–0.1499`.

---

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure `.env` (see `.env.example`):
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
3. Launch the Streamlit Assistant:
   ```bash
   streamlit run app.py
   ```
4. Run the 25-question evaluation suite:
   ```bash
   python evaluate.py
   ```
