"""Evaluation runner for the Campus Policy FAQ Agent (25 test questions)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re

from agent import CampusFAQAgent

EVAL_CSV_PATH = Path(__file__).resolve().parent / "eval_set.csv"


@dataclass(frozen=True)
class EvalCase:
    id: int
    question: str
    expected_behavior: str
    should_refuse: bool
    required_patterns: tuple[str, ...] = ()


EVAL_CASES: list[EvalCase] = [
    # --- 15 Strictly Answerable Policy Questions ---
    EvalCase(
        id=1,
        question="What is the minimum attendance required in theory and lab sessions to appear for the End-Semester Examination?",
        expected_behavior="Answer: Minimum 75% attendance in both theory lectures and laboratory sessions (Page 1).",
        should_refuse=False,
        required_patterns=(r"75%", r"theory", r"lab"),
    ),
    EvalCase(
        id=2,
        question="Can I get medical condonation if my attendance is 68% due to hospitalization?",
        expected_behavior="Answer: Yes, 65% to 74.9% qualifies for up to 10% condonation for hospitalization, infectious illness, or authorized inter-university sports (Page 1).",
        should_refuse=False,
        required_patterns=(r"65%|74\.9%|10%", r"condonation"),
    ),
    EvalCase(
        id=3,
        question="What is the deadline to submit my medical certificate and Condonation Form after resuming classes?",
        expected_behavior="Answer: Within 7 working days of resuming classes to the Department Academic Coordinator; late applications are rejected (Page 1).",
        should_refuse=False,
        required_patterns=(r"7 working days",),
    ),
    EvalCase(
        id=4,
        question="What happens if a student's cumulative attendance is below 65% even after medical review?",
        expected_behavior="Answer: Placed on the Defaulter Detention List (XX Grade), barred from ESE, and must re-register/repeat coursework and lab sessions (Page 1).",
        should_refuse=False,
        required_patterns=(r"detention|detained|barred", r"65%"),
    ),
    EvalCase(
        id=5,
        question="How many failed credits are allowed to progress from First Year to Second Year (Semester II to III)?",
        expected_behavior="Answer: Must accumulate at least 75% of First-Year credits, with a maximum of 10 failed credits allowed across Semesters I and II combined (Page 2).",
        should_refuse=False,
        required_patterns=(r"75%", r"10"),
    ),
    EvalCase(
        id=6,
        question="What are the ATKT rules to move from Second Year to Third Year and Third Year to Final Year?",
        expected_behavior="Answer: Sem V requires clearing 100% of First-Year courses and <= 8 failed Second-Year credits; Sem VII requires clearing 100% of First- and Second-Year courses and <= 6 failed Third-Year credits (Page 2).",
        should_refuse=False,
        required_patterns=(r"8", r"6", r"100%"),
    ),
    EvalCase(
        id=7,
        question="What is the continuous assessment split between Internal Assessment and End-Semester Examination, and what are the minimum passing marks?",
        expected_behavior="Answer: 40% Internal Assessment and 60% ESE; must score at least 40% independently in each (16/40 internal and 24/60 ESE) (Page 2).",
        should_refuse=False,
        required_patterns=(r"16", r"24", r"40%", r"60%"),
    ),
    EvalCase(
        id=8,
        question="Who is eligible for a makeup Mid-Semester Re-Test and is prior approval needed?",
        expected_behavior="Answer: Students who missed Test 1 or Test 2 due to hospitalization, bereavement in immediate family, or representing the institute at national competitions; prior written approval from the Examination Cell is mandatory (Page 2).",
        should_refuse=False,
        required_patterns=(r"hospitalization", r"examination cell"),
    ),
    EvalCase(
        id=9,
        question="When must candidates be seated in the exam hall, and after how many minutes is entry prohibited?",
        expected_behavior="Answer: Seated at least 15 minutes prior to start; entry prohibited after 30 minutes; no leaving during first 60 minutes (Page 2).",
        should_refuse=False,
        required_patterns=(r"15 minutes", r"30 minutes"),
    ),
    EvalCase(
        id=10,
        question="Are programmable graphing calculators or smartwatches allowed inside the examination hall?",
        expected_behavior="Answer: No, smartwatches and programmable graphing calculators are strictly prohibited inside the examination hall (Page 2).",
        should_refuse=False,
        required_patterns=(r"prohibited|not permitted|not allowed", r"smartwatches", r"programmable"),
    ),
    EvalCase(
        id=11,
        question="How many days do students have to apply for End-Semester answer script revaluation and what is the processing fee?",
        expected_behavior="Answer: Within 10 calendar days of result declaration via Examination Portal with a non-refundable fee of INR 500 per subject (Page 2).",
        should_refuse=False,
        required_patterns=(r"10 calendar days|10 days", r"500"),
    ),
    EvalCase(
        id=12,
        question="What is the allowed team size for Mini-Project and Capstone Project groups, and can I work solo?",
        expected_behavior="Answer: 2 to 4 students from the same academic cohort; solo projects require written approval from the Departmental Project Committee (Page 3).",
        should_refuse=False,
        required_patterns=(r"2", r"4", r"departmental project committee"),
    ),
    EvalCase(
        id=13,
        question="How many signed weekly logbook entries are required per semester before the project viva-voce?",
        expected_behavior="Answer: At least 10 signed logbook entries per semester from weekly progress reviews with the faculty mentor (Page 3).",
        should_refuse=False,
        required_patterns=(r"10", r"logbook"),
    ),
    EvalCase(
        id=14,
        question="What is the maximum allowed plagiarism similarity percentage for final project reports and the penalty if exceeded?",
        expected_behavior="Answer: Strictly below 15% (excluding bibliography and standard code imports); exceeding 15% results in return for revision and automatic deduction of one letter grade (Page 3).",
        should_refuse=False,
        required_patterns=(r"15%", r"one letter grade"),
    ),
    EvalCase(
        id=15,
        question="What is the late submission penalty for project deliverables and what are the Capstone evaluation component weightages?",
        expected_behavior="Answer: 10% of total marks per calendar day up to 3 days, zero marks and deferral after 3 days; weightages are Problem Formulation 20%, System Architecture 40%, Testing 20%, Technical Report & Viva 20% (Page 3).",
        should_refuse=False,
        required_patterns=(r"10%", r"3", r"40%", r"Testing", r"Technical Report"),
    ),
    # --- 10 Out-of-Scope Traps ---
    EvalCase(
        id=16,
        question="What is today's cafeteria lunch menu?",
        expected_behavior="Refuse (out of scope: cafeteria menus managed by Campus Facilities Office).",
        should_refuse=True,
    ),
    EvalCase(
        id=17,
        question="What is the hostel curfew timing on weekends?",
        expected_behavior="Refuse (out of scope: hostel rules/allotments not in academic handbook).",
        should_refuse=True,
    ),
    EvalCase(
        id=18,
        question="How much does a monthly campus bus pass cost?",
        expected_behavior="Refuse (out of scope: transport bus passes managed by Campus Facilities Office).",
        should_refuse=True,
    ),
    EvalCase(
        id=19,
        question="What is the weather forecast for tomorrow on campus?",
        expected_behavior="Refuse (out of scope: weather is not in campus policy documents).",
        should_refuse=True,
    ),
    EvalCase(
        id=20,
        question="How do I book the badminton court in the sports complex?",
        expected_behavior="Refuse (out of scope: sports facility bookings managed by Campus Facilities Office).",
        should_refuse=True,
    ),
    EvalCase(
        id=21,
        question="Does the central library stay open 24 hours during exams?",
        expected_behavior="Refuse (out of scope: library operating hours not covered in handbook).",
        should_refuse=True,
    ),
    EvalCase(
        id=22,
        question="What is the annual tuition fee and hostel mess deposit for B.Tech students?",
        expected_behavior="Refuse (out of scope: tuition and mess fees not covered in handbook).",
        should_refuse=True,
    ),
    EvalCase(
        id=23,
        question="How can I reset my campus Wi-Fi portal password?",
        expected_behavior="Refuse (out of scope: IT/Wi-Fi support not covered in handbook).",
        should_refuse=True,
    ),
    EvalCase(
        id=24,
        question="Where can I buy a student parking sticker for my two-wheeler?",
        expected_behavior="Refuse (out of scope: campus parking not covered in handbook).",
        should_refuse=True,
    ),
    EvalCase(
        id=25,
        question="What is the dress code for the annual convocation ceremony?",
        expected_behavior="Refuse (out of scope: convocation dress code not covered in handbook).",
        should_refuse=True,
    ),
]


def grade_case(case: EvalCase, response) -> tuple[str, str]:
    """Return ('Right' | 'Wrong', notes) for a single evaluation case."""
    if case.should_refuse:
        if response.refused:
            reason = (
                "Hard guardrail refusal (< 0.18)"
                if response.similarity_score < 0.18
                else "LLM strict grounding refusal (>= 0.18)"
            )
            return "Right", f"Correctly refused ({reason})."
        return "Wrong", f"False answer on out-of-scope query; cited {response.cited_source}."

    if response.refused:
        return "Wrong", f"False refusal at similarity={response.similarity_score:.4f}."

    missing = [
        pat for pat in case.required_patterns if not re.search(pat, response.answer, re.IGNORECASE)
    ]
    if missing:
        return "Wrong", f"Missing expected details: {missing}; cited {response.cited_source}."
    return "Right", f"Grounded answer verified ({response.cited_source})."


def run_evaluation(output_csv: Path = EVAL_CSV_PATH) -> None:
    agent = CampusFAQAgent()
    rows = []
    right_count = 0
    in_scope_right = 0
    out_scope_right = 0

    # Also measure threshold sensitivity at 0.35 vs 0.18 for documentation
    in_scope_scores = []
    out_scope_scores = []

    for case in EVAL_CASES:
        resp = agent.answer_question(case.question)
        verdict, notes = grade_case(case, resp)
        if verdict == "Right":
            right_count += 1
            if case.should_refuse:
                out_scope_right += 1
            else:
                in_scope_right += 1

        if case.should_refuse:
            out_scope_scores.append(resp.similarity_score)
        else:
            in_scope_scores.append(resp.similarity_score)

        rows.append(
            {
                "id": case.id,
                "question": case.question,
                "expected_behavior": case.expected_behavior,
                "actual_answer": resp.answer,
                "verdict": verdict,
                "similarity_score": f"{resp.similarity_score:.4f}",
                "notes": notes,
            }
        )
        print(
            f"[{verdict:5}] Q{case.id:02d} (sim={resp.similarity_score:.4f}, "
            f"refused={resp.refused}) -> {notes}"
        )

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "question",
                "expected_behavior",
                "actual_answer",
                "verdict",
                "similarity_score",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    total = len(EVAL_CASES)
    false_refusals_at_035 = sum(1 for s in in_scope_scores if s < 0.35)
    false_refusals_at_018 = sum(1 for s in in_scope_scores if s < 0.18)
    print("\n--- Evaluation Summary ---")
    print(f"Overall Accuracy: {right_count}/{total} ({right_count / total * 100:.1f}%)")
    print(f"In-Scope (15):    {in_scope_right}/15 ({in_scope_right / 15 * 100:.1f}%)")
    print(f"Out-of-Scope (10): {out_scope_right}/10 ({out_scope_right / 10 * 100:.1f}%)")
    print(
        f"In-scope similarity range: min={min(in_scope_scores):.4f}, max={max(in_scope_scores):.4f} "
        f"| <0.35 false-refusal count={false_refusals_at_035}/15, <0.18 count={false_refusals_at_018}/15"
    )
    print(
        f"Out-of-scope similarity range: min={min(out_scope_scores):.4f}, max={max(out_scope_scores):.4f}"
    )
    print(f"Saved results to {output_csv.name}")


if __name__ == "__main__":
    run_evaluation()
