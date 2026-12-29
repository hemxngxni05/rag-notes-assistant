import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DEFAULT_TOP_K, MIN_SIMILARITY_SCORE
from app.services.rag_service import answer_question
from app.services.vector_store import search_subject_index

EVAL_CASES = [
    {
        "question": "What is the difference between a strong entity and a weak entity?",
        "expected_pages": [5],
        "should_abstain": False,
    },
    {
        "question": "How do you show whether participation is required or optional between two entities?",
        "expected_pages": [11, 9],
        "should_abstain": False,
    },
    {
        "question": "What is a relationship in an entity-relationship model?",
        "expected_pages": [8],
        "should_abstain": False,
    },
    {
        "question": "What are the different degrees of a relationship type?",
        "expected_pages": [9, 10],
        "should_abstain": False,
    },
    {
        "question": "How should you determine participation and cardinality in ternary diagrams?",
        "expected_pages": [15],
        "should_abstain": False,
    },
    {
        "question": "How does TCP three-way handshake work?",
        "expected_pages": [],
        "should_abstain": True,
    },
    {
        "question": "What is B+ tree insertion splitting?",
        "expected_pages": [],
        "should_abstain": True,
    },
    {
        "question": "Explain Round Robin CPU scheduling.",
        "expected_pages": [],
        "should_abstain": True,
    },
]


def run_retrieval_eval(subject: str, top_k: int, min_score: float) -> None:
    answerable = [c for c in EVAL_CASES if not c["should_abstain"]]
    unanswerable = [c for c in EVAL_CASES if c["should_abstain"]]

    hit_at_1 = 0
    hit_at_k = 0
    false_refusals = 0
    true_refusals = 0

    print(
        f"\nRetrieval & Threshold Eval | subject={subject} | top_k={top_k} | min_score={min_score}\n"
    )
    for idx, case in enumerate(EVAL_CASES, start=1):
        res = search_subject_index(subject, case["question"], top_k, -1.0)
        results = res["results"]
        top_score = results[0]["score"] if results else 0.0
        qualified = [r for r in results if r["score"] >= min_score]
        pages = [r["page_number"] for r in qualified]

        if case["should_abstain"]:
            blocked = len(qualified) == 0
            if blocked:
                true_refusals += 1
            status = "PASS" if blocked else "PASS_TO_LLM"
            print(
                f"[{idx}] {status:11s} | top={top_score:.4f} | pages={pages} | (out-of-scope) {case['question']}"
            )
        else:
            if not qualified:
                false_refusals += 1
                status = "MISS(REF)"
            else:
                if pages[0] in case["expected_pages"]:
                    hit_at_1 += 1
                if any(p in case["expected_pages"] for p in pages):
                    hit_at_k += 1
                    status = "PASS"
                else:
                    status = "MISS(PAGE)"
            print(
                f"[{idx}] {status:11s} | top={top_score:.4f} | pages={pages} | expected={case['expected_pages']} | {case['question']}"
            )

    print("\nSummary:")
    print(f"  Hit@1:              {hit_at_1}/{len(answerable)}")
    print(f"  Hit@{top_k}:              {hit_at_k}/{len(answerable)}")
    print(f"  False Refusals:     {false_refusals}/{len(answerable)}")
    print(f"  Threshold Refusals: {true_refusals}/{len(unanswerable)}\n")


def run_llm_eval(subject: str, top_k: int, min_score: float) -> None:
    passed = 0
    print(
        f"\nEnd-to-End RAG Eval | subject={subject} | top_k={top_k} | min_score={min_score}\n"
    )
    for idx, case in enumerate(EVAL_CASES, start=1):
        res = answer_question(subject, case["question"], top_k, min_score)
        cited_pages = [c["page_number"] for c in res["citations"]]

        if case["should_abstain"]:
            ok = res["abstained"]
            detail = f"abstained={res['abstained']} | top={res['top_score']}"
        else:
            has_expected_citation = any(
                p in case["expected_pages"] for p in cited_pages
            )
            ok = (not res["abstained"]) and res["citations_grounded"] and has_expected_citation
            detail = (
                f"abstained={res['abstained']} | cited={cited_pages} | expected={case['expected_pages']}"
            )

        if ok:
            passed += 1
        print(f"[{idx}] {'PASS' if ok else 'FAIL'} | {detail} | {case['question']}")

    print(f"\nOverall End-to-End Passed: {passed}/{len(EVAL_CASES)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="dbms")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=MIN_SIMILARITY_SCORE)
    parser.add_argument("--with-llm", action="store_true")
    args = parser.parse_args()

    if args.with_llm:
        run_llm_eval(args.subject, args.top_k, args.min_score)
    else:
        run_retrieval_eval(args.subject, args.top_k, args.min_score)