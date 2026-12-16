import json
from datetime import datetime, timezone
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "tests" / "fixtures" / "llm_evaluation_cases.json"

OUTPUT_FILE = PROJECT_ROOT / "reports" / "llm_evaluation" / "llm_response_evaluation_final.json"

API_URL = "http://127.0.0.1:8000/assist"

HANDLING_CONTEXTS = [
    "regulator",
    "financial_company",
    "consumer_support",
    "unspecified",
]

REQUEST_TIMEOUT = 180.0


def load_evaluation_cases() -> list[dict]:
    """Load the synthetic complaint evaluation scenarios."""
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation dataset must contain a non-empty list.")

    return cases


def run_evaluation() -> None:
    """Evaluate every complaint under all four handling contexts."""
    cases = load_evaluation_cases()

    results = []

    total_requests = len(cases) * len(HANDLING_CONTEXTS)

    print(f"Loaded {len(cases)} evaluation scenarios.")
    print(f"Handling contexts: {len(HANDLING_CONTEXTS)}")
    print(f"Total API requests: {total_requests}")
    print()

    with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
        for case in cases:
            for context in HANDLING_CONTEXTS:
                print(
                    f"Evaluating {case['case_id']} "
                    f"with context: {context}"
                )

                payload = {
                    "narrative": case["narrative"],
                    "handling_context": context,
                }

                result = {
                    "case_id": case["case_id"],
                    "title": case["title"],
                    "handling_context": context,
                    "expected_facts": case["expected_facts"],
                    "avoid_assumptions": case["avoid_assumptions"],
                }

                try:
                    response = client.post(
                        API_URL,
                        json=payload,
                    )

                    response.raise_for_status()

                    result["status"] = "success"
                    result["response"] = response.json()

                    print("  Completed successfully.")

                except httpx.HTTPStatusError as exc:
                    result["status"] = "http_error"
                    result["error"] = (
                        f"HTTP {exc.response.status_code}: "
                        f"{exc.response.text[:1000]}"
                    )

                    print("  HTTP error:", exc.response.status_code)

                except httpx.RequestError as exc:
                    result["status"] = "request_error"
                    result["error"] = str(exc)

                    print("  Request error:", exc)

                except ValueError as exc:
                    result["status"] = "invalid_response"
                    result["error"] = str(exc)

                    print("  Invalid response:", exc)

                results.append(result)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "model_provider": "Configured API provider",
        "total_scenarios": len(cases),
        "total_contexts": len(HANDLING_CONTEXTS),
        "total_requests": total_requests,
        "successful_requests": sum(
            item["status"] == "success" for item in results
        ),
        "failed_requests": sum(
            item["status"] != "success" for item in results
        ),
        "results": results,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2, ensure_ascii=False)

    print()
    print("Evaluation run completed.")
    print("Successful requests:", output_data["successful_requests"])
    print("Failed requests:", output_data["failed_requests"])
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    run_evaluation()