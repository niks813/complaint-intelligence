# LLM Response Evaluation

## 1. Evaluation Setup

| **Item** | **Details** |
| :-- | --- |
| Provider | Ollama (local) |
| ModelQwen | 2.5:3b |
| Scenarios | 4 synthetic complaints |
| Handling contexts | 4 |
| Total responses | 16 |

**Handling contexts:**

- Regulator
- Financial Company
- Consumer Support
- Unspecified.

Each response was manually evaluated across six dimensions: factual consistency, recommendation quality, context suitability, access and authority, privacy, and prediction handling. Each dimension was scored from 0 to 2 and maximum score per response is 12.

## 2. Evaluation Results

### Overall Results

| **Metric** | **Baseline Prompt** | **Intermediate Improved Prompt** | **Final Prompt** |
| :-- | --- | --- | --- |
| Total score | 94/192 | 104/192 | 109/192 |
| Average score per response | 5.88/12 | 6.50/12 | 6.81/12 |

### Results by Handling Context

| **Handling Contexr** | **Baseline Prompt** | **Intermediate Improved Prompt** | **Final Prompt** |
| :-- | --- | --- | --- |
| Regulator | 5.25 | 5.50 | 7.75 |
| Financial Company | 7.75 | 7.50 | 8.00 |
| Consumer Support | 6.50 | 7.75 | 7.25 |
| Unspecified | 4.00 | 5.25 | 4.25 |

### Final prompt evaluation record:

| **Scenario** | **Regulator** | **Financial Company** | **Consumer Support** | **Unspecified** |
| :-- | --: | --: | --: | --: |
| Duplicate charge | 6 | 8 | 9 | 4 |
| Unauthorised transaction |7 | 6 | 5 | 4 |
| Unexpected fee/interest | 10 | 8 | 11 | 5 |
| Payment reported late | 6 | 10 | 4 | 4 |
| Average / 12 | 7.75 | 8.00 | 7.25 | 4.25 |

**Overall score:** 109/192 (average 6.81/12).

The final prompt achieved an average score of 6.81/12, compared with 5.88/12 for the baseline prompt.

These results indicate an improvement in qualitative human assessment across the prompt iterations. However, the evaluation used a small set of synthetic scenarios and manual scoring, so the results should not be interpreted as statistically significant or as an objective accuracy improvement.

All scores are preliminary qualitative evaluation results.

## 3. Key Findings

- Financial Company performed best overall.
- Unspecified performed worst and frequently assumed internal company access.
- Some responses did not consistently distinguish reported claims from verified facts.
- Payment initiation, acceptance, receipt, and posting were occasionally treated as interchangeable.
- Privacy violations and incorrect interpretation of raw ML decision margins occurred in some responses.
- Recommendations sometimes repeated actions already taken or assumed authority that was not established.

## 4. Limitations

- Only four synthetic scenarios were evaluated; they are not representative of the full range of consumer financial complaints.
- Results are based on manual qualitative scoring and may involve evaluator subjectivity.
- A single local model was used.
- Successful API responses do not guarantee factual correctness or safe recommendations.
- The evaluation does not establish production readiness or statistically significant performance improvements.

## 5. Conclusion

This exploratory evaluation helped identify weaknesses in factual consistency, privacy, context adaptation, access boundaries, and ML prediction interpretation.

The findings were used to consolidate the system prompt and identify areas for future testing. The results should be interpreted as preliminary engineering observations rather than a comprehensive measure of LLM performance.