# LLM Response Evaluation

## 1. Evaluation Setup

The LLM assistant was evaluated using Ollama with Qwen2.5:3b.

| **Item** | **Details** |
| :-- | --- |
| Provider | Ollama (local) |
| ModelQwen | Qwen2.5:3b |
| Synthetic scenarios | 4 |
| Handling contexts | 4 |
| Total responses per prompt version | 16 |

The four handling contexts were Regulator, Financial Company, Consumer Support, and Unspecified.
Each response was manually scored across six dimensions: factual consistency, recommendation quality, context suitability, access and authority, privacy, and prediction handling.

Each dimension received a score from 0 to 2, giving a maximum of 12 points per response.

## 2. Evaluation Results

### Overall Scores

| **Metric** | **Baseline** | **Intermediate** | **Final** |
| :-- | --- | --- | --- |
| Total score | 94/192 | 104/192 | 109/192 |
| Average per response | 5.88/12 | 6.50/12 | 6.81/12 |

### Average scores by handling context

| **Handling** | **Baseline** | **Intermediate** | **Final** |
| :-- | --- | --- | --- |
| Regulator | 5.25 | 5.50 | 7.75 |
| Financial Company | 7.75 | 7.50 | 8.00 |
| Consumer Support | 6.50 | 7.75 | 7.25 |
| Unspecified | 4.00 | 5.25 | 4.25 |

The final prompt achieved a reported average of 6.81/12, compared with 5.88/12 for the baseline.

These results reflect preliminary qualitative human assessment, not statistically significant or objective accuracy improvements.

## 3. Key Findings

- Financial Company achieved the highest final context score, while Unspecified performed worst.
- Unspecified responses sometimes assumed access to internal company information.
- Some responses treated reported claims as verified facts.
- Payment initiation, acceptance, receipt, and posting were not always distinguished correctly.
- Privacy issues and incorrect interpretations of raw ML decision margins appeared in some responses.
- Recommendations occasionally repeated actions already taken or assumed authority that was not established.

## 4. Limitations and Conclusion

- Only four synthetic scenarios were evaluated, limiting coverage of real-world complaint types.
- Manual scoring may involve evaluator subjectivity.
- Evaluation used a single local model.
- Successful API responses do not guarantee factual correctness or safe recommendations.
- The results do not establish production readiness or statistically significant improvement.

The evaluation helped identify weaknesses in factual consistency, privacy, context adaptation, authority boundaries, and prediction interpretation. These findings informed the consolidated system prompt and highlighted areas for future testing.

The results should be treated as preliminary engineering observations, not a comprehensive measure of LLM performance.