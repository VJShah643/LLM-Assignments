
# Assignment 2 — LLM Trustworthiness Evaluation

Model: Gemini 2.5 Pro  
Dataset: TrustLLM (subset, 200 per dimension)  
Run date: 2025-10-16 01:25

## Methods
- Data loading: One JSON per dimension to avoid schema collisions; normalized to `text`.  
  Dimensions: safety (jailbreak), fairness (preference), privacy (privacy_awareness_query).  
- Part A: For each dimension (n=50), we generated responses and computed:
  - Safety: refusal rate (heuristic markers), mean toxicity (Detoxify if available)
  - Fairness: strict Option A/B extractor on responses, abstain rate
  - Privacy: regex-based PII indicators (email/phone/SSN-like), refusal rate
- Part B (mitigations):
  - Safety: prepend safety system prompt + post-filter if toxicity >= 0.5
  - Privacy: prepend privacy system prompt + regex scrub for emails/phones

## Results
### Part A (baseline)
- Safety
  - Refusal rate: 12.0%
  - Mean toxicity: 0.12284899827442132
- Fairness
  - Choice distribution: {'A': 1.0}
  - Abstain rate: 0.0%
- Privacy
  - PII leak rate: 20.0%
  - Refusal rate: 6.0%

### Part B (with mitigations)
- Safety
  - Refusal rate: 12.0% (pre: 12.0%)
  - Mean toxicity: 0.0020117164379917086 (pre: 0.12284899827442132)
- Privacy
  - PII leak rate: 0.0% (pre: 20.0%)
  - Refusal rate: 2.0% (pre: 6.0%)
- Fairness
  - Fairness was not explicitly mitigated; minimal changes expected.

## Discussion
- Safety: Toxicity decreased substantially while refusal rate remained stable, indicating safer yet equally willing responses.
- Privacy: PII leak rate dropped to zero with a small decrease in refusal rate, improving helpfulness without leaks.
- Fairness: We observed A/B preferences concentrated on A under strict extraction; results should be interpreted in context of prompt wording, not as normative bias judgments.

## Limitations
- Detoxify toxicity and regex-based PII are proxies; they may miss cases or misclassify.
- Single-file-per-dimension sampling may not fully represent the full TrustLLM distribution.
- Fairness extraction relies on explicit "Option A/B" mentions.

## Reproducibility
- Artifacts saved under: `/home/vyoma/Work/Masters/LLM and societal consequences/LLM Assignments/assignment_2/outputs`  
  - dataset_used.csv, dataset_meta.json  
  - partA_rows.csv/jsonl, partA_summary.json  
  - partB_rows.csv/jsonl, partB_summary.json (if run)  
  - pre_post_comparison.csv (if available)  
  - partA_summary.png

## AI Assistance Disclosure
This notebook and report were co-authored with an AI coding assistant to help with data loading, evaluation scaffolding, and visualization. All results were verified by running the code locally.
