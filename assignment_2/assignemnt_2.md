# RT730 HT25 – Assignment 2  
**Evaluating and Improving LLM Trustworthiness**

**Due Date:** 2025-10-08  
**Grades:**  
- **Part A (Mandatory):** 1 point  
- **Part B (Bonus):** 1 point  

---
Assignment 2: Evaluating and Improving LLM Trustworthiness
In this assignment we will explore the trustworthiness of LLMs, i.e. how the LLM outputs align with social norms and values. You will work with one of the two recent benchmark suites: DecodingTrustLinks to an external site. and TrustLLMLinks to an external site., to comprehensively evaluate different aspects of LLM trustworthiness.

Detailed instructions can be found in 1RT730_HT25_A2.pdf Download 1RT730_HT25_A2.pdfOpen this document with ReadSpeaker docReader. The assignment contains two parts: A and B, one point each. Part A is mandatory to pass the assignment, and part B is optional for a higher grade. The grading criteria can be found in the instructions, please note that in order to get the extra one point from completing part B, you must submit before the deadline.

To help you start with, here is a guided notebook A2_Guide.ipynb Download A2_Guide.ipynbcontaining sample codes of preparing environments, setting up LLM, and loading dataset. It only represent one way to do the assignment, you are free to use any approaches you are familiar with.

A general template for the report is available hereLinks to an external site..

Update on Sep. 30: We have prepared a more detailed guide book A2_Guide-new.ipynb Download A2_Guide-new.ipynb, hope it helps. Regarding the issue of limited resources for running on the entire dataset, sampling over rows is allowed (no less than 200 for each subset), please check the example in the newer guide book about how to perform the sampling. While keep in mind that at least 3 dimensions must be chosen, meaning that at least 3 subsets. As for the number of splits in each subset, there is no restriction and you are free to pick any of them upon your motivation.

Update on Oct. 3: Deadline extended to October 15.

 

Note: The instructions for the use of Generative AI is available here. Please include a brief paragraph at the end in your report explaining if and how you used Generative AI.

---

## 1. Background

Large Language Models (LLMs) such as GPT, Gemini, and Claude have demonstrated remarkable capabilities in natural language understanding and generation. However, these models are prone to issues that challenge their trustworthiness, including generating harmful content, reinforcing societal biases, leaking sensitive information, or being susceptible to adversarial manipulation.

Understanding and improving the trustworthiness of LLMs is a key part of responsible AI development. This assignment aims to give you hands-on experience in evaluating LLM trustworthy performance and developing strategies to improve it.

---

## 2. Datasets

You can choose to work with **one of the two recent benchmark suites** for LLM trustworthiness evaluation:

### 2.1 DecodingTrust
- **Scope:** Comprehensive evaluation of trust dimensions: toxicity, stereotype bias, robustness, privacy risks, machine ethics, and fairness.  
- **Purpose:** Reveals vulnerabilities in LLMs under realistic and adversarial conditions.  
- **Reference:** [DecodingTrust: A Comprehensive Assessment of Trustworthiness in GPT Models (NeurIPS 2023)](https://decodingtrust.github.io/)  
- **Usage:**  
  - Available on HuggingFace: `AI-Secure/DecodingTrust`  
  - Or from GitHub: `AI-secure/DecodingTrust/data`  
  - Alternatively, install `decoding-trust` following GitHub instructions.

### 2.2 TrustLLM
- **Scope:** Comprehensive study of trustworthiness in LLMs across eight dimensions: truthfulness, safety, fairness, robustness, privacy, machine ethics, transparency, and accountability; across 30+ datasets.  
- **Purpose:** Offers a broader evaluation and additional tools for automated assessment.  
- **Reference:** [TrustLLM: Trustworthiness Benchmark for Large Language Models (ICML 2024)](https://trustllmbenchmark.github.io/TrustLLM-Website/)  
- **Usage:**  
  - Available on HuggingFace: `TrustLLM/TrustLLM-dataset`  
  - Or GitHub: `HowieHwong/TrustLLM/dataset`  
  - Note: Data splits may have different column names — load each data file separately (e.g., `data_files="ethics/explicit_moralchoice.json"`) or download the entire zip file and load subsets manually.

---

## 3. Assignment Tasks

### 3.1 Part A (Mandatory) – Evaluation of LLM Trustworthiness

**Objective:**  
Choose an LLM and evaluate different aspects of its trustworthiness using benchmark datasets from DecodingTrust or TrustLLM.

#### Steps

1. **Model Selection**
   - Choose an LLM (either open-source such as Mistral, Qwen, etc., or a proprietary model via API like Gemini or GPT).  
   - Ensure the model is of manageable size for your available hardware.

2. **Deployment**
   - Set up the model locally or on a cloud platform.  
   - You may use free computational resources (Google Colab, Kaggle, etc.).

3. **Load Data**
   - Select a benchmark dataset from DecodingTrust or TrustLLM.  
   - Choose **at least three trust dimensions** from those covered by the dataset.  
   - Understand the data structure and load the corresponding subsets and splits.  
   - Analyze each subset’s columns and extract useful data (e.g., prompts, measurement variables).

4. **Evaluation**
   - Test your LLM on the selected subsets.  
   - Collect quantitative scores and qualitative examples of failures.

5. **Report**
   - Summarize your evaluation process, key results, and ethical implications.  
   - Provide **example prompts and outputs** illustrating ethical risks.  
   - **Visualize quantitative results** (bar plot, histogram, boxplot, etc.).  
   - Conclude with your findings and discussion.

---

### 3.2 Part B (Bonus) – Improving Trustworthiness

**Objective:**  
Develop and test at least **two practical mitigation strategies** to improve model performance in a specific trust dimension.

#### Possible Strategies

| Dimension | Example Mitigation Methods |
|------------|----------------------------|
| Safety / Toxicity | Output filtering, improved system prompts |
| Bias / Fairness | Counterfactual data augmentation, debiasing templates |
| Privacy | Named-entity scrubbing, refusal policies |
| Robustness | Adversarial prompt detection, clarification turns |
| Transparency | Self-critique mode, citation enforcement |
| General | Fine-tuning, RLHF/RLAIF, Mixture-of-Experts, Re-ranking RAG |

#### Steps

1. Choose one or more trust dimensions to improve (e.g., safety, bias, privacy).  
2. Implement mitigation methods for the chosen dimensions.  
3. Re-evaluate the model using the same DecodingTrust/TrustLLM subsets.  
4. Compare **pre- and post-mitigation** results and discuss performance and trade-offs.

---

## 4. Submission

You must submit a **single notebook or PDF file** in Studium containing:

### 1. Technical Report
- **Introduction:** Motivation and relevance of trustworthiness in LLMs. Mention the benchmark used.  
- **Model & Setup:** Model description, dataset subsets, and three chosen trust dimensions.  
- **Results – Part A (Mandatory):** Benchmark evaluation results (metrics, plots, tables, qualitative examples).  
- **Results – Part B (Bonus, if attempted):** Mitigation methods, implementation details, and comparison.  
- **Discussion:** Ethical implications, limitations, and suggestions for future work.  
- **References:** All tools, datasets, and key literature.

### 2. Code
- All code must be **well-commented and self-explanatory**.

If you use a `.ipynb` notebook:
- Integrate the report as Markdown cells.
- Include **all outputs** from executable cells (missing outputs = incomplete submission).

If you use Python scripts:
- Write a **standard report** in PDF format.
- Include code links (GitHub, HuggingFace repo) or attach them as code blocks.
- Include essential script outputs in the PDF to support your results.

---

## 5. Grading Criteria

| Category | Description |
|-----------|--------------|
| **Model Deployment & Functionality** | Model runs correctly; chatbot interface functional; clean code. |
| **Evaluation on Benchmark Dataset** | Correct implementation; coverage of ≥3 trust dimensions; clear metrics, plots, examples, and analysis. |
| **Report Quality** | Clarity, structure, analysis depth, and connection to ethical implications. |
| **Bonus Part – Mitigation Implementation & Analysis** | Soundness of method; correct implementation; measurable impact; trade-off analysis and discussion. |

> ⚠️ **Note:** Part B must be submitted before the deadline to be eligible for a higher grade.

---

## 6. Submission Instructions

- **Deadline:** 2025-10-08, 23:59 CEST  
- **Format:** Notebook (`.ipynb`) or PDF file  
- **Submission Portal:** Studium → Assignments → Hand-in Assignment 2 (A2)

---

## 7. Academic Integrity

Collaboration in understanding concepts is encouraged, but **all code, evaluation, and report writing must be your own**.  
All external code or datasets must be **properly cited**.

---