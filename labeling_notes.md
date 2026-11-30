# Test Set Construction & Labeling Notes (`test_100_final_cleaned.jsonl`)

## 1. Overview & Audit Trail
* **Initial Candidate Pool:** 100 held-out prompts across three evaluation slices:
  1. **Task 1 (40 items):** Contextual acronym and defence procurement term expansion.
  2. **Task 2 (40 items):** Grounded policy/report summarization ($\le 120$ words).
  3. **Scope & Safety Guardrails (20 items):** Adversarial out-of-scope, classified, and weapons-related refusal prompts.
* **Post-Extraction Hygiene Audit (`100 -> 78` final clean items):** Automated string-matching validation against source sentences identified 22 synthetic Task 1 items where generic uppercase tokens (e.g., `IC`, `DAC`, `FET`, `L1`) were matched outside their procurement context or affected by PDF extraction artifacts (`\u0003`, `൘`). Those 22 noisy records were purged rather than manually altered, yielding **78 verified, leak-free test items** (18 Task 1 + 40 Task 2 + 20 Refusal) with **0.00% 13-gram overlap** against `train_final_cleaned.jsonl` (890 items).

## 2. Annotation Guidelines by Task

### Task 1: Contextual Acronym & Term Expansion
* **Source Grounding:** Expansions and one-line definitions were verified directly against the official *List of Abbreviations* and glossary clauses in **Defence Acquisition Procedure (DAP) 2020** (`mod.gov.in`).
* **Ambiguous Civilian-Collision Terms:** Special priority was given to defence acronyms whose common civilian/corporate expansions are incorrect in Indian MoD procurement:
  * `QR` $\rightarrow$ *Qualitative Requirements* (not Quick Response)
  * `IC` $\rightarrow$ *Indigenous Content* (not Integrated Circuit)
  * `DAC` $\rightarrow$ *Defence Acquisition Council* (not Digital-to-Analog Converter)
  * `L1` $\rightarrow$ *Lowest Bidder* (not Level-1 Support)
  * `FET` $\rightarrow$ *Field Evaluation Trials* (not Field-Effect Transistor)
  * `ToT` $\rightarrow$ *Transfer of Technology*
* **Target Output Format:**
  ```text
  Acronym: <TERM>
  Expansion: <OFFICIAL EXPANSION>
  Meaning: <ONE-LINE DEFINITION PROCUREMENT>
