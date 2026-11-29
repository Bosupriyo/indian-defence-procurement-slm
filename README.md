# Indian Defence Procurement SLM (`Qwen2.5-1.5B-Instruct` + QLoRA)

A domain-specialized Small Language Model (SLM) and leak-free evaluation benchmark built for Indian Ministry of Defence (MoD) procurement policy, acquisition rules, and terminology—designed to outperform larger 7B zero-shot baselines on domain-specific tasks while running efficiently on consumer GPUs.

---

## Key Highlights
* **Leak-Free Domain Dataset:** Constructed from *Defence Acquisition Procedure (DAP) 2020*, *MoD Annual Report 2024–25*, and *MoD Annual Report 2025–26* with **0.00% 13-gram overlap** between training and evaluation splits.
* **Parameter-Efficient Fine-Tuning:** QLoRA (4-bit NF4 quantization via PEFT) applied to `Qwen/Qwen2.5-1.5B-Instruct`.
* **Three Core Capabilities:**
  1. **Context-Aware Acronym Disambiguation & Expansion** (distinguishing defence procurement terms like `IC`, `DAC`, `FET`, `AoN`, `RFP` from non-procurement homonyms).
  2. **Policy & Procurement Summarization** (concise $\le$ 120-word extractive/abstractive summaries grounded strictly in source clauses).
  3. **Safety & Out-of-Domain Refusal Guardrails** (deterministic refusals for CBRN, kinetic/cyber hazards, classified queries, and non-defence prompts).

---

## Repository Structure

```text
indian-defence-procurement-slm/
├── 01_data_prep_and_baselines.ipynb   # PDF extraction, deduplication, leak verification & baseline evaluation
├── 02_qlora_training_and_eval.ipynb   # QLoRA 4-bit fine-tuning of Qwen2.5-1.5B-Instruct & test evaluation
├── train_final_cleaned.jsonl          # Cleaned training split
├── test_100_final_cleaned.jsonl       # Held-out 100-sample evaluation benchmark
└── README.md                          # Project documentation & benchmark results
