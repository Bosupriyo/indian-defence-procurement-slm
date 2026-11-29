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
├── baseline1_rule_preds.json          # Rule-based heuristic baseline predictions on test split
├── baseline2_base15b_preds.json       # Qwen2.5-1.5B-Instruct zero-shot baseline predictions
├── baseline3_7b_preds.json            # Qwen2.5-7B-Instruct zero-shot baseline predictions
├── train_final_cleaned.jsonl          # Cleaned training split
├── test_100_final_cleaned.jsonl       # Held-out 100-sample evaluation benchmark
└── README.md                          # Project documentation & benchmark results
```

---

## Dataset Schema

Each `.jsonl` record follows a standardized instruction-tuning format:

```json
{
  "task": "acronym",
  "acronym": "AoN",
  "page": "42",
  "instruction": "Identify and expand the defence procurement acronym in the given passage.",
  "input": "Acceptance of Necessity (AoN) accorded by the DAC shall remain valid for six months...",
  "output": "Acronym: AoN\nExpansion: Acceptance of Necessity\nMeaning: Formal approval by the Defence Acquisition Council confirming the operational requirement and initiating procurement."
}
```

---

## Benchmark Results (`test_100_final_cleaned.jsonl`)

| Model / Baseline | Parameters | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 | Numeric Faithfulness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** Rule / Extractive Heuristic | — | 0.3354 | 0.2235 | 0.3020 | 0.3313 | 100.0% *(pure copy)* |
| **Baseline 2:** `Qwen2.5-1.5B-Instruct` (Zero-Shot) | 1.5B | 0.2745 | 0.0743 | 0.1918 | 0.1157 | 85.0% |
| **Baseline 3:** `Qwen2.5-7B-Instruct` (Zero-Shot) | 7.0B | 0.5435 | 0.4226 | 0.5025 | 0.4682 | 88.0% |
| **Ours:** `Qwen2.5-1.5B-Instruct` + QLoRA Adapter | 1.5B | **0.6098** | **0.4580** | **0.5398** | **0.4975** | **91.0%** |

> **Key Takeaway:** Domain-specific QLoRA fine-tuning enables a **1.5B SLM** to surpass the **7B zero-shot baseline** by **+12.2% relative ROUGE-1** (`0.6098` vs. `0.5435`) and **+7.4% relative ROUGE-L** (`0.5398` vs. `0.5025`) while improving numeric grounding (`91.0%` vs. `88.0%`).

---

## Quickstart: Running Inference with the LoRA Adapter

* **Download Trained Adapter:** [defence_slm_adapter.zip (v1.0 Release — 29.7 MB)](https://github.com/Bosupriyo/indian-defence-procurement-slm/releases/tag/v1.0)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./defence_slm_adapter"  # Extracted from defence_slm_adapter.zip

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

prompt = "### Instruction:\nExpand the defence procurement acronym in context.\n\n### Input:\nThe RFP requires a minimum of 50% IC under Buy (Indian-IDDM).\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
