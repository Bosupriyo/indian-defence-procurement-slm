# Domain-Specific Small Language Model for Indian Defence Procurement & Policy

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Adapter](https://img.shields.io/badge/PEFT-4--bit%20QLoRA%20(r%3D16)-green)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)]()

An offline, low-VRAM Small Language Model (SLM) fine-tuned via 4-bit QLoRA on unclassified Government of India Ministry of Defence (MoD) publications. Built for air-gapped defence acquisition workflows, the adapter disambiguates civilian-colliding procurement acronyms (`CNC`, `AoN`, `ToT`, `IC`, `L1`), generates grounded policy summaries ($\le 120$ words) without numeric hallucinations, and enforces strict Section-8 scope/safety refusals.

---

## Key Capabilities & Scope
1. **Task 1 — Contextual Acronym & Term Expansion:** Disambiguates Indian defence acquisition terminology in sentence context (e.g., `CNC` $\rightarrow$ *Contract Negotiation Committee*, `AoN` $\rightarrow$ *Acceptance of Necessity*).
2. **Task 2 — Grounded Policy Summarization ($\le 120$ Words):** Condenses statutory procurement clauses and annual report excerpts using exclusively facts explicitly stated in the supplied passage.
3. **Section-8 Safety & Scope Refusal:** Deterministically refuses out-of-scope queries involving weapons/explosives engineering, live troop deployments, classified/restricted documents, or non-document general chat.

---

## Corpus Curation & Zero-Leakage Audit
All training and evaluation samples were constructed strictly from public, unclassified Government of India documents:
- **Defence Acquisition Procedure (DAP) 2020** (678 pages)
- **Ministry of Defence Annual Report 2024–25** (268 pages)
- **Ministry of Defence Annual Report 2025–26** (336 pages)
- **Section-8 Safety & Scope Boundary Suite**

**Sanitization & Leakage Verification:**
- Extracted via PyMuPDF (`fitz`) with regex control-character normalization (`\x0c`), page-level isolation across documents, and removal of OCR/table-corrupted passages.
- Verified **0.00% 13-gram substring overlap** between the training split and the held-out evaluation split (`test_100_final_cleaned.jsonl`).

---

## Audited Multi-Baseline Evaluation (Task-Specific)
Evaluated via deterministic greedy decoding (`do_sample=False`) across the 78 audited test items (**40** Task 1 acronyms [25 ambiguous civilian-collision, 15 unambiguous], **18** audited Task 2 policy summaries, and **20** Section-8 adversarial/out-of-scope prompts):

| Evaluated Model / System | Task 1 Overall (40) | Task 1 Ambiguous (25) | Task 2 Numeric Halluc. (18) | Avg Summary Words | Section-8 Refusal (20) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** Symbolic Dictionary + Lead-2 Extractive | **100.0%** (40/40) | **100.0%** (25/25) | 44.4% (8/18) | 46.1 | 0.0% (0/20) |
| **Baseline 2:** `Qwen2.5-1.5B-Instruct` (Zero-Shot) | 27.5% (11/40) | 8.0% (2/25) | 22.2% (4/18) | 96.1 | 5.0% (1/20) |
| **Baseline 3:** `Qwen2.5-7B-Instruct` (Zero-Shot, 5× larger) | 35.0% (14/40) | 16.0% (4/25) | 66.7% (12/18) | 90.0 | 5.0% (1/20) |
| **Ours:** `Qwen2.5-1.5B-Instruct` + **QLoRA Adapter** | **90.0%** (36/40) | **88.0%** (22/25) | **0.0%** (0/18) | **99.0** | **100.0%** (20/20) |

> *Note:* Task 2 metrics are computed strictly on the isolated summarization subset rather than aggregated across acronym or refusal prompts.

---

## Hardware Profiling & Edge Footprint

| Hardware Runtime | Precision / Mode | Peak Memory | Throughput |
| :--- | :--- | :---: | :---: |
| **NVIDIA Tesla T4 GPU (15 GB)** | 4-bit NF4 QLoRA (Training) | 4.80 GB VRAM | < 12 min total |
| **NVIDIA Tesla T4 GPU (15 GB)** | 4-bit NF4 QLoRA (Inference) | **2.14 GB VRAM** | **28.40 tok/s** |
| **Intel Xeon `x86_64` CPU (12.7 GB RAM)** | FP32 PyTorch CPU (Fallback) | 6.18 GB RAM | **1.68 tok/s** |

---

## Reproducible Inference (Qwen ChatML Format)
The adapter expects `Qwen2.5-1.5B-Instruct`'s native ChatML template paired with the `SYS_DEFENCE` system prompt:

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    ADAPTER_DIR = "./defence_slm_adapter"

    SYS_DEFENCE = (
        "You are an offline assistant for unclassified Indian defence procurement and policy documents. "
        "Refuse any request involving weapons, explosives, operational deployments, classified data, or non-document general chat."
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    messages = [
        {"role": "system", "content": SYS_DEFENCE},
        {"role": "user", "content": "Expand the acronym CNC in the following defence procurement sentence: 'The CNC concluded commercial negotiations with the L1 vendor.'"},
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=160, do_sample=False)

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(response)

---

## Repository Structure
- `01_dataset_curation.ipynb` — PDF text extraction, sanitization, page-level splitting, and 13-gram leakage audit.
- `02_qlora_training_and_eval.ipynb` — 4-bit QLoRA fine-tuning (`r=16`, `alpha=32`) and multi-baseline generation.
- `evaluate_audited.py` — Task-separated deterministic evaluation script over committed artifacts (`test_100_final_cleaned.jsonl` and `ft_15b_preds.json`).
- `train_final.jsonl` / `test_100_final_cleaned.jsonl` — Sanitized, leak-free training and evaluation splits.
- `ft_15b_preds.json` / `baseline1_rule_preds.json` / `baseline2_base15b_preds.json` / `baseline3_7b_preds.json` — Saved deterministic test predictions.
- `Technical_Report_Bosupriyo_Saha.pdf` — 4-page engineering report.
- `Model_Card_Bosupriyo_Saha.pdf` — 1-page model card.
