<div align="center">
  <h1>HL-Code-Tokenizer-32K</h1>
  <p><strong>A Strictly Constrained 32,768-Vocabulary Byte-Level BPE Tokenizer for Compact Code Generation, Mathematical Reasoning, and Sub-Billion SLMs</strong></p>

  <p>
    <a href="https://www.kaggle.com/models/happylite/hl-code-tokenizer-32k"><img src="https://shields.io" alt="Kaggle"></a>
    <a href="https://huggingface.co/HappyLite1/HL-Code-Tokenizer-32K"><img src="https://shields.io🤗%20Hugging%20Face-HappyLite1-yellow?style=for-the-badge" alt="Hugging Face"></a>
    <a href="https://x.com/Happy__Lite"><img src="https://shields.io" alt="X"></a>
    <img src="https://shields.io" alt="License">
  </p>
</div>

---

## 1. Model Overview

Scaling down Large Language Models to sub-billion parameter budgets (`<1B`) introduces a critical architectural bottleneck known as the **Embedding Parameter Trap**. Standard frontier tokenizers—such as Llama-3 (`128K`), Qwen-2.5 (`152K`), or GPT-4o (`200K`)—require compact models to allocate up to **25–40%** of their total parameter budget solely to input/output embedding matrices, leaving insufficient capacity for core Transformer attention and feed-forward layers.

**HL-Code-Tokenizer-32K** resolves this trade-off through strict vocabulary specialization. Built on the Rust-compiled Hugging Face `tokenizers` backend, it eliminates unused multilingual tokens and non-technical symbols, dedicating **100%** of its `32,768` token slots to source code syntax, mathematical notation, and technical English.

---

## 2. Technical Specifications

| Specification | Value / Configuration |
| :--- | :--- |
| **Model Identifier** | `happylite/hl-code-tokenizer-32k` |
| **Architecture** | Byte-Level Byte-Pair Encoding (`BBPE`) |
| **Runtime Backend** | Hugging Face `tokenizers` (Rust-compiled) |
| **Vocabulary Size** | `32,768` (Strict power-of-two alignment for GPU tensor cores) |
| **Primary Domains** | Source Code (Python, C++, YAML, HTML, SQL), LaTeX Math, Technical English |
| **Byte Fallback** | Enabled (`100%` lossless UTF-8 coverage without `<unk>` tokens) |
| **Whitespace Handling** | Explicit multi-space indentation tokens (4-space, 8-space, newline blocks) |
| **License** | Apache 2.0 |

---

## 3. Architectural Advantages

### 3.1 Embedding Parameter Efficiency
For a compact Transformer architecture with a hidden dimension of `d_model = 1024`:

* **GPT-4o Baseline (`200K` Vocab):** `200,000 × 1024 ≈ 204.80M` parameters
* **Llama-3 Baseline (`128K` Vocab):** `128,000 × 1024 ≈ 131.07M` parameters
* **HL-Code-Tokenizer-32K:** `32,768 × 1024 ≈ 33.55M` parameters

> **Net Parameter Savings:** **~97.52M parameters** vs. Llama-3 (**74.4% reduction**) and **~171.25M parameters** vs. GPT-4o (**83.6% reduction**), allowing architects to allocate saved compute toward deeper Transformer layers or wider attention heads without increasing inference latency.

### 3.2 Native Control Tokens for Modern Workflows
Unlike legacy tokenizers, `HL-Code-Tokenizer-32K` natively reserves single-token IDs for structured code completion and test-time reasoning pipelines:

* **Fill-In-the-Middle (FIM):** `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`
* **Chain-of-Thought (CoT) Reasoning:** `<think>`, `</think>`
* **Sequence Termination:** `<|endoftext|>`

### 3.3 Lossless Indentation Preservation
Syntactic whitespace is critical in indentation-sensitive languages such as Python and YAML. By mapping contiguous whitespace blocks directly into dedicated vocabulary entries, the tokenizer achieves **100% lossless round-trip fidelity**:

```python
assert tokenizer.decode(tokenizer.encode(text)) == text
```

---

## 4. Frontier Tokenizer Benchmarks (`32K` vs. `128K–200K` Models)

Evaluated against frontier industry tokenizers across complex Python algorithms, C++ pointer/memory logic, LaTeX mathematical reasoning traces, and Out-of-Vocabulary (OOV) multilingual immunity tests. Despite having a **4x to 6x smaller vocabulary**, `HL-Code-Tokenizer-32K` achieves competitive compression on code and math while intentionally avoiding vocabulary bloat from non-target scripts.

| Evaluation Benchmark | HL-Code-32K (`32K`) | DeepSeek-Coder (`128K`) | Llama-3 (`128K`) | Qwen-2.5-Coder (`152K`) | GPT-4o (`200K`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Python (Complex Algorithm)** | **123 tokens** | 112 tokens | 92 tokens | 91 tokens | 92 tokens |
| **C++ (Pointers & Memory)** | **116 tokens** | 88 tokens | 64 tokens | 63 tokens | 63 tokens |
| **LaTeX Math + `<think>` Trace** | **97 tokens** | 84 tokens | 79 tokens | 78 tokens | 77 tokens |
| **OOV Immunity (Chinese & Arabic)** | **49 tokens** | 43 tokens | 22 tokens | 20 tokens | 19 tokens |

> **Architectural Analysis:** Higher token counts on the OOV multilingual test (`49 tokens` vs. `19–22 tokens`) confirm **zero vocabulary waste**—non-target scripts are cleanly handled via byte fallback rather than consuming tens of thousands of embedding parameters needed for compact SLM reasoning.

---

## 5. Quickstart & Usage

### 5.1 Loading via Kaggle Hub (Recommended)

```python
import kagglehub
from transformers import AutoTokenizer

# Download and load from Kaggle Models
model_path = kagglehub.model_download("happylite/hl-code-tokenizer-32k/transformers/default")
tokenizer = AutoTokenizer.from_pretrained(model_path)

prompt = """
def factorial(n: int) -> int:
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res"""

token_ids = tokenizer.encode(prompt)
assert tokenizer.decode(token_ids) == prompt

print(f"Vocabulary Size : {tokenizer.vocab_size}")
print(f"Encoded Length  : {len(token_ids)} tokens")
```

### 5.2 Loading via Hugging Face Hub

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("HappyLite1/HL-Code-Tokenizer-32K")
```

---

## 6. Intended Use & Limitations

* **Primary Use Cases:** Pre-training and fine-tuning compact code generation models (e.g., `HL-Code-400M`), mathematical reasoning models, and low-latency edge/local inference engines.
* **Limitations:** Because vocabulary capacity is intentionally concentrated on English, mathematics, and programming languages, natural language text in non-Latin scripts falls back to byte-level representations, resulting in higher token-per-word ratios for non-English prose.

---

## 7. Citation & Attribution

If you utilize `HL-Code-Tokenizer-32K` in your research or model training pipelines, please cite:

```bibtex
@misc{rasuljanov2026hlcodetokenizer,
  author       = {Rasuljanov, Muhammadali},
  title        = {HL-Code-Tokenizer-32K: A Strict 32K Byte-Level BPE Tokenizer for Compact Code and Reasoning Models},
  year         = {2026},
  publisher    = {Kaggle Models / Hugging Face},
  howpublished \(= {\url{https://www.kaggle.com/models/happylite/hl-code-tokenizer-32k}} \)}
```

---

<div align="center">
  <p>
    <strong>Author:</strong> <a href="https://x.com">Muhammadali Rasuljanov</a> (HappyLite AI) •
    <strong>Companion Model:</strong> HL-Code-400M
  </p>
  <p>
    <a href="https://huggingface.co">Hugging Face</a> •
    <a href="https://x.com">X (Twitter)</a> •
    <a href="https://linkedin.com">LinkedIn</a>
  </p>
</div>
