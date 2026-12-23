# Topic 4 - AI vs ML vs Deep Learning: Build and Compare

A reproducible comparison of four classifiers for short support messages: hand-written regex rules, TF-IDF + Linear SVM, a PyTorch EmbeddingBag network, and an OpenAI LLM agent with a policy-lookup tool.

## Dataset and protocol
The repository reconstructs 600 synthetic, balanced short messages across billing, bug and how-to (200 per class) from its compressed source dataset. All implementations use seed 42 and a stratified 80/20 split (480 training / 120 test). This dataset is an assessment demonstration set, not a real customer benchmark.

## Final measured results (2026-12-23)
| Model | Accuracy | Macro-F1 | Mean latency | p95 latency | USD / 1,000 |
|---|---:|---:|---:|---:|---:|
| Rule-based | 78.33% | 0.7825 | 0.004 ms | 0.007 ms | $0 |
| TF-IDF + Linear SVM | 100% | 1.0000 | 0.371 ms | 0.512 ms | $0 |
| PyTorch EmbeddingBag | 100% | 1.0000 | 0.111 ms | 0.161 ms | $0 |
| LLM agent (gpt-4o-mini) | 100% | 1.0000 | 2,265.624 ms | 2,819.828 ms | $0.050765 |

The LLM completed 120 predictions using 240 API calls, 28,856 input tokens and 2,939 output tokens. Its measured cost is based on provider-returned usage data and the configured token rates in `m4_agent.py`. Pricing may change; verify current rates before rerunning.

## Setup (Python 3.11)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create your local API configuration only for LLM runs:
```powershell
Copy-Item .env.example .env
notepad .env
```
Set `OPENAI_API_KEY` in `.env`. Never commit or share the key; `.env` is excluded by `.gitignore`.

## Run
```powershell
python run_all.py
python m4_agent.py
python -m pytest -q
```
`run_all.py` evaluates the local rules, SVM and neural model. `m4_agent.py` runs the LLM across the same test split and makes billable API calls. `hybrid.py` is the optional stretch cascade.

## Project structure
- `harness.py`: shared split, metrics, confusion matrices, and structured evaluation traces.
- `m1_rules.py`: regex baseline.
- `m2_classic.py`: TF-IDF + Linear SVM and top feature extraction.
- `m3_deep.py`: PyTorch EmbeddingBag, training time and learning curve.
- `m4_agent.py`: structured LLM classifier and constrained `lookup_policy` tool.
- `hybrid.py`: rules -> SVM -> optional LLM fallback.
- `run_all.py`: one-command reproducible local pipeline.
- `outputs/`, `confusion_matrices/`, `traces/`: measured evidence.

## Production recommendation
For this narrow high-volume routing task, start with TF-IDF + Linear SVM. It matched the LLM's measured test accuracy, with sub-millisecond latency, no API cost and inspectable feature weights. The neural network is also a valid option and was faster in this run, but provided no accuracy gain over SVM. Use rules as transparent deterministic handling for clear cases or fallback behaviour. Use the LLM when a representative production evaluation proves that flexible reasoning or policy lookup adds enough value to justify increased latency and API cost.

At the measured LLM cost, 100,000 predictions would cost about $5.08 and 1,000,000 about $50.77 at the same token profile and configured rates. The recommendation does not flip at a fixed volume alone: on this experiment all learned models and the LLM tied at 100%, so a flip requires demonstrated quality or policy-handling value.

## 300-word reflection
This assessment compares four approaches to the same support-message classification task under a shared, seeded evaluation process. The rule-based baseline uses manually authored keyword and regular-expression conditions. It is easy to inspect and has no model-serving dependency, but its coverage depends on how well the rules anticipate wording variations. The classical model converts text into TF-IDF unigram and bigram features and learns a Linear Support Vector Machine. Its learned feature weights provide a practical explanation of which terms influence each class, while inference remains inexpensive and fast. The deep-learning implementation uses a compact PyTorch EmbeddingBag network. It learns token representations jointly with the classifier and records training time and accuracy at multiple training-set sizes. This makes the learning-curve comparison explicit, although a small synthetic dataset is not evidence that a neural model will outperform classical machine learning in a real support environment.

The LLM variant uses structured JSON output and can invoke a constrained local policy-lookup tool. Its API usage is measured from returned token counts rather than an assumed token total. This makes the financial comparison auditable, but the experiment requires an API key and can incur usage charges. The common harness fixes the random seed, uses a stratified 80/20 split, and calculates accuracy, macro-F1, latency and confusion matrices consistently. The synthetic dataset makes the exercise repeatable and avoids personal data; it also limits external validity. The recommended starting choice is classical ML for narrow, high-volume classification, with rules for clear edge cases and human review for uncertain messages. The recommendation should change only if representative evaluation shows that the agent's incremental quality or policy-handling benefit outweighs its latency, cost and operational complexity. This is an engineering judgement, not an assumption that the newest model is automatically best.

## Loom demo outline
1. Introduce the task and the three labels.
2. Show the dataset, four model implementations, shared harness, traces and outputs.
3. Run `python run_all.py` and explain seed 42 and the stratified 80/20 split.
4. Run `python m4_agent.py`; explain the policy lookup tool, 120 predictions and real token/cost reporting. Do not show the contents of `.env`.
5. Compare accuracy, macro-F1, mean/p95 latency, cost and confusion matrices.
6. Conclude why an LLM is not automatically the right production choice for a narrow high-volume task.

## Security and limitations
No API key or personal data is included. The dataset is synthetic and easy by design; perfect test accuracy is not a production guarantee. Validate with a larger, independently collected and reviewed dataset before production use.
