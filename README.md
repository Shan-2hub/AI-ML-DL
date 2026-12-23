# Topic 4 - AI vs ML vs Deep Learning: Build and Compare

A reproducible comparison of four classifiers for short support messages: hand-written regex rules, TF-IDF + Linear SVM, a PyTorch EmbeddingBag network, and an OpenAI LLM agent with a policy lookup tool.

## Dataset and protocol
The project uses 600 synthetic, balanced messages across billing, bug and how-to (200 per class). All implementations use a fixed seed (42) and stratified 80/20 split (480 train / 120 test). The synthetic dataset is for assessment demonstration only and is not representative of real customer traffic.

## Measured results (2026-12-23)
| Model | Accuracy | Macro-F1 | Mean latency | USD per 1,000 |
|---|---:|---:|---:|---:|
| Rules | 78.33% | 0.7825 | 0.004 ms | 0 |
| TF-IDF + Linear SVM | 100% | 1.0000 | 0.371 ms | 0 |
| PyTorch EmbeddingBag | 100% | 1.0000 | 0.111 ms | 0 |
| LLM agent (gpt-4o-mini) | 100% | 1.0000 | 2,265.624 ms | $0.050765 |

LLM usage: 120 predictions, 240 API calls, 28,856 input tokens, 2,939 output tokens, p95 2,819.828 ms. The LLM result is based on returned token usage and the model price constants configured in `m4_agent.py`. API pricing can change; verify it before rerunning.

## Setup (Python 3.11)
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Set `OPENAI_API_KEY` in a local `.env` (copy `.env.example` to `.env`) to run the LLM. Never commit `.env` or share its value.

## Run
```powershell
python run_all.py
python m4_agent.py
python -m pytest -q
```
`run_all.py` runs the local models. `m4_agent.py` makes real billable API calls. `hybrid.py` is the optional cascade stretch task.

## Project files
- `harness.py`: shared split, metrics, confusion matrices and structured evaluation traces.
- `m1_rules.py`: regex baseline.
- `m2_classic.py`: TF-IDF + Linear SVM and top feature extraction.
- `m3_deep.py`: PyTorch EmbeddingBag network, training time and learning curve.
- `m4_agent.py`: LLM JSON classifier and validated `lookup_policy` tool.
- `hybrid.py`: rules -> SVM -> optional LLM fallback cascade.
- `run_all.py`: reproducible one-command local evaluation.
- `outputs/`, `confusion_matrices/`, `traces/`: captured evidence.

## Recommendation
For this narrow high-volume routing problem, start with TF-IDF + Linear SVM: it matched the LLM's test accuracy, had sub-millisecond average latency, zero API cost and interpretable feature weights. The neural model was also accurate and faster in this run, but did not improve on SVM accuracy. Consider an LLM only when representative production tests show enough policy/reasoning benefit to justify much higher latency and per-call cost.

## Limitations
The dataset is synthetic and relatively easy. Perfect test scores are not production guarantees. Validate on a larger, independently collected and reviewed dataset before production use. Qualitative maintenance assessments are engineering judgements, not measured staff hours.

## Security
No API key is included. `.env` is ignored by Git. Keep credentials outside source control.
