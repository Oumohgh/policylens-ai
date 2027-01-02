# PolicyLens AI

**RAG-Powered HR Policy Intelligence System**

PolicyLens answers employee questions from policy documents and shows the clauses behind each answer. A reader can inspect an exception, identify missing information, or see two policies that give different deadlines. The repository includes fictional policies for a reproducible English and French demonstration.

## Try it locally

Use Python 3.11 and run these commands from the repository root. Initial setup needs internet access for the Python packages and public model weights. The default provider runs on CPU.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
$env:POLICYLENS_DOCUMENTS = "evaluation/policies"
python -m app.main index
python -m app.main ask "How many days to file travel claims?"
python -m app.main ask "Quel est le plafond des frais de repas ?"
python -m app.main ask "What approval does remote work require?" --mode simplify
```

On macOS or Linux, use `python3.11 -m venv .venv`, then `source .venv/bin/activate` and `export POLICYLENS_DOCUMENTS=evaluation/policies`. For private local use, point that variable at your PDF, Markdown and UTF-8 text files. The index command reports extraction failures, empty pages and the number of usable chunks. Use `index --rebuild` for a fresh snapshot.

## Architecture

```mermaid
flowchart LR
  D[Local policy files] --> I[Page and section extraction]
  I --> C[Token-limited passages]
  C --> M[Multilingual sentence encoder]
  M --> V[FAISS normalized inner product]
  V <--> P[Local flat-vector snapshot and JSON metadata]
  Q[Employee question] --> R[Semantic or hybrid retrieval]
  V --> R
  R --> S[Question coverage and injection filter]
  S --> B[Generator token budget]
  B --> G[FLAN-T5 or configured Groq model]
  G --> A[Validated evidence labels]
  A --> O[Cited clauses and typed response]
  B --> X[Scoped conflict check]
  X --> O
```

The ingestion layer preserves relative filenames, PDF page numbers and Markdown headings. An explicit Markdown front-matter `policy_category` is carried through to retrieval. A recursive splitter prefers paragraphs, lines and sentences before short fragments. The default target is 96 **embedding tokens** with up to 16 tokens of whole-unit overlap. Each fit check includes the embedding prefix and tokenizer overhead. The encoder's actual maximum length caps the window.

FAISS row order, normalized vectors and validated chunk records are stored together in an atomically replaced NumPy archive. The loader reconstructs a flat index from numeric arrays with pickle disabled. Content, source metadata, model name and dimension participate in reuse checks. Keep storage local and restricted to the account running the service. Rebuild after replacing weights under the same model identifier.

## From question to answer

1. Validate the question and encode it once. Filter candidates by cosine similarity. Optional BM25 rank fusion favors exact terms. Optional neighboring passages retain their own scores.
2. Match question facets against eligible evidence. Look for explicit quantities and scope. Budget the entire prompt using the generator tokenizer and skip oversized candidates.
3. Check for potentially conflicting numeric clauses in distinct documents with the same explicit wording and scope. Otherwise request evidence labels in one model call. Missing evidence can trigger a refusal before inference.
4. Resolve labels against the included chunks. Render policy text, citations, conditions, exceptions, missing information and the retrieval trace. Simplification applies a small set of phrase substitutions. Source quotations keep their original language.

A similarity score is a cosine value. Source existence, verbatim support and applicability to an employee's situation are distinct questions. The coverage rules are heuristic. Scope hidden elsewhere, scanned PDFs, tables, implicit negation and conflicting policies written in different words may need human review.

## Configuration

Set variables in your shell. [.env.example](.env.example) lists common names. All fields in [Settings](app/config.py) can be set using the `POLICYLENS_` prefix.

| Setting | Default | Purpose |
| --- | --- | --- |
| `DOCUMENTS` / `STORAGE` | `documents` / `storage` | Source and cache directories |
| `EMBEDDING_MODEL` | multilingual MiniLM-L12-v2 | Shared document and query encoder |
| `GENERATOR_MODEL` / `DEVICE` | `google/flan-t5-base` / `cpu` | Local seq2seq generation |
| `TOP_K` / `THRESHOLD` | 6 / 0.35 | Candidate count and cosine cutoff |
| `HYBRID` / `NEIGHBORS` | false / false | Optional retrieval modes |
| `INPUT_LIMIT` / `OUTPUT_TOKENS` | 512 / 192 | Prompt budget and output cap |

For hosted generation, set `POLICYLENS_PROVIDER=groq`, `GROQ_API_KEY`, `POLICYLENS_GROQ_MODEL` and `POLICYLENS_GROQ_TOKENIZER`. Select a currently available chat model, its matching tokenizer and an appropriate context window. This sends the question and included text to Groq. Local generation uses separate encoder and decoder budgets. Hosted chat reserves space for output. [Groq chat API](https://console.groq.com/docs/api-reference)

## API and notebook

```shell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs). `GET /health` reports readiness after initialization. `POST /api/v1/retrieve` returns source metadata and similarity. `POST /api/v1/ask` accepts a body such as `{"question":"What is the meal limit?","mode":"ask"}`. Status values are `answered`, `partially_answered`, `insufficient_evidence` and `conflicting_evidence`. The retrieval endpoint does not assemble a prompt, so its inclusion flags are false.

Open [hrBot.ipynb](hrBot.ipynb) in a Jupyter-compatible editor using the project virtual environment. It initializes one pipeline and runs three questions. For a service serving real employees, implement authentication, document-level access control before retrieval, private storage, retention policies and reviewed provider handling before deployment.

## Tests and evaluation

After removing an example label that FLAN copied and accepting a terminal period, the revised pipeline returned the expected status on all 11 fictional questions. It retrieved every annotated source at top three and correctly refused all four unsupported questions. The same questions informed this correction, so this is a regression result. [Revised run](evaluation/results/revised.json)

```powershell
python -m pytest -q -m "not models"
$env:POLICYLENS_MODEL_TESTS = "1"
python -m pytest -q
$env:POLICYLENS_TOP_K = "3"
python -m evaluation.run --calibration evaluation/calibration.json --baseline-model sentence-transformers/all-MiniLM-L6-v2 --out evaluation/runs/report.json
```

The comparison uses the same passages and questions, with the original English encoder and unfiltered dense ranking as a retrieval baseline. It isolates a retrieval configuration comparison rather than re-running the original notebook's generation. Calibration selects the best passage-level F1 on six separate development questions. The runner rejects exact normalized question overlap between the calibration and evaluation sets; paraphrased duplicates still require manual review. The test fixture has 11 questions and six fictional documents. Ground-truth snippets are checked against the source text before scoring.

| Metric | Original encoder baseline | Multilingual pipeline |
| --- | ---: | ---: |
| Recall@3 on 7 annotated questions | 0.929 | 1.000 |
| Precision@3 | 0.381 | 0.429 |
| MRR@3 | 0.929 | 0.929 |
| Hit rate@3 | 1.000 | 1.000 |

In the first CPU run, the selected threshold was 0.35. The complete pipeline produced the expected status on 6/11 cases, correctly refused all four unsupported questions and falsely refused five of seven answerable cases. Both non-refusal responses cited included passages. The annotated exception was missed. Mean end-to-end latency was 0.87 seconds with warmed models. [Per-question evidence, model revisions, metrics and timing](evaluation/results/initial.json)

Exact reference coverage and cited-source relevance are proxies. Real HR correctness, semantic faithfulness and usefulness require independent review with authorized, annotated policies. These fixtures do not establish a general advantage for either encoder. Compare hybrid retrieval, embedding models and thresholds on held-out internal cases before enabling them. The original repository supplied neither a policy corpus nor `jeu_evaluation.json`.

## Repository guide

| Location | Contents |
| --- | --- |
| [app](app/) | Configuration, ingestion, splitting, encoding, FAISS storage, retrieval, generation, guardrails, CLI and API |
| [evaluation](evaluation/) | Fictional policies, calibration questions, test annotations, metric implementations and reports |
| [tests](tests/) | Offline component tests, API integration and opt-in model tests |
| [hrBot.ipynb](hrBot.ipynb) | Educational walkthrough |
| `documents/`, `storage/` | Ignored local policy inputs and generated artifacts |

## Prototype audit and roadmap

The initial notebook rebuilt its index in ten cells, flattened PDF pages, split by character count and discarded later candidates after one exceeded its context budget. It silently truncated prompts, ranked some documents by usage, asked for fixed numbers of exceptions and performed two generations in three helpers. News framing, paper translation and personal-memory experiments are preserved in the original Git revision `52dc626`. They were removed from the HR execution path.

Priorities are reducing false refusals, handling bilingual paraphrases with independently checked support, broader conflict evaluation, reviewed HR annotations and document-level authorization.

**Author** — [Mohammed Oughlane](https://github.com/Oumohgh)
