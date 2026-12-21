# Grounded Answer Checker

A claim-level grounding checker for comparing an AI-generated answer with a supplied reference document. It supports two clearly labelled modes:

- `fallback` (default): deterministic lexical retrieval and transparent rules; requires only Python's standard library.
- `semantic`: local Sentence-Transformer retrieval plus local cross-encoder Natural Language Inference (NLI); requires the optional open-source dependencies in `requirements.txt`.

Both modes return exactly one verdict per claim:

- `SUPPORTED`: the reference directly contains the claim or clearly contains its key terms and stated values.
- `UNSUPPORTED`: no sufficiently relevant passage supports the claim, or an explicit conflict is found.
- `UNCERTAIN`: a relevant passage supports only part of the claim.

Every result contains the original claim, an actual passage from the reference, its passage ID, explanation, and mode. Semantic results additionally expose raw retrieval/NLI values when available; these are model outputs, not calibrated factual-confidence scores. No paid API, API key, hosted database, or cloud inference service is used.

## Architecture

```text
answer ──> claim extraction ─┐
                             ├─> fallback lexical matching + rules ─> verdict
reference ─> passage splitter ┘

semantic mode: passages ─> MiniLM embeddings ─> top-k evidence ─> local NLI ─> verdict
```

Semantic mode uses `sentence-transformers/all-MiniLM-L6-v2` for local retrieval and `cross-encoder/nli-deberta-v3-small` for local entailment, contradiction, or neutral inference. Similarity alone never produces `SUPPORTED`: NLI must establish entailment and deterministic contradiction, modality, number/date, negation, and relationship checks can override it.

## Installation (Windows PowerShell)

Fallback mode needs Python 3.10 or later only:

```powershell
python --version
```

For local semantic mode, create a virtual environment and install the pinned open-source dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first semantic run downloads public model weights into the local Hugging Face cache. It needs internet access only for that initial download and suitable local disk/RAM for PyTorch and the models. Later runs use the local cache when available.

## Run the checker

Inputs must be UTF-8 `.txt`, `.md`, or `.markdown` files.

```powershell
python cli.py --reference examples/reference.md --answer examples/supported_answer.txt
python cli.py --reference examples/reference.md --answer examples/supported_answer.txt --format json
python cli.py --reference examples/reference.md --answer examples/supported_answer.txt --mode semantic
```

Text output includes one block per claim. JSON output is a list of objects with `claim`, `verdict`, `evidence`, `evidence_id`, `reason`, and `mode` fields. Semantic output includes raw retrieval/NLI values where available.

Semantic thresholds are configurable:

```powershell
python cli.py --reference reference.md --answer answer.txt --mode semantic --top-k 3 --retrieval-threshold 0.30 --entailment-threshold 0.60
```

If semantic dependencies or local models cannot load, semantic mode exits clearly; it never silently reports a fallback answer as semantic. Use `--mode fallback` intentionally when the optional dependencies are unavailable.

## Included examples

All examples use `examples/reference.md`.

```powershell
# Fully supported
python cli.py --reference examples/reference.md --answer examples/supported_answer.txt

# Unsupported: conflicts with the reference date and volunteer count
python cli.py --reference examples/reference.md --answer examples/unsupported_answer.txt

# Partially supported, reported as UNCERTAIN
python cli.py --reference examples/reference.md --answer examples/partially_supported_answer.txt
```

The partially supported example has the correct launch month and year but adds an ungrounded claim about local schools. Since it overlaps strongly without being fully established, it is `UNCERTAIN`.

## Design decisions

### Claim extraction

`extract_claims` first splits on sentence-ending punctuation. It then splits a sentence on `and`, `but`, or `;` only when each side looks like an independent factual clause (at least two content tokens and a basic verb). This intentionally handles straightforward statements without pretending to be a full grammatical parser.

### Reference passages and retrieval

`extract_passages` removes simple Markdown presentation syntax (including headings) and sentence-splits each paragraph to keep returned evidence focused. Fallback mode scores passages by normalized token overlap. Semantic mode separately retrieves top-k passages from locally generated MiniLM embeddings.

### Verdicts and contradiction rules

A direct normalized text match, or complete claim-token coverage with at least two matching key tokens, is `SUPPORTED`. A passage with at least 40% coverage but missing material claim terms is `UNCERTAIN`. Otherwise it is `UNSUPPORTED`. Requiring complete lexical coverage prevents an added qualifier from being reported as fully grounded.

Before applying those thresholds, the selected relevant passage is checked for narrow, explicit conflicts:

- different four-digit years or different named months;
- different non-year numeric values;
- a negation appearing in one statement but not the other;
- an explicitly uncertain source statement (`may`, `might`, or `could`) made definite by the claim;
- a small fixed list of opposite status terms, such as `launched` versus `cancelled`.

An explicit conflict returns `UNSUPPORTED`. These rules are intentionally inspectable and conservative.

Before a fully covered lexical match is reported as `SUPPORTED`, the checker also performs a relationship-binding guard for coordinated facts. Directly contained claims remain `SUPPORTED`; otherwise, if a reference sentence contains all claim terms only by combining separate clauses while no one clause contains the entire claim, the result is `UNCERTAIN`. For example, “offices in India” plus “50 employees in the USA” does not establish “50 employees in India.” Semantic mode applies the same guard before accepting model entailment.

## Tests

Run the unit test suite from the project root. It uses controlled fake semantic backends and never downloads models:

```powershell
python -m unittest discover -v
```

The tests cover supported, unsupported, paraphrase, and partially supported claims; Markdown cleanup; basic compound splitting; conflicting dates, numbers, negation, modality, and entity relationships; missing/invalid inputs; fallback identification; semantic inference errors; JSON; and CLI error behavior.

The optional real-model smoke test is skipped unless explicitly requested after installing dependencies:

```powershell
$env:RUN_SEMANTIC_SMOKE = "1"
python -m unittest tests.test_semantic_smoke -v
```

## Evaluation

`evaluation/cases.json` is a small labelled development dataset, not a benchmark. It includes support, contradiction, partial evidence, modality, relationship binding, and a paraphrase target.

```powershell
python evaluate.py --dataset evaluation/cases.json
```

The script evaluates fallback predictions and reports actual accuracy, per-verdict precision/recall, a confusion matrix, false positives, and incorrect cases. Semantic performance is not claimed unless semantic mode is installed and evaluated separately.

## Limitations

- Semantic mode needs compatible local PyTorch/model dependencies and a first-time public-model download. It is optional and not run by ordinary unit tests.
- Retrieval/NLI values are uncalibrated model outputs, not probabilities of factual truth.
- Fallback is lexical and can miss paraphrases; semantic retrieval and NLI can still make errors.
- The conjunction splitter is a simple heuristic and is not reliable for complex grammar, lists, or every pronoun reference.
- Date handling is limited to named months and four-digit years; number handling is limited to digits.
- Negation and opposite-status detection can only catch the explicit patterns implemented in `checker.py`.
- The coordinated-clause relationship guard is intentionally conservative and only handles explicit `and`, `but`, or semicolon boundaries. It cannot resolve every relationship in nested clauses, lists, pronouns, or unstructured prose; it may return `UNCERTAIN` when a human could safely infer a relationship.
- Semantic mode returns top-k combined evidence but does not guarantee robust multi-hop reasoning or entity resolution across long documents.
- It does not read tables, images, PDFs, DOCX files, or infer unstated facts.
- For a wholly unrelated claim, the report shows the closest available reference passage (or no passage for an empty reference) and explicitly says that it is not supporting evidence.

## Production improvements

A production system would add stronger document parsing, entity/date/number extraction, held-out retrieval/NLI evaluation, model calibration, robust multi-hop reasoning, model versioning, and reviewer workflows. Those enhancements are intentionally excluded here to keep the assignment inspectable and focused.
