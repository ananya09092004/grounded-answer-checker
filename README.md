# Grounded Answer Checker

A small, deterministic Python checker that compares an AI-generated answer with a reference document. It uses only the Python standard library and supports plain-text and Markdown inputs.

The checker extracts simple factual claims, retrieves the reference passage with the most lexical overlap, and returns exactly one public verdict per claim:

- `SUPPORTED`: the reference directly contains the claim or clearly contains its key terms and stated values.
- `UNSUPPORTED`: no sufficiently relevant passage supports the claim, or an explicit conflict is found.
- `UNCERTAIN`: a relevant passage supports only part of the claim.

Every result contains the original claim, an actual passage from the reference, its passage ID, and an explanation. There are no confidence scores and no external AI services.

## Requirements and installation

Python 3.10 or later is sufficient. There are no packages to install.

```powershell
python --version
```

## Run the checker

Inputs must be UTF-8 `.txt`, `.md`, or `.markdown` files.

```powershell
python cli.py --reference examples/reference.md --answer examples/supported_answer.txt
python cli.py --reference examples/reference.md --answer examples/supported_answer.txt --format json
```

Text output includes one block per claim. JSON output is a list of objects with `claim`, `verdict`, `evidence`, `evidence_id`, and `reason` fields.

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

`extract_passages` removes simple Markdown presentation syntax (including headings) and sentence-splits each paragraph to keep returned evidence focused. `check_claim` scores each passage by the number and proportion of normalized non-stopword tokens shared with the claim, then uses the highest-scoring passage as evidence.

### Verdicts and contradiction rules

A direct normalized text match, or complete claim-token coverage with at least two matching key tokens, is `SUPPORTED`. A passage with at least 40% coverage but missing material claim terms is `UNCERTAIN`. Otherwise it is `UNSUPPORTED`. Requiring complete lexical coverage prevents an added qualifier from being reported as fully grounded.

Before applying those thresholds, the selected relevant passage is checked for narrow, explicit conflicts:

- different four-digit years or different named months;
- different non-year numeric values;
- a negation appearing in one statement but not the other;
- an explicitly uncertain source statement (`may`, `might`, or `could`) made definite by the claim;
- a small fixed list of opposite status terms, such as `launched` versus `cancelled`.

An explicit conflict returns `UNSUPPORTED`. These rules are intentionally inspectable and conservative.

Before a fully covered lexical match is reported as `SUPPORTED`, the checker also performs a relationship-binding guard for coordinated facts. Directly contained claims remain `SUPPORTED`; otherwise, if a reference sentence contains all claim terms only by combining separate clauses while no one clause contains the entire claim, the result is `UNCERTAIN`. For example, “offices in India” plus “50 employees in the USA” does not establish “50 employees in India.”

## Tests

Run the test suite from the project root:

```powershell
python -m unittest discover -v
```

The tests cover supported, unsupported, and partially supported claims; Markdown cleanup; basic compound splitting; conflicting dates, numbers, negation, and modal certainty; missing, empty, and malformed inputs; unsupported extensions; and CLI JSON/error behavior.

## Limitations

- This is lexical matching, not semantic understanding. Paraphrases with little shared vocabulary may be marked `UNCERTAIN` or `UNSUPPORTED`.
- The conjunction splitter is a simple heuristic and is not reliable for complex grammar, lists, or every pronoun reference.
- Date handling is limited to named months and four-digit years; number handling is limited to digits.
- Negation and opposite-status detection can only catch the explicit patterns implemented in `checker.py`.
- The coordinated-clause relationship guard is intentionally conservative and only handles explicit `and`, `but`, or semicolon boundaries. It cannot resolve every relationship in nested clauses, lists, pronouns, or unstructured prose; it may return `UNCERTAIN` when a human could safely infer a relationship.
- It does not combine evidence from multiple passages, resolve entities across a document, read tables/images/PDFs, or infer unstated facts.
- For a wholly unrelated claim, the report shows the closest available reference passage (or no passage for an empty reference) and explicitly says that it is not supporting evidence.

## Production improvements

A production system would add stronger document parsing, entity/date/number extraction, multi-passage retrieval, robust grammar parsing, calibrated local NLI models, labeled evaluation data, and reviewer workflows. Those enhancements are intentionally excluded here to keep the assignment transparent, deterministic, dependency-free, and achievable quickly.
