# BugNarrator — Input-Output Specification (Phase 1, Step 1)

## 1. Problem Formulation
BugNarrator is a decoder-only Transformer (NanoGPT-style) trained on supervised next-token prediction to transform an informal, unstructured software bug description into a standardized 7-field software bug report:

```text
Informal Bug Description  -->  Structured Software Bug Report
```

## 2. Training Sequence Format
Every training example is serialized into a single sequence delimited by special control tokens:

```text
<BUG>
{raw_bug}

<REPORT>
{structured_report}
<EOS>
```

During training (Phase 2 & 4), cross-entropy loss is masked (`ignore_index = -100`) on all tokens up to and including `<REPORT>\n`, as well as `<PAD>` tokens, so the model optimizes exclusively for generating the structured report and its `<EOS>` stop token.

## 3. Canonical 7-Field Report Template
Every target report MUST contain these exact 7 headings in this exact order, with consistent casing and colons:

```text
Title: <concise one-line summary>
Description: <clear 1-3 sentence problem statement>
Steps to Reproduce:
1. <step 1>
2. <step 2>
...
Expected Result: <what should happen>
Actual Result: <what actually happens>
Environment: <OS, browser, app, or version mentioned in input — or "Not specified">
Severity: Needs Review
```

## 4. Mandatory vs. Optional Fields & Missing-Information Policy
| Field | Status | Rule when absent from raw input |
| --- | --- | --- |
| `Title` | Mandatory | Synthesized directly from the reported failure |
| `Description` | Mandatory | Clear restatement of the reported issue without adding new facts |
| `Steps to Reproduce` | Mandatory | Numbered list (`1.`, `2.`, ...) if steps exist; otherwise `Not specified` |
| `Expected Result` | Mandatory | Stated expected behavior if present/clear; otherwise `Not specified` |
| `Actual Result` | Mandatory | Observed faulty behavior from the input |
| `Environment` | Mandatory | Only OS/browser/app/version explicitly stated in input; otherwise `Not specified` |
| `Severity` | Mandatory | Always `Needs Review` unless explicitly justified by input evidence |

## 5. Anti-Hallucination & Validity Rules
A generated or training report is **valid** only if:
1. All 7 canonical headings appear once in exact order.
2. No field value is empty.
3. `Environment` does not introduce an OS, browser, or version absent from `raw_bug`.
4. `Severity` defaults to `Needs Review` rather than guessing `Critical`/`Blocker` without evidence.
5. No personal data, credentials, tokens, or raw URLs/stack-trace dumps remain in `raw_bug` or `structured_report`.

## 6. Dataset Schema (`raw_data.csv`, `cleaned_data.csv`, `train.csv`, `val.csv`, `test.csv`)
| Column | Type | Description |
| --- | --- | --- |
| `id` | string | Unique example identifier (e.g. `vscode_12345`, `firefox_67890`) |
| `source_project` | string | Upstream GitBugs project (`ms_vscode_bugs`, `firefox`, etc.) |
| `raw_bug` | string | Informal, unstructured bug description (model input) |
| `structured_report` | string | Canonical 7-field bug report (model target) |
