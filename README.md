# Hausa MGT Robustness — Research Code Starter

This repository is a **clean, newly written implementation scaffold** based on the methodology described in:

> Abubakar et al. (2026). *How Well Does It Generalize? A Robustness Study of Hausa Machine-Generated Text Detection.* Proceedings of the 10th Widening NLP Workshop, pp. 48–60.

It is not the original experimental code released by the paper authors. The paper states that scripts, checkpoint hashes, and cross-generator CSVs would be released on publication. This repository must not be represented as that release unless it is later reconciled with the authors' actual code.

## What is implemented here

- Hausa Unicode normalisation and hooked-consonant / digit-density features.
- Classification metrics and Wilson confidence intervals.
- 13-gram Jaccard overlap and longest common token substring.
- Normalised token edit distance for generation diversity.
- A configurable grouped split helper and an experiment configuration template.
- Unit tests for the implemented analysis utilities.

## What is not yet implemented / verified

- Exact original dataset column names, headline-group assignment, and split manifest.
- Exact Hugging Face model identifier and tokenizer revision used by the authors.
- Full training loop and the transformers 5.8.1 classifier-head workaround.
- Generator inference runs (vLLM), NLLB round-trip, and original experiment CSVs.
- Native-speaker annotations and original checkpoint files.

These require the original dataset, model/checkpoint details, and/or author-released artifacts. Do not invent missing details or claim reproduced paper results from this scaffold.

## Expected input schema

For the grouped split helper, a CSV must contain:
- `text`: article text
- `label`: binary label (0 = Human, 1 = AI)
- `headline_id`: shared identifier linking each Human/AI pair

If your dataset uses different column names, map them explicitly in your own script. The helper does not fetch or redistribute the dataset.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install -e .
```

## Quick example

```python
from hausa_mgt.text_features import article_features
from hausa_mgt.overlap import ngram_jaccard

print(article_features("Labarin Hausa mai ɗauke da 2026."))
print(ngram_jaccard("wannan labari ne", "wannan wani labari ne", n=3))
```

## Paper-referenced experimental settings

The paper reports AfroXLMR-large, learning rate `1e-5`, weight decay `0.01`, max sequence length `512`, per-device batch size `8`, gradient accumulation `4`, up to `8` epochs, early stopping patience `2`, fp32, and seeds `42, 1, 7, 123`.

These are recorded as reported settings, not a guarantee that this starter exactly reproduces the original training run. The paper's experiments used an Ubuntu 24.04 workstation with an RTX 3090 24 GB and 64 GB RAM. Full fine-tuning may not fit modest hardware.

## Reproducibility checklist

Before claiming a reproduction:
1. Obtain the exact Sani et al. (2025) dataset release and verify its licence/terms.
2. Obtain the authors' original split or establish the exact grouping and seed procedure.
3. Confirm the exact AfroXLMR-large model ID and revision.
4. Match tokenizer, library versions, precision, classifier-head initialisation, and early stopping.
5. Run all four seeds and compare against the paper's per-seed table.
6. Use the released cross-generator outputs/checkpoint where possible; otherwise label new generations as a fresh experiment.
7. Never include private articles, reviewer spreadsheets, credentials, or API keys.

## Contribution statement

Complete `docs/CONTRIBUTIONS.md` before submitting this repository. Distinguish:
- code written originally by you,
- code reconstructed from the published methods,
- code adapted from collaborators or public sources,
- experiments you personally ran and verified.
