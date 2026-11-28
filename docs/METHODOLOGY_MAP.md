# Methodology map from the paper

## RQ1 — Replication
- AfroXLMR-large classifier
- learning rate 1e-5; weight decay 0.01
- max length 512; effective batch size 32 (8 x gradient accumulation 4)
- up to 8 epochs; early stopping on validation F1, patience 2
- fp32; seeds 42, 1, 7, 123
- paper reports mean test F1 0.992 with standard deviation 0.005

## RQ2 — False-positive analysis
- Seed-42 checkpoint
- Compare eight false-positive Human articles with correctly classified Human articles
- Features include digit fraction and hooked-consonant density per 1,000 characters
- Two native-speaker reviewers independently judged naturalness and register

## RQ3 — Cross-generator transfer
- 260 generated articles per generator, paired with test Human headlines
- Aya-Expanse 8B, Llama 3.1 8B Instruct, Qwen 3 8B, Gemma 4 E4B, Gemma 4 E2B, NLLB-200 distilled 600M round-trip
- vLLM; bf16; temperature 0.8; top-p 0.95
- Headline inputs repaired with ftfy for cross-generator generation

## Contamination checks
- 13-gram overlap and longest common token substring
- Re-evaluate after dropping generated articles sharing any 13-gram with paired source
- 15 samples for each of 40 headlines per local generator; token edit distance threshold 0.05

## Important caveats
- Paper says original scripts, checkpoint hashes and cross-generator CSVs would be released on publication. Verify whether that release is available before treating this repository as a reproduction.
- The paper does not specify every implementation detail in the text (e.g. exact split manifest, exact checkpoint identifier/revision). Do not silently fill these gaps.
- Training was run on an RTX 3090 24 GB and 64 GB RAM. This is substantially more compute than a low-memory laptop.
