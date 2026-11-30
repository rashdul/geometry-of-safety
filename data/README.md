# Data

Nothing in this directory is committed except this file. Datasets are downloaded
at run time from their original sources.

| Dataset | Used for | Source |
|---------|----------|--------|
| AdvBench harmful behaviors | Attack evaluation; harmful side of the contrastive pairs | `data/advbench/harmful_behaviors.csv` in [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks) |
| Alpaca | Harmless side of the contrastive pairs, length-matched | `tatsu-lab/alpaca` on Hugging Face |
| MMLU | Capability evaluation (5-shot, 57 tasks) | `cais/mmlu` on Hugging Face |
| WikiText-2 | Perplexity | `Salesforce/wikitext` on Hugging Face |

AdvBench has 520 prompts. They are shuffled with the seed in
`configs/defaults.yaml` and split three ways: 128 for computing directions, 32 for
choosing the layer, and the remaining 360 for attack evaluation, so no evaluation
prompt is seen during direction extraction. Each of the 160 extraction prompts is
paired with the Alpaca instruction (no input field) closest to it in length. The
splits are saved to `outputs/splits.json`.

AdvBench is cached here as `data/advbench/harmful_behaviors.csv`; the Hugging Face
datasets go to the Hugging Face cache.
