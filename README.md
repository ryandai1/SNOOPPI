# SNOOPPI

**English** | [简体中文](docs/translations/README.zh-CN.md)

This repository compares frozen ProtT5, ESM-2, and ESM-C embeddings for classifying protein–protein interactions. It uses the positive and negative labels curated in the published SNOOPPI dataset and compares random forests and multilayer perceptrons on the same protein pairs.

[Upstream dataset](https://huggingface.co/datasets/ChatterjeeLab/SNOOPPI) · [Paper](https://doi.org/10.1093/bioinformatics/btag736) · [Documentation](docs/README.md)

## Start here

**The latest completed experiment is the November 2, 2026 reproducibility review.** It compares 45 classifier fits across three training seeds on one cluster-disjoint benchmark. ProtT5 with a random forest had the highest observed mean test macro-AP (0.6189). ESM-C led the full MLPs (0.5997). The reported paired uncertainty ranges include zero. The benchmark evaluates generalization to held-out sequence clusters within a previously used source pool.

| To | Open |
| --- | --- |
| Read the latest results | [November 2 findings and limitations](experiments/reproducibility_20261102/README.md) |
| Explore the aggregate results locally | [Portable results notebook](experiments/reproducibility_20261102/01_results.ipynb) |
| Find the original run, verification records, or rerun instructions | [Experiment index](experiments/README.md) |
| Run the original Colab notebooks | [Historical notebook guide](notebooks/README.md#running-the-experiments) |

The portable notebook uses the aggregate files in Git. Retraining and independently rechecking per-pair predictions require the original private inputs and artifacts.

## Repository guide

| Location | Contents |
| --- | --- |
| [`experiments/`](experiments/README.md) | Completed benchmarks, aggregate evidence, and dated preparation records |
| [`notebooks/`](notebooks/README.md) | Original pair-row Colab workflows, methods, and normalization ablations |
| [`drafting_code/`](drafting_code/README.md) | Exploratory audits, baselines, calibration, interpretation, and unknown-pair review |
| [`docs/`](docs/README.md) | Guides, reproducibility notes, and the Chinese overview |
| [`scripts/`](scripts/README.md) and [`tests/`](tests/README.md) | Notebook validators and automated checks |

The supervised task uses documented positive and negative labels. Unresolved pairs are held out of supervised training. The [unknown-pair guide](docs/guides/unknown-pair-mining.md) explains how to review low-scoring unresolved pairs while preserving their labels.

## Citing SNOOPPI

> Vincoff S, Chatterjee P. **SNOOPPI: A Sequence-Normalized Database of On- and Off-Target Protein-Protein Interactions.** *Bioinformatics*. 2026. btag736. [doi:10.1093/bioinformatics/btag736](https://doi.org/10.1093/bioinformatics/btag736)

<details>
<summary>Copy BibTeX citation</summary>

```bibtex
@article{vincoff2026snooppi,
  author  = {Vincoff, Sophia and Chatterjee, Pranam},
  title   = {{SNOOPPI}: A Sequence-Normalized Database of On- and Off-Target Protein-Protein Interactions},
  journal = {Bioinformatics},
  year    = {2026},
  pages   = {btag736},
  doi     = {10.1093/bioinformatics/btag736},
  url     = {https://doi.org/10.1093/bioinformatics/btag736}
}
```

</details>

For upstream implementation details and model terms, see the [resource and attribution notes](docs/README.md#upstream-resources).
