# Documentation

[Repository overview](../README.md) · [Experiment index](../experiments/README.md) · [简体中文](translations/README.zh-CN.md)

## Guides

| Goal | Guide |
| --- | --- |
| Understand the latest benchmark | [November 2 findings, verification, and limitations](../experiments/reproducibility_20261102/README.md) |
| Run the historical Colab workflows | [Original notebooks and methods](../notebooks/README.md) |
| Audit splits or compare cached embeddings | [Draft experiment guide](guides/draft-experiments.md) |
| Understand the random forest and feature comparisons | [Random-forest baseline and ablation guide](guides/rf-baseline-and-ablations.md) |
| Review unresolved pairs | [Unknown-pair mining guide](guides/unknown-pair-mining.md) |

## Reference

- [Historical notebook reproducibility notes](reference/reproducibility.md)
- [Draft revision and validation record](reference/draft-revision-notes.md)
- [Notebook cleanup manifest](cleanup_manifest.json) with original hashes and cell mappings
- [Validation scripts](../scripts/README.md) and [regression tests](../tests/README.md)

## Upstream resources

- [SNOOPPI paper](https://doi.org/10.1093/bioinformatics/btag736), [earlier workshop version](https://openreview.net/forum?id=270Ej8S67w), [dataset](https://huggingface.co/datasets/ChatterjeeLab/SNOOPPI), and [upstream repository](https://github.com/sophievincoff/snooppi)
- [ProtT5 encoder](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc)
- [ESM-2 encoder](https://huggingface.co/facebook/esm2_t33_650M_UR50D) and [upstream ESM code](https://github.com/facebookresearch/esm)
- [ESM-C and EvolutionaryScale ESM](https://github.com/evolutionaryscale/esm)

Record the exact revisions used in a run and follow the upstream terms for third-party data and weights. A project-wide code license has yet to be selected.
