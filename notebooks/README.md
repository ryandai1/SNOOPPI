# Historical Colab notebooks

[Repository overview](../README.md) · [Latest results](../experiments/reproducibility_20261102/README.md) · [Reproducibility notes](../docs/reference/reproducibility.md)

These are the original pair-row experiment workflows. The checked-in versions contain source cells with saved outputs cleared. The [experiment index](../experiments/README.md) points to the later cluster-disjoint runs with executed records and aggregate results.

## Notebook order

| Notebook | Role |
| --- | --- |
| [01 — ProtT5 predictor](01_prott5_predictor.ipynb) | Load labeled pairs, create shared partitions if needed, compute embeddings, and fit the classifier |
| [02 — ESM-2 benchmark](02_esm2_benchmark.ipynb) | Reuse the shared partitions and evaluate the ESM-2 representation |
| [03 — ESM-C benchmark](03_esmc_benchmark.ipynb) | Reuse the shared partitions, audit raw overlaps, and support cache and epoch recovery |

## Running the experiments

1. Use a fresh GPU Colab runtime for each encoder and follow that notebook's dependency setup. ESM-2 uses Hugging Face Transformers. ESM-C uses EvolutionaryScale's `esm` package with its own version constraints.
2. Mount Drive and verify the mount before writing. The default experiment directory is `/content/drive/MyDrive/SNOOPPI`.
3. Reuse the original partition CSVs if available. Notebook 01 creates them when missing. Its updated ProtT5 path rebuilds embeddings with broad normalization and writes to a separate run directory. Pin the source dataset revision when reconstructing a split.
4. For the documented single-seed ProtT5 run, execute sections 03–08 and 10–12. Section 09 contains an earlier training loop. Section 03 needs the `datasets` package, which can be installed using the setup cell in section 01. Sections 01–02 and 13–17 contain exploration, diagnostics, and optional recovery or export.
5. Follow the numbered core sections in notebooks 02 and 03 using the same three CSVs. Check cache and checkpoint paths before running or resuming. Preserved cells can overwrite existing artifacts.
6. Record split hashes, dataset and model revisions, resolved dependencies, and configuration. Compare scores on identical evaluated pairs using the same metric definitions.

### Shared input files

Paths are relative to the Drive experiment directory.

| File | Purpose |
| --- | --- |
| `splits/train.csv` | Fit the classifier |
| `splits/validation.csv` | Select checkpoints and classification thresholds |
| `splits/test.csv` | Evaluate the selected classifier |

The required columns are `Partner_A_sequence`, `Partner_B_sequence`, and a binary `label`. The benchmark loaders can derive labels from `SNOOPPI_final_label` and give existing numeric labels precedence.

## Methods represented by the code

The original workflow uses labeled positive and negative pairs. When it creates partitions, it stratifies pair rows at approximately 80/10/10 with seed 44. Related proteins can occur in multiple partitions. The ESM-C notebook reports raw overlap and continues when it issues a pair-overlap warning.

| Property | ProtT5 | ESM-2 | ESM-C |
| --- | --- | --- | --- |
| Encoder | `Rostlab/prot_t5_xl_half_uniref50-enc` | `facebook/esm2_t33_650M_UR50D` | `esmc_600m` |
| Protein embedding width | 1,024 | 1,280 | 1,152 |
| Pair feature width | 3,072 | 3,840 | 3,456 |
| Mean pooling | Excludes padding and final EOS | Excludes BOS, EOS, and padding | Uses explicit residue positions, including `X`, and excludes special tokens and padding |

The main notebooks uppercase sequences, remove literal spaces, replace characters outside the 20 canonical amino-acid letters with `X`, and limit inputs to 1,024 residues. The [normalization ablations](ablations/README.md) preserve the original narrow rule and explain cache compatibility.

For frozen embeddings `a` and `b`, the pair representation concatenates `a + b`, `abs(a - b)`, and `a * b`. The MLP uses hidden widths 512, 512, and 256 with ReLU and dropout 0.1. The original training configuration uses batch size 1,024, AdamW with learning rate and weight decay of 1e-4, and binary cross-entropy with positive-class weight `pos_weight = n_negative / n_positive` computed from training counts. Training runs up to 50 epochs with patience 10. The first layer's parameter count varies with the encoder's feature width.

Validation macro-AP selects the checkpoint. Validation macro-F1 selects the threshold over 181 values between 0.05 and 0.95. The test split evaluates those selections.

## Reading the metrics

- **AUROC** measures ranking discrimination.
- **Positive AP** measures average precision for label 1. Its prevalence baseline is the positive-class fraction.
- **Negative AP** computes the same metric after reversing the labels and scores.
- **Macro-AP** averages positive and negative AP.
- **Macro-F1** averages the two class F1 scores at the validation-selected threshold.

Read metrics alongside class counts, evaluation cohort, and threshold policy. A sigmoid output is a ranking score here. Interpreting it as a probability or a binding-affinity estimate would require separate evidence.

## Reproducibility and validation

The [cleanup manifest](../docs/cleanup_manifest.json) records source hashes, ordered code-cell hashes, and old-to-new cell mappings. From the repository root, run `python scripts/validate_notebooks.py` with `nbformat` installed to check notebook structure, Python syntax, and code-cell preservation where applicable. This is a local format and preservation check. Scientific replay requires the original inputs and runtime.

For cache behavior, checkpoint recovery, and limitations, read the [historical reproducibility notes](../docs/reference/reproducibility.md). For further split audits and cached-embedding comparisons, read the [draft workflows](../drafting_code/README.md).
