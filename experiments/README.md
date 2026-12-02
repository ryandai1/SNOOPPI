# Experiment index

[Repository overview](../README.md) · [Methods and guides](../docs/README.md)

## Completed benchmarks

| Record | What was run | Where to start |
| --- | --- | --- |
| **November 2, 2026** · latest | 45 classifier fits across ProtT5, ESM-2, and ESM-C, with three training seeds on one cluster-disjoint split | [Findings and reproduction guide](reproducibility_20261102/README.md) · [Portable results notebook](reproducibility_20261102/01_results.ipynb) |
| **October 30, 2026** · original cluster-disjoint run | 15 matched classifier fits at seed 44, with a source audit, model comparisons, and saved training histories | [Results](cluster_disjoint/RESULTS.md) · [Protocol and executed notebooks](cluster_disjoint/README.md) |
| **Original pair-row experiments** | ProtT5, ESM-2, and ESM-C MLP workflows on the historical shared CSVs | [Colab notebook guide](../notebooks/README.md) |

Each run's report gives its evaluated pairs, metrics, and limitations. The cluster-disjoint benchmark uses a different evaluation cohort from the original pair-row experiments. The November review repeats the cluster-disjoint comparison across training seeds. It uses the same test set for all three seeds.

## Reading results or rerunning training

- **Open the aggregate results.** The November results notebook reads the checked-in metrics and saved verification summaries. A local clone supplies its input tables.
- **Retrain or recheck individual predictions.** The [November reproduction guide](reproducibility_20261102/README.md#run-the-notebooks) lists the private splits, caches, and artifacts needed for that work.
- **Interpret the results.** Macro-AP averages positive and negative average precision. The November comparison is exploratory. The original source pool included previously evaluated rows, and one interaction component contains 68% of the test pairs. [Metric definitions](../notebooks/README.md#reading-the-metrics) · [November limitations](reproducibility_20261102/README.md#interpretation-limits)

## Preparation records and drafts

| Record | Scope |
| --- | --- |
| [October 29 cluster-disjoint preparation](cluster_disjoint_v1/README.md) | Protocol implementation, synthetic checks, and a partial source audit |
| [October 29 MMseqs2 preparation](mmseqs2_benchmark/README.md) | A separate split preparation workflow and synthetic tests |
| [Draft workflows](../drafting_code/README.md) | Exploratory work on calibration, architectures, mutation and interface analysis, and unresolved-pair review |

The next evaluation question is whether a fixed scorer can improve a shortlist on independent, experimentally characterized pairs. The completed benchmarks establish retrospective classification performance on their recorded cohorts.
