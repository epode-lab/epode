# Experiment records

One JSON file per run that a published number comes from, in the format of
[`epode.experiment/1`](../specs/experiment-record.md). This page is written by
[`tools/experiments/index.py`](../tools/experiments/index.py); CI checks that it is current and that every record follows
the [schema](../specs/schemas/experiment-1.schema.json).

## Records

| Record | Kind | Status | Results (class) | Code |
|---|---|---|---|---|
| (none yet) | | | | |

## Rows of the main result tables

Each row of the two result tables in the [README](../README.md) should name the record of the run its numbers come
from (roadmap item R4). A row without one is documented only in the place given here.

| Table | Model | Record |
|---|---|---|
| Results | Note 0.5B | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Results | Verse 1B | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Results | Canto 3.3B | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Results | Saga 7B | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Results | Odyssey 15B (in training) | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Post-trained models | Note 0.5B Instruct | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Post-trained models | Verse 1B Instruct | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Post-trained models | Canto 3.3B Instruct | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |
| Post-trained models | Saga 7B Instruct | none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the technical report |

Records written by a run that is repeated in CI, such as [Tiny Epode](../tiny/README.md), are kept in that run's
output (`tiny_run/experiments/`) and in the CI artifacts, not here: they change with every run of the code.
