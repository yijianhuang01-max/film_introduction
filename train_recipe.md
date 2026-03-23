# Train Recipe Design

## Goal

Run one experiment at a time for the 15 planned settings:

- 5 backbones: `MF`, `RNN`, `LSTM`, `SASRec`, `BERT4Rec`
- 3 parameter budgets: `low`, `medium`, `high`

Total planned experiments: `5 * 3 = 15`.

## CLI

Run:

```bash
python train_recipe.py --model {model_name} --model_size {low|medium|high} --batch_size {batch_size} --fixed_epochs {fixed_epochs} --max_epochs {max_epochs} --learning_rate {learning_rate}
```

Examples:

```bash
python train_recipe.py --model RNN --model_size low --batch_size 4096 --fixed_epochs 20 --max_epochs 30 --learning_rate 0.002
python train_recipe.py --model BERT4Rec --model_size high --batch_size 2048 --fixed_epochs 50 --max_epochs 100 --learning_rate 0.001
```

## Parameter Budgeting

The recipe chooses architecture hyperparameters automatically to match the requested parameter scale.

Approximate entity counts used by the selector:

- users: about `200,948`
- movies: about `87,585`

Target parameter budgets:

- `low`: about `4M`
- `medium`: about `8M`
- `high`: about `16M`

## Modeling Changes

- genre modeling has been removed from the training path
- all models now train only on ranking objectives
- `MF` uses popularity-debiased BPR sampling to reduce domination by head movies
- `RNN`, `LSTM`, `SASRec`, and `BERT4Rec` use:
  - time-aware hard negatives from locally popular movies
  - debiasing weights for globally and locally over-exposed movies

## Training Strategy

- always use full cleaned dataset: `small_dataset=false`
- adaptive stage training is enabled
- fixed training phase: `fixed_epochs=50`
- continuation stage size: `stage_epochs=3`
- continuation rule:
  - first complete the fixed phase
  - compute `initial_stage_drop` from the last fixed stage
  - continue only if:
    - `current_stage_drop > 0.9 * initial_stage_drop`
    - `current_stage_drop > min_delta`
- `min_delta=0.0015`
- safety cap: `max_epochs=100`

## Evaluation

Evaluation now uses full-candidate ranking:

- for each evaluated user, rank the held-out positives against the full movie candidate pool after removing the user's seen training items
- report:
  - `Logistic Loss`
  - `Precision@10`
  - `Recall@10`
  - `NDCG@10`

To keep runtime bounded on very large datasets, full-candidate evaluation uses a deterministic user cap.

## Outputs

For each run label

```text
{model_name}_{low|medium|high}_{batch_size}_fe{fixed_epochs}_me{max_epochs}_lr{learning_rate}
```

the script writes:

- model artifact:
  - `models/{run_label}.pkl` for `MF`
  - `models/{run_label}.pth` for neural backbones
- loss figure:
  - `outputs/output_imgs/{run_label}_loss.png`
- text report:
  - `outputs/reports/{run_label}_report.txt`

## Binary Dataset Cache

Training now uses two binary cache layers:

- cleaned dataset:
  - `dataset_cleaned/{model_name}_dataset.pt`
- generated train dataset:
  - `train_dataset/{model_name}_train.pt`
- generated test dataset:
  - `test_dataset/{model_name}_test.pt`

Behavior:

- if a legacy cleaned CSV exists but the binary cleaned dataset does not, the system loads the CSV once and converts it to `.pt`
- if the generated `.pt` train/test pair already exists and is compatible with the current backbone settings, training reuses it directly
- if either generated file is missing, older than the corresponding cleaned dataset, or incompatible with the current sequence length, the system regenerates the pair automatically

This removes repeated CSV parsing from the training path. The speedup comes from lower CPU I/O and lower Python parsing overhead; GPU execution still happens during model training rather than during file loading.

## Reusing Cleaned Datasets

Yes. If the corresponding file already exists in `dataset_cleaned/`, the training entrypoint reuses it directly and skips preprocessing.

Examples:

- `dataset_cleaned/MF_dataset.pt`
- `dataset_cleaned/RNN_dataset.pt`
- `dataset_cleaned/LSTM_dataset.pt`
- `dataset_cleaned/SASRec_dataset.pt`
- `dataset_cleaned/BERT4Rec_dataset.pt`

You should regenerate a cleaned dataset only if:

- the raw source data changed
- the preprocessing logic for that model changed

The training and evaluation refactors in this task do not require regenerating the old cleaned datasets.

The same idea now applies to `train_dataset/` and `test_dataset/`: you can reuse those `.pt` files too, as long as the cleaned dataset and the sequence-length-related model settings have not changed.
