# Supervised training

Run this command from `backend/` after preparing the dataset described in
[the data guide](../docs/MODEL_TRAINING_AND_DATA.md).

```bash
python -m app.cli.train_external --config config/external_training.yaml
```

The [loader](app/training/external_samples.py) reads shards into a bounded replay
buffer. It filters invalid targets and non-finite states, then assigns equivalent
positions to the same training or validation split. The split ignores move counters.
Legacy samples lack game IDs, so positions from one game can appear in both splits.

The [training loop](app/training/train_external.py) keeps optimizer state between
iterations. It writes `external_latest_checkpoint.pth` for resuming training and
selects `external_best_model.pth` by validation loss. The validation fingerprint
and loss coefficients determine whether two runs are comparable.

Before promoting a checkpoint to the web app, compare its moves under the same
search budget. A lower validation loss alone does not establish stronger play.
