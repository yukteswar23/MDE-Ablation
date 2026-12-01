# Pre-implementation baseline record

Captured before creating this experiment directory.

## Git status

`git -c safe.directory=/home/ubuntu/mnt status --porcelain=v1 --untracked-files=all`
reported zero tracked files and the existing repository contents as untracked.
The pre-existing untracked paths included the root Markdown notes, `code/`,
`edge_report/`, `experiments/edge_depth/`, `logs/`, and the root SLURM scripts.
No pre-existing file was edited as part of this experiment.

## Existing experiment layout

```text
experiments/
└── edge_depth/
    ├── README.md
    ├── model.py
    ├── report.py
    ├── train.py
    ├── slurm_full.sh
    ├── slurm_one.sh
    ├── slurm_pilot.sh
    └── approaches/
        ├── aux/README.md
        ├── decoder/README.md
        ├── early/README.md
        ├── gated/README.md
        └── rgb/README.md
```

## Reusable interfaces inspected

- `code/depth.py`: `DepthList`, `split_train_items`, `eval_mask`, `metrics`,
  and `CFG`.
- `experiments/edge_depth/train.py`: probabilistic log-depth NLL,
  per-image evaluation, and warmed CPU latency measurement patterns.
- `experiments/edge_depth/model.py`: compact encoder-decoder sizing reference.

This experiment imports the existing dataset and metric utilities. The
recurrent model and its trainer are implemented independently here.
