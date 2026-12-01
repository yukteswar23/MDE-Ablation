# Recurrent probabilistic monocular depth

This isolated experiment tests whether shared recurrent refinement improves
probabilistic monocular depth estimation. It compares the same model with one
refinement step (`control`) and three shared ConvGRU refinement steps
(`recurrent`). Both predict log-depth mean and log-variance. They use the same
RGB input, encoder-decoder, loss, dataset split, checkpoint selection rule,
and evaluation protocol; the recurrent model performs more refinement compute.

The main protocol is the project's native-resolution NYU protocol: 240×320
input and evaluation, valid depth in 0.001–10 m, the existing NYU evaluation
crop, no flip test-time augmentation, and per-image metric averaging. The
scene-level validation split is made from the training list. Its manifest is
saved under the dedicated output root, so the dataset is never written.

## Files

- `model.py`: independent lightweight encoder-decoder and ConvGRU refinement.
- `depth_utils.py`: the local NYUv2 list reader, scene split, augmentation, and
  evaluation helpers used by this trainer. It keeps the experiment runnable
  without importing or changing another experiment's code.
- `train.py`: training, validation-based checkpoint selection, final test,
  uncertainty metrics, CPU latency, and JSON/CSV run records.
- `benchmark.py`: batch-1 CPU and allocated-GPU timing for completed
  checkpoints, MAC counts, test metrics, and CPU/GPU identity.
- `report.py`: merges test-run JSON and the newest matching benchmark JSON into
  the literature accuracy/runtime table, relative metric comparisons, and
  plots.
- `PAPER_COMPARISON.md`: cited NYU Depth v2 comparison and loss caveats.
- `LOSSES_AND_METRICS.md`: plain-language definitions of the training losses,
  accuracy/uncertainty metrics, literature objectives, and runtime fields.
- `presentation/PROJECT_TALK_DRAFT.md`: timed text draft for the shared
  project introduction, dataset, FastDepth baseline, and recurrent experiment.
- `slurm_one.sh`, `slurm_array.sh`: single-run and six-run (two variants ×
  three seeds) launchers.

## Completed probabilistic experiment and records

The committed run records are for the two completed variants only:

- `control`: one ConvGRU refinement update.
- `recurrent`: three updates using the same ConvGRU and prediction-head weights.

Both variants were trained with the probabilistic log-depth Gaussian NLL for
seeds 0, 1, and 2. No `l1_depth` runs are included. The six `best.pt` files
are the validation-selected checkpoints; adjacent JSON and CSV files contain
the run configuration, test metrics, and epoch history. `run_records/`
contains these artifacts, the 15081 sequential Slurm stdout/stderr, the three
captured cn03 benchmark outputs, and the final paper-comparison report with
its figures. The benchmark report records CPU 1-thread and 4-thread as well
as the allocated Plaksha GPU timings. These are copies of completed outputs;
the originals remain in the separate scratch experiment directory.

The result summary and visual comparison are in
`run_records/report_20261126T195444Z/paper_comparison.md` and its PNG figures.
The seed-level results are in `run_records/control_seed*/` and
`run_records/recurrent_seed*/`. No dataset files are included.

## Run on the cluster

Prepare the dedicated output and Slurm log directories, then submit the single
allocation launcher:

```bash
mkdir -p /scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/slurm_logs
sbatch experiments/recurrent_probabilistic/slurm_sequential.sh
```

The sequential launcher creates one Slurm job allocation and runs all six
variant/seed combinations inside it, one after another. Its requested wall time
is six hours. The separate `slurm_array.sh` remains available for clusters that
permit arrays.

The scripts expect the existing NYU dataset at
`/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/nyu`, with
`train.txt` and `test.txt`. Set `DATA_ROOT` when the dataset is elsewhere.
Outputs are fixed under
`/scratch/haridas.mahato.ug24/project/monocular_depth_estimation/recurrent_probabilistic/`.

For one run, set `VARIANT=control` or `VARIANT=recurrent`, `SEED`, and optionally
`EPOCHS`, then submit `slurm_one.sh`. Training is never launched by the source
creation or report commands.

After the training runs and benchmark job complete, generate the combined paper
comparison with:

```bash
python3 experiments/recurrent_probabilistic/report.py --objective probabilistic_nll
```

The command prints the timestamped output folder under the dedicated scratch
root. It contains `paper_comparison.md` (paper and local test accuracy, loss
objective, MACs, CPU/GPU runtime), `relative_paper_comparison.md` (RMSE and δ1
differences against every paper row), `comparison_with_papers.png`, and
`comparison_paper_runtime.png`, plus validation/test plots. The literature
timings are on TX2 and local timings are on the recorded Plaksha hardware, so
their hardware difference is shown in the report.

The literature accuracy figure compares test RMSE and δ1 for the project
variants against Eigen, Laina, Xian, and FastDepth. Parameters and MACs are
listed as table context only; the report does not plot accuracy against model
size. Runtime has its own figure.

For the loss-matched L1 runs and their own benchmark, use:

```bash
sbatch --export=ALL,OBJECTIVE=l1_depth experiments/recurrent_probabilistic/slurm_sequential.sh
sbatch --export=ALL,OBJECTIVE=l1_depth experiments/recurrent_probabilistic/slurm_benchmark.sh
python3 experiments/recurrent_probabilistic/report.py --objective l1_depth
```

Submit the benchmark only after its matching training checkpoints exist. Each
report run creates a new folder and preserves earlier reports.

## Plaksha CPU/GPU runtime benchmark

Run `slurm_benchmark.sh` once for each GPU GRES type you want to characterize.
The job benchmarks CPU at 1 and 4 threads on the allocated node, then GPU model
latency and host-to-device-plus-model latency. It records the actual GPU name,
visible memory, CPU model, PyTorch/CUDA versions, and timing percentiles. The
saved models are only loaded for inference; this script does not train. It
also writes a runtime plot comparing control and recurrent timings on that
host.

From this directory, the current 1g.24gb allocation can be measured with:

```bash
sbatch --partition=rtx --gres=gpu:1g.24gb:1 slurm_benchmark.sh
```

To measure H200 or 2g.48gb allocations, use the corresponding GRES and the
partition shown by `sinfo -N -o "%N %P %T %G"`. For example, if the H200 node is
in partition `general`:

```bash
sbatch --partition=general --gres=gpu:nvidia_h200_nvl:1 slurm_benchmark.sh
```

Run only one benchmark job at a time if required by the account QoS. Each run
creates a new timestamped directory under `benchmarks/`, preserving prior
measurements.

The uncertainty output is a Gaussian model in log-depth space. `exp(mu)` is
the median depth estimate and `exp(0.5 * log_var)` is log-depth standard
deviation. Coverage is reported empirically; no calibration claim is assumed.
