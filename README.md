# GP-FR-third: controlled sampling experiments

The root implementation provides four sampling-only GP experiment groups:

- A: uniform class-balanced sampling.
- B: difficulty-weighted candidates, followed by hardest-of-five selection.
- C: SPE-inspired fixed-width difficulty bins with scheduled bin quotas.
- D: SPL-inspired easy-to-hard eligible pools.

These are multiclass GP adaptations, not exact reproductions of
[SPE](https://arxiv.org/abs/1909.03500) or
[SPL](https://proceedings.neurips.cc/paper/2010/file/e57c6b956a6521b28495f2886ca0977a-Paper.pdf).
B retains the old tournament mechanism but uses the shared error-rate difficulty.

## Shared controls

Population 100; 50 generations and 10 evaluation processes by default; every individual is reevaluated each generation.
Each subset contains exactly 20 unique images from each of 10 classes. Generations 1-10
use identical uniform sampling across paired groups. Subsequently each class supplies
4 uniform exploration images plus 16 strategy images. A selects its other 16 uniformly.
A class with only 20 original images always supplies all of them.

Difficulty is the previous generation's OOF error rate, without min-max stretching or
historical accumulation. Unobserved images receive their observed class mean; wholly
unobserved classes receive zero. Confusion is still recorded but unused in sampling.
Fitness is fixed macro recall from stratified 5-fold OOF predictions in all groups.

Sampling/exploration/CV/genetic RNG streams are separated. A paired seed provides identical
initialization and warmup, and sampler-dependent RNG consumption does not shift CV seeds
or uniform exploration images. Final Hall-of-Fame members (up to 100) train on uniform
balanced subsets. Assignments depend only on run seed and member slot, remain shared
across groups, and do not change when a different member fails.

Final evaluation also uses `--num_processes` (default 10), with at most one worker
per ensemble member. Workers load the dataset once and process members independently.
No member progress output is added. Scores are summed in member order, so completion order does not change
voting arithmetic. `--num_processes 1` retains serial evaluation. Parallel feature matrices
use more RAM; the process count can be reduced without changing checkpoint configuration.

## Sampling schedules

C divides [0,1] error rates into five fixed-width bins per class. Bin weights are
`1/(mean_bin_error + alpha)`, where after warmup
`alpha = tan(pi/2 * (generation-warmup)/(total_generations-warmup))`.
The final generation uses equal weights across nonempty bins without computing an
infinite tangent. Capacity-constrained largest-remainder allocation distributes 16
strategy slots; insufficient buckets redistribute their unused quota. Within each
bucket images are uniform without replacement, not hardest-first.

D expands the easy eligible fraction linearly from 0.4 at generation 11 to 1 at
generation 40, then stays at 1. Eligible size per class is
`min(N_class, max(20, ceil(fraction*N_class)))`. Difficulty ties are randomly broken.
Select 16 uniformly from this pool after excluding the 4 exploration images.
The actual subset size stays fixed. These defaults are experiment choices, not
hyperparameters prescribed by the source papers.

## Run

Activate an environment containing the existing GP/image dependencies and supply the
existing datasets under data/. The batch files use PYTHON_EXE if set, otherwise python.
No training is started automatically by implementation or tests.

Pilot: CIFAR-10 (`cifar10`), A/B/C/D, paired seeds 1-5, 50 generations (20 runs):

```powershell
.\run_sampling_experiments.bat
```

Inspect commands without training:

```powershell
.\run_sampling_experiments.bat --dry_run --seeds 1
```

Run the groups separately using the four scripts in `run/`:

```powershell
.\run\A_uniform.bat
.\run\B_hard.bat
.\run\C_spe.bat
.\run\D_spl.bat
```

Each script defaults to CIFAR-10 (`cifar10`), seeds 1-5 and 50 generations, and accepts the same
options as the matrix runner. It selects only its own group, including when launched
from another working directory. For example:

```powershell
.\run\C_spe.bat --datasets SVHN EuroSAT --seeds 1 2 3 --skip_completed
.\run\D_spl.bat --dry_run --seeds 1
```

Press Ctrl+C once to stop the current launcher: its training process and all Pool
workers are terminated, and no later seed/group is started. On Windows a kill-on-close
Job Object contains the training tree; other launchers in other terminals are unaffected.
The runner exits with code 130. Checkpoints are replaced atomically, so interruption
during a save keeps the preceding complete generation. Rerun the same command to resume;
the unfinished generation is repeated. Override the default with `--num_processes 4`.

Formal experiment, two datasets and 30 seeds:

```powershell
python run_sampling_experiments.py --datasets SVHN EuroSAT --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 --skip_completed
```

Single group:

```powershell
python main.py --dataset cifar10 --sampling_group C --randomSeeds 1 --generations 50
```

Sensitivity runs must use a different output root:

```powershell
python run_sampling_experiments.py --warmup_generations 5 --output_root sampling_experiments_w5
```

run.bat [generation_count] launches the default four-group pilot. The matrix runner
also accepts --num_processes, --exploration_samples, --spe_bins, --spl_start_fraction,
--spl_full_generation and --ensemble_size. Direct main.py calls must run from this
project directory; the matrix runner sets its child working directory automatically.

## Outputs and resume

Each run lives under sampling_experiments/<dataset>/<A|B|C|D>/seed_<seed>/:

- checkpoint.pkl: version-5 checkpoint, RNG states and experiment signature.
- run.log: training and evaluation output.
- result.json: final metrics, per-class recall, actual ensemble size and signature.
- metrics/run_fitness_metrics.csv and .png: class recall and fitness histories.
- metrics/run_sampling.csv: generation/class difficulty, easy/medium/hard exposure
  fractions, cumulative coverage, exposure spread and previous-generation overlap.
- metrics/run_sampling.npz: labels, generations, selected_counts and preceding-generation
  difficulty arrays. First-generation difficulty is NaN. In warmup the difficulty
  describes the preceding table, not an active sampling bias.

Overlap is sum(min(current_counts,previous_counts))/sum(current_counts), measuring
aggregate exposure overlap rather than per-individual set intersection. Exposure bins
are error <1/3, 1/3<=error<2/3 and error>=2/3; these differ from the five SPE bins.

summary.csv at the matrix root reports means, sample standard deviations, paired
mean/std differences versus A, paired seed counts, and actual ensemble sizes. Metrics
use percentage points; single-run standard deviations are blank. failures.json records
unsuccessful child runs. Summaries do not automatically select settings or declare
statistical significance.

```powershell
python run_sampling_experiments.py --summarize_only
```

Rerunning an interrupted command resumes a matching checkpoint. Matching completed results
are skipped by default (`--skip_completed`); use `--rerun_completed` to explicitly
reevaluate them. Runs with only a checkpoint and no final result still continue.
Old, corrupt or mismatched checkpoints fail explicitly. Total generation
budget is part of the signature because it controls the SPE schedule; changing it requires
a new output root. Use separate roots for all sensitivity experiments.

The original Hall-of-Fame policy is retained: historical scores depend on sampled subsets;
the archive is not rescored on a common validation set. This is a shared limitation.
Inspect actual ensemble sizes and failed evaluations alongside performance. Select
hyperparameters on development data, not the final test set.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover balance, uniqueness, shared exploration, SPL progression, SPE quotas,
zero/tied difficulty, fixed fitness, four-group evolution, interrupted resume,
ensemble assignments, diagnostics exports and paired aggregation.
