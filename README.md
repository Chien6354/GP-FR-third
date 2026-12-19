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

## Fixed validation and bound final training (current protocol)

The current protocol uses CIFAR-10's original training split to create two disjoint
parts: the unchanged 868-image long-tailed candidate pool and a fixed, balanced
validation set (50 images/class, 500 total, split seed 0). Validation is sampled
only from original training images outside the candidate pool, never from test
images. All groups and GP seeds share the same validation images. Configure the
original root with `--data_root`; it must contain `cifar-10-batches-py/`.

Each GP candidate fits its scaler and classifier on its entire sampled subset.
Fitness and historical Hall-of-Fame ranking use mean per-class Top-1 accuracy on
the fixed validation set (equivalent to overall Top-1 on this balanced set).
F/G/H class difficulty also comes from this validation set. F accumulates validation
errors/prediction counts; G updates previous/current error half-and-half; H uses
the preceding generation's mean validation error. Their quota/growth rules remain
unchanged. B/C/D retain auxiliary OOF predictions only for training-image difficulty;
OOF does not determine archive scores. A/E/F/G/H do not run auxiliary fivefold CV.

Archive identity includes the GP tree, exact ordered training indices and classifier
seed. Every valid member stores its training indices, seed and evaluation generation.
Final classifiers refit on each member's exact saved subset using the saved seed.
There is no common 200-image resampling or full-pool replacement. Validation images
are never added to classifier fitting. Repeated evolutionary selection can still
overfit validation; final test images remain untouched until final reporting.

Checkpoint format is version 6. Old OOF checkpoints/results are incompatible and
must not be resumed or mixed into these comparisons. Default output root is now
`fixed_validation_experiments`. The new launcher runs A/F/G/H with five seeds each,
50 generations, no warmup (F/G/H still initialize generation 1 with 20/class):

```powershell
.\run\run_AFGH_fixed_validation_cifar10.bat --data_root "D:\科研\CIFAR-10"
```

On a server, supply its own CIFAR-10 directory, or put the data under
`data/CIFAR-10/cifar-10-batches-py/` and omit `--data_root`. Do not reuse previous
F/G/H results as this protocol's baseline; rerun A with the same holdout protocol.

Each run saves `split_manifest.json` (source indices, class counts and data hashes)
and `ensemble_members.json` (GP, exact pool/source training IDs, class counts,
generation, classifier seed and validation fitness). Checkpoints preserve the same
bindings for resumption. Process count does not affect the protocol signature.
The root runner rejects incompatible completed results rather than silently skipping
them. Currently this external-holdout protocol supports CIFAR-10 only.

## Shared controls

The following fixed-20/class sampling controls describe A-D; F/G/H use variable counts as detailed below.

Population 100; 50 generations and 10 evaluation processes by default; every individual is reevaluated each generation.
Each subset contains exactly 20 unique images from each of 10 classes. Generations 1-10
use identical uniform sampling across paired groups. Subsequently each class supplies
4 uniform exploration images plus 16 strategy images. A selects its other 16 uniformly.
A class with only 20 original images always supplies all of them.

Difficulty is the previous generation's OOF error rate, without min-max stretching or
historical accumulation. Unobserved images receive their observed class mean; wholly
unobserved classes receive zero. Confusion is still recorded but unused in sampling.
Fitness is fixed-validation macro Top-1 in all groups; auxiliary OOF only serves B/C/D image difficulty.

Sampling/exploration/classifier/genetic RNG streams are separated. A paired seed provides identical
initialization and warmup, and sampler-dependent RNG consumption does not shift CV seeds
or uniform exploration images. Final Hall-of-Fame members (up to 100) refit on
their own archived training subsets and classifier seeds.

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
.\run\C_spe.bat --datasets cifar10 --seeds 1 2 3 --skip_completed --output_root fixed_validation_C
.\run\D_spl.bat --dry_run --seeds 1
```

Press Ctrl+C once to stop the current launcher: its training process and all Pool
workers are terminated, and no later seed/group is started. On Windows a kill-on-close
Job Object contains the training tree; other launchers in other terminals are unaffected.
The runner exits with code 130. Checkpoints are replaced atomically, so interruption
during a save keeps the preceding complete generation. Rerun the same command to resume;
the unfinished generation is repeated. Override the default with `--num_processes 4`.

Formal experiment, CIFAR-10 and 30 seeds:

```powershell
python run_sampling_experiments.py --datasets cifar10 --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 --skip_completed
```

Single group:

```powershell
python main.py --dataset cifar10 --sampling_group C --randomSeeds 1 --generations 50
```

Sensitivity runs must use a different output root:

```powershell
python run_sampling_experiments.py --warmup_generations 5 --output_root fixed_validation_experiments_w5
```

run.bat [generation_count] launches the default four-group pilot. The matrix runner
also accepts --num_processes, --exploration_samples, --spe_bins, --spl_start_fraction,
--spl_full_generation and --ensemble_size. Direct main.py calls must run from this
project directory; the matrix runner sets its child working directory automatically.

## Outputs and resume

Each run lives under fixed_validation_experiments/<dataset>/<A|B|C|D>/seed_<seed>/:

- checkpoint.pkl: version-6 checkpoint, RNG states and experiment signature.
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

Hall-of-Fame members are ranked on the same fixed balanced validation set and
retain the training subset and classifier seed that produced their score.
Inspect actual ensemble sizes and failed evaluations alongside performance. Select
hyperparameters on development data, not the final test set.

## Follow-up: class quotas and random-exploration ablation

Sampling rules for A-D remain unchanged; old checkpoint signatures are incompatible. E keeps
200 images per individual; F/G use variable totals. All retain fixed Macro Recall fitness:

- E: after the same warmup, mix equal class probability with probability proportional
  to sqrt(original class count). This is a static, mildly nonuniform quota control.
- F v3: after warmup, use cumulative validation errors / cumulative validation predictions for
  each class. No EMA and no uniform mixture.
  Images within each class are uniform, not hard-mined. This is a
  model-dependent class difficulty estimate on an independent balanced holdout,
  following the validation principle in CDB-S (not an exact reproduction of its sampler).

`--quota_strength 0.3` and `--tail_floor 20` apply to E only. F ignores these
settings and the legacy `--quota_ema` option; none is a tuning parameter of F/G.
F records all valid fixed-validation prediction events from generation 1 onward, including
repeated observations of images. Generation g uses counts through g-1, never test
labels/results. For F/G, let M be the largest ORIGINAL class count, shared by all
classes and fixed throughout the run. Each class independently receives
`min(available_images, max(5, ceil(M * class_error_rate)))` images. Do not normalize
by the sum of error rates, redistribute unused slots, or require a total of 200.
If M=200, errors 0.2/0.5/0.8 request 40/100/160 images before capacity caps.
Zero errors (or no observations) request the retained five-image minimum. All classes
with insufficient images are capped; a harder class can therefore have fewer
actual images than an easier class with more available data. Larger training sets
can cost more compute; there is no new tunable total or scale parameter.
E alone retains its bounded 200-image allocation and tail floor of 20. The original
ten-generation uniform warmup (20/class) remains for F/G.
Final classifier training uses each member's exact archived subset and seed.

```powershell
.\run\A_quota_baseline.bat
.\run\E_static_quota.bat
.\run\F_adaptive_quota.bat
```

Run A, E, F and B without random exploration sequentially with one launcher:

```powershell
.\run\run_followup.bat
```

It forwards extra arguments (for example `--dry_run`), retains each group's output
root and defaults, and stops if any group fails or is interrupted. Completed runs
are skipped by default. This launcher does not rerun B with four random samples.

E and A share `quota_experiments/`. F v3 saves to
`quota_experiments_F_cumulative_variable/`, preserving previous F runs.
The new quota-rule signature rejects old fixed-total checkpoints and results.
Actual per-generation quotas and the allocation error signal are recorded in the
sampling CSV; NPZ files also contain `class_quotas`. F checkpoints retain exact
cumulative error/seen totals. CSV fields `allocation_cumulative_error_rate`,
`allocation_error_total`, and `allocation_seen_total` describe the state BEFORE
sampling that generation; checkpoint counts include the completed generation.
Changing quota settings requires a new output root. Historical candidates are now
ranked using the same fixed balanced validation set.

### Fixed half/half variant of F (group G)

Run `.\run\F_half.bat` for an independent variant. It uses group G and writes to
`quota_experiments_F_half_variable/cifar10/G/`, preserving all previous runs.
The defaults remain CIFAR-10, seeds 1-5, 10 processes and ten uniform warmup generations.

For each valid generation, compute its class validation error, then update the saved signal
as `(previous_saved_error + current_generation_error) / 2`. Initialize from the first
valid generation without halving against zero. A wholly invalid generation stops
with an error. "Previous" means the recursively saved signal, not the raw error
of only the last generation and not the pooled historical error used by F.
For example: 0.60, then 0.70 gives 0.65; a following 0.90 gives 0.775.
The update starts during warmup; generation 11 uses the saved signal through 10.
As with F v3, use `ceil(M * error)` independently for each class, five/class minimum,
available-image caps, variable total, and uniform within-class sampling. There is no uniform
mixture or tail-specific 20-image floor. The one-half rule is fixed, not a CLI knob;
legacy quota strength/EMA/tail-floor flags do not affect G. Fitness and final
ensemble training are unchanged. The CSV field `allocation_error_half` records the
signal BEFORE that generation's evaluation. Checkpoints store the updated signal;
G has its own signature so it cannot resume or skip F's results.

### No-warmup F/G/H comparison

Run `.\run\run_FGH_no_warmup_cifar10.bat` for CIFAR-10, seeds 1-5, sequential
F/G/H (15 runs, 10 processes by default). It forces `--warmup_generations 0` and
saves to `quota_experiments_F_no_warmup/`, `quota_experiments_G_no_warmup/`, and
`quota_experiments_H_no_warmup/`. Existing warmup-10 scripts/results are preserved.

For F/G/H, zero warmup means ONE required initialization generation: generation 1
randomly draws 20/class (200 images), evaluates fixed-validation errors and saves H's slot
subsets. Strategies start at generation 2. F/G therefore do not start from the
five/class fallback, and H has an initial subset to expand. This same convention
applies when invoking `main.py` or the Python runner with zero warmup. F/G/H zero-
warmup signatures explicitly record initialization=1 and strategy_start=2, rejecting
previous zero-warmup results/checkpoints with different semantics. Resume after
generation 1 restores error signals, RNGs and H subsets. Total evolution remains
50 generations; fitness, final ensemble training and sampling rules are unchanged.

### H: random warmup followed by growing per-slot subsets

Run `.\run\H_random_expand.bat` (default CIFAR-10, seeds 1-5, 10 processes).
Run `.\run\run_FGH_cifar10.bat` to execute cumulative F, half/half G, and H in
sequence. The combined launcher explicitly fixes CIFAR-10 and seeds 1-5 (15 runs
total), forwards other options such as `--dry_run`, preserves the separate output
roots, and stops if a group fails or is interrupted. Completed runs are skipped
by default; each group's existing checkpoint behavior is retained.
Results go to `quota_experiments_H_expand/cifar10/H/`. A-G are preserved.
This is an adaptation of FlexSampling's subset-growth idea, not a full reproduction:
there is no SSL/prototype initialization, no uncertainty selection and no plateau trigger.

Generations 1-10 redraw a uniform 20/class subset for each population slot, as in A.
Save the generation-10 subsets. From generation 11 onward, each slot retains ALL
its old images and randomly selects new ones from its own unselected class pools:

```
weight_c = class_count * previous_generation_class_error_c / sum(class_errors)
added_c = min(remaining_c, max(1, floor(remaining_c * 0.1 * weight_c)))
```

Empty pools add zero. If all class errors are zero, use weights of one. If the
previous generation had no valid evaluations, skip expansion for that round.
The error signal is the preceding generation's mean class validation error across valid
individuals, with neither cumulative averaging nor half/half smoothing. Fixed 0.1
is the selected paper-based query ratio and is recorded in H's signature. Growth
happens every generation after warmup, not only when validation performance plateaus.
This is NOT a global 10% budget: rounding, remaining class sizes and weights affect
the total. No fixed 200-image total is enforced after warmup. A class with only 20
original images has no unselected images after initialization and cannot grow.

Subsets belong to population POSITIONS, not GP trees or their parents. Selection,
crossover and mutation replace trees while the slot keeps its image history. Each
slot has different random image identities, but all slots have the same class counts.
Only the last warmup generation's subset is retained; the union of all images seen
during warmup is not used as the starting subset.

Checkpoints save all current slot subsets and the last-generation class error
signal, plus RNG states. H resume rejects missing subset state. Sampling CSVs record
`added_per_individual`, `quota_per_individual`, `total_samples_per_individual` and
`allocation_error_previous_generation`, all describing the current sampling step.
Fitness uses fixed-validation macro Top-1. Final ensemble-member training uses
each member's exact archived subset and classifier seed.
The original `run_followup.bat` does not automatically launch this new group.

### Random-exploration ablation

Test whether the four uniform samples help in B using a fresh matched control:

```powershell
.\run\B_with_random.bat
.\run\B_no_random.bat
python compare_random_exploration.py
```

B4 uses 4 uniform + 16 tournament samples; B0 uses 0 uniform + 20 tournament samples.
They share uniform warmup, run/classifier seeds, total sample count, fixed validation,
fitness definition and classifier types. Final refits retain each member's own subset.
Run both with the same code/environment/options.
Results go to separate roots; the comparison CSV reports Top1/head/tail/middle means,
paired B4-B0 differences, standard deviations and win counts. Positive differences favor
random exploration. This tests B only and cannot establish the same benefit for C/D.
Old OOF-based B results must not be mixed with the current holdout protocol;
rerun both B4 and B0 in fresh output directories.
The comparison rejects incompatible configurations and missing final ensemble members.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover balance, uniqueness, shared exploration, SPL progression, SPE quotas,
zero/tied difficulty, fixed fitness, four-group evolution, interrupted resume,
ensemble assignments, diagnostics exports and paired aggregation.
