# GP-FR Long-Tailed Image Classification

This repository contains a genetic programming (GP) system for long-tailed
image classification. Each GP individual evolves an image-processing and
feature-construction pipeline using operators such as region selection,
Gaussian/Sobel/LoG filtering, HOG, SIFT, LBP, and histogram features. The
constructed features are evaluated with a traditional classifier.

## Training strategy

- The original long-tailed dataset loading logic is retained.
- Every individual receives an independently sampled balanced subset with
  20 images from each of 10 classes.
- Each generation derives adaptive class weights from the valid population's
  mean per-class error. Fitness is the corresponding weighted class recall
  from stratified 5-fold cross-validation.
- Generations 1-10 use uniform class-wise sampling without replacement.
- From generation 11 onward, sampling uses the previous generation's sample
  difficulty table.
- Difficulty combines normalized error rate and mean prediction confusion
  with equal weights.
- Five candidates are sampled by difficulty probability, and the most
  difficult candidate wins each tournament.
- The GP population contains 100 individuals and retains one elite per
  generation.
- The 100 highest-fitness historical individuals form the final ensemble.
- Each ensemble member independently samples a balanced training subset from
  the final generation's difficulty table before fitting its classifier.

Each generation logs its mean per-class OOF recall and error, adaptive class
weights, current fitness summary, recall change from the previous generation,
and the recall change weighted by the previous generation's weights. A
positive previous-weighted recall delta indicates improvement in the classes
emphasized by the preceding generation.

The diagnostics are updated after every generation in `adaptive_metrics/` as
both a CSV table and a four-panel PNG containing recall and weight heatmaps,
fitness curves, and the previous-weighted recall delta.

## Run

The Windows batch script runs SVHN and EuroSAT experiments over 30 random
seeds. It uses 30 GP generations by default:

```bat
run.bat
```

Override the generation count with the first argument:

```bat
run.bat 50
```

Update `PYTHON_EXE` in `run.bat` if the configured Conda environment is at a
different location.

## Tests

```bash
python -m unittest discover -s tests -v
```
