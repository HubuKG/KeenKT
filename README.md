# KeenKT

Code for **KeenKT: Knowledge Mastery-State Disambiguation for Knowledge Tracing**.

KeenKT models knowledge mastery with distributions over latent states. This version
supports Apple Silicon (MPS), NVIDIA GPUs (CUDA), and CPUs. It retains the NIG
representation, mean and covariance streams, Rasch difficulty, squeeze-and-excitation
(SE), contrastive learning, uncertainty augmentation, and diffusion denoising.

## Environment

Use Python 3.10+ and install the packages in [requirements.txt](requirements.txt).
Run the commands below from the repository root. On Apple Silicon, use a native
arm64 Python build. On NVIDIA systems, install a CUDA-compatible PyTorch build.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.
Training works without a Weights & Biases account. Leave the optional W&B
configuration empty in version control.

## Datasets

Raw files belong in `KeenKT_Code/data/<dataset_name>/`. The repository includes
the original ASSISTments 2015 CSV. Obtain the other datasets from their providers
and follow their usage terms.

| Dataset | Directory | Raw filename |
| --- | --- | --- |
| [ASSISTments 2009](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010) | `assist2009` | `skill_builder_data_corrected_collapsed.csv` |
| [Algebra 2005](https://pslcdatashop.web.cmu.edu/KDDCup/) | `algebra2005` | `algebra_2005_2006_train.txt` |
| [Bridge to Algebra 2006](https://pslcdatashop.web.cmu.edu/KDDCup/) | `bridge2algebra2006` | `bridge_to_algebra_2006_2007_train.txt` |
| [NeurIPS 2020 Tasks 3 and 4](https://eedi.com/projects/neurips-education-challenge) | `nips_task34` | `train_task_3_4.csv` |
| [ASSISTments 2015](https://sites.google.com/site/assistmentsdata/datasets/2015-assistments-skill-builder-data) | `assist2015` | `2015_100_skill_builders_main_problems.csv` |
| [POJ](https://drive.google.com/drive/folders/1LRljqWfODwTYRMPw6wEJ_mMt1KZ4xBDk) | `poj` | `poj_log.csv` |

For NIPS34, put `answer_metadata_task_3_4.csv`, `question_metadata_task_3_4.csv`,
and `subject_metadata.csv` in `KeenKT_Code/data/nips_task34/metadata/`.

## Data preparation

~~~bash
python -B KeenKT_Code/train/data_preprocess.py --dataset_name assist2015
~~~

The preprocessing script splits by student and records the vocabulary and
sequence filenames in the data configuration. Use `--standard_only` to generate
only the ordinary sequence evaluation files for large datasets.

## Training

~~~bash
python -B KeenKT_Code/train/KeenKT-train.py --dataset_name assist2015 --device auto --fold 0 --run_name assist2015_run
~~~

The default `auto` selects CUDA, MPS, or CPU in that order of availability.
Use `--device mps`, `--device cuda`, or `--device cpu` for an explicit choice.
The training log reports the device of the model parameters. Each run needs a
distinct directory. Configuration, validation history, and the best validation
checkpoint are saved under `saved_model/<run_name>/`.

The default model uses the release settings with causal fixes. The optional
`--preset paper` selects NIG attention and the paper-oriented parameter settings.
See the [experiment guide](experiments/README.md) for additional model variants.

### Apple Silicon shortcut

After installing dependencies, run `zsh train_macos.command --check` to verify
MPS matrix multiplication. Run `zsh train_macos.command` for an ASSISTments 2015
fold-0 experiment. The launcher uses two layers, four heads, and additional
history statistics. If the neural model misses the validation thresholds, the
launcher screens an optional CPU-trained calibration branch on the same fold.
It does not evaluate the test split. An exit code of 1 can indicate a missed
threshold. Inspect `screen.json` and the console log for details.

## Causality and evaluation

Each prediction may use the current item and strictly earlier attempts. The
SE gate pools over valid state prefixes. Attention gives zero weight to
unavailable history, including the first step. All concepts from one attempt
share the same history boundary. Augmentation is independent of future answers.

~~~bash
python -B KeenKT_Code/train/check_causality.py --save_dir saved_model/assist2015_run --device auto
python -B KeenKT_Code/train/predict.py --save_dir saved_model/assist2015_run --device auto --standard_only
~~~

Choose the checkpoint on validation data before running the second command.
The check perturbs current, future, and past responses. The prediction command
records AUC, accuracy at a 0.5 threshold, and the number of scored targets in
`test_metrics.json`. Report the evaluation protocol with each score. A single
validation fold does not reproduce a five-fold average. Retrain old checkpoints
for comparisons under the corrected causal protocol.

## Tests

~~~bash
python -m pip install -r requirements-dev.txt
python -B -m pytest -q tests
~~~

The test suite uses synthetic examples and the accelerators available on the host.

## License

See [LICENSE](LICENSE) for the project license. Dataset terms apply separately.
