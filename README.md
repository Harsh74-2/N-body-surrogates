# N-body-surrogates

Per-body, variable-N machine-learning surrogates for N-body gravitational
dynamics. Three architectures (MLP, LSTM, GNN) are trained on synthetic galaxy
discs and then tested out of distribution on real Solar-System initial
conditions, with a rollout-stability benchmark that contrasts single-step
training against a stability-trained variant.

## Simulations & interactive viewers

Everything on this repo can be watched, not just read. The
[live site](https://harsh74-2.github.io/N-body-surrogates/) hosts:

- **[Animation gallery](https://harsh74-2.github.io/N-body-surrogates/animations.html)**
  — 168 embedded trajectory videos: leapfrog reference vs. learned surrogate
  for every training body count (N = 10/25/50/100), preset, and model variant.
- **[Interactive viewers](https://harsh74-2.github.io/N-body-surrogates/interactive_anim/index.html)**
  — 336 Plotly viewers with frame scrubbing, playback speed, plane selection
  (XY/XZ/YZ), and smoothing toggles, for both rollout and single-step modes.
- **[Static plot gallery](https://harsh74-2.github.io/N-body-surrogates/plots.html)**
  — predicted-vs-reference orbits, error curves, and per-preset diagnostics.
- Per-N detail pages: [N=10](https://harsh74-2.github.io/N-body-surrogates/n10.html) ·
  [N=25](https://harsh74-2.github.io/N-body-surrogates/n25.html) ·
  [N=50](https://harsh74-2.github.io/N-body-surrogates/n50.html) ·
  [N=100](https://harsh74-2.github.io/N-body-surrogates/n100.html).

The goal is to measure how well a learned force model trained on one
distribution (rotating discs of roughly equal-mass particles) transfers to a
very different one (the Solar System, with mass ratios of ~10⁵ and Keplerian
orbits), and to compare which architecture generalises furthest.

---

## Why

Direct N-body integration is expensive. A leapfrog or symplectic integrator
has to resolve the shortest dynamical timescale in the system and take many
small steps, so long horizons and large N become costly. A learned surrogate
that predicts the next state in one forward pass can act as a fast evaluator,
trading exactness for speed.

The catch is generalisation. A surrogate trained on one family of systems will
not necessarily transfer to another, and it is not obvious which architecture
handles that transfer best. This project sets up a controlled comparison:

- three architectures with the same per-body, shared-weight design,
- a fixed training distribution and a fixed training objective,
- an out-of-distribution test bed built from real Solar-System data,
- a stability benchmark that separates short-horizon accuracy from
  long-horizon divergence.

The per-body formulation is what makes the comparison clean. Because each body
is processed by the same shared weights, the parameter count does not depend on
*N*. A model trained at one body count can be evaluated at another without
retraining, which is exactly the transfer we want to measure.

---

## What it is

### The three surrogates

| Model | Hidden / layers | Trainable params | Role |
|---|---|---|---|
| MLP  | 256 / depth 4      | 210,182 | Feed-forward baseline, no spatial structure. |
| LSTM | 256 / 2 layers     | 865,542 | Sequence model over the input window. |
| GNN  | 128 / 2 msg passes | 167,815 | Message-passing graph net, body count agnostic. |

All three take a per-body state (position, velocity, and mass-derived features)
and predict the next state. The MLP and LSTM consume a sliding window of
*W* = 5 frames; the GNN operates on a single frame with one edge per body pair
and so sees the pairwise structure the MLP and LSTM miss.

Parameter counts are independent of *N* by construction. Only the
per-forward-pass compute scales with body count, and for the GNN that scaling is
*N*² because of the all-pairs messages.

### Training distribution

Models are trained on synthetic galaxy discs produced by `init_galaxy_disc`:
*N* = 25 bodies drawn from a real initial-mass function (masses log-uniform in
roughly 0.1 to 50 solar masses), placed on a rotating disc with a Plummer
softening length. The disc is integrated in dimensionless N-body units where
*G* = 1, the total mass sums to 1, the characteristic length is 1, and the time
unit is *T* = √(*L*³ / (*G*·*M*)). The single-step training objective is a
mean-squared error on the predicted state, optionally combined with a
rollout-energy-drift term (see the stability variant below).

### The stability-trained variant

Each model is also retrained with the rollout-energy term enabled
(`w_rollout = 0.1`). This backprops through a short rollout and penalises
energy drift, which should improve long-horizon stability. The contrast between
the single-step checkpoint and the stability-trained checkpoint is the core of
the stability benchmark.

---

## How it works

### Single-step training and evaluation

`scaling_sweep.py` trains all three models across *N* ∈ {10, 25, 50, 100} on
the disc datasets, all with the same single-step objective and the same
architectures. `evaluate_models.py` then scores each checkpoint with
single-step MSE and a rollout energy-drift metric.

### Rollout stability benchmark

`stability_benchmark.py` runs a *K* = 128 step autoregressive rollout per
checkpoint against the true trajectory and records per-step metrics:

- position, velocity, and full-state MSE versus ground truth,
- energy drift relative to the initial predicted energy,
- a composed loss (MSE plus a weighted energy term),
- the slope of each metric versus step (the stability gradient),
- the first divergence step, if the rollout blows up.

All three models use a sliding-window rollout seeded with the true *W* = 5
window, matching how they were trained. This is a deliberate methodological
choice: to measure position and velocity error against ground truth, the
rollout has to feed the model an in-distribution input, which means shifting
the window forward each step.

Six checkpoints are benchmarked per *N* (three single-step plus three stable)
at *N* ∈ {10, 25, 50, 100}. During *training* of the stable variants the
backprop through *K* steps is memory-bound; at *N* = 100 only the GNN stable
cell needs a reduced batch size (64) to fit, which the training script does
automatically.

### Real-case out-of-distribution validation

`real_case_validation/` takes the disc-trained checkpoints and runs them on
real Solar-System initial conditions. A real system is rescaled into the same
dimensionless N-body units the surrogates expect: the mass unit is the total
system mass, the length unit is a characteristic radius (the outermost orbit,
or an explicit override for satellite systems), and the time unit follows from
*T* = √(*L*³ / (*G*·*M*)). The centre-of-mass velocity is stripped so the
network sees a zero-momentum state, as it was trained on.

A high-precision leapfrog integrator provides the ground-truth reference
trajectory. A Kepler's-third-law check on that reference (closed-form orbit
versus integrated orbit for the Sun-Earth preset) confirms it is a faithful
integrator on these initial conditions. Bodies whose period is longer than
the simulation window show NaN, as expected.

---

## Guides (by reader)

Different readers want different entry points; these docs each start from
one point of view:

- [ARCHITECTURE.md](guides/ARCHITECTURE.md) — model structures, parameter
  counts, the per-body shared-weight design, data contract.
- [TRAINING_GUIDE.md](guides/TRAINING_GUIDE.md) — single-step vs
  stability-trained recipes, schedules, and the practical hints and tricks.
- [For ML educators](guides/GUIDE_ML_EDUCATORS.md) — a compact teaching
  case study with a lesson sequence and assignments.
- [For physics educators](guides/GUIDE_PHYSICS_EDUCATORS.md) — classroom
  demos of Kepler, energy conservation, and error growth from the clip archive.
- [For game developers](guides/GUIDE_GAME_DEVELOPERS.md) — what ships
  today, the re-anchoring pattern, and honest limits.
- [For researchers](guides/GUIDE_RESEARCHERS.md) — the measured headline,
  the evaluation harness, and tooling you can lift.

## Repository layout

```
pipeline_config.py          Constants, physical units, model and feature config
losses.py                   Single-step loss, total energy, rollout energy loss
scaling_sweep.py            Trains all 3 models across N in {10, 25, 50, 100}
mlp_train.py                MLP trainer
lstm_train.py               LSTM trainer
gnn_train.py                GNN trainer
evaluate_models.py          Single-step and rollout evaluation, parameter count
stability_benchmark.py      K-step rollout stability: per-step metrics and slopes
train_stable_variants.sh    Retrains all 3 models with w_rollout=0.1 at N in {10,25,50,100}
real_case_validation/       Solar-System OOD validation package and reports
plots/                      Reproducibility figures (eval, scaling, stability)
results/                    JSON metrics and stability reports
```

Checkpoints (`training_runs/`) and datasets (`raw_data/`, `ml_ready_data/`)
are not committed. The per-preset plot directories, the committed reports in
`real_case_validation/report_N*/`, and the figures in `plots/` form the
verification bundle and can be regenerated from the scripts.

---

## Setup

Python 3.11 or newer. CUDA is optional for evaluation and real-case validation
but strongly recommended for training.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # equivalent: pip install torch numpy matplotlib
```

Only three third-party packages are required — everything else the scripts
use comes from the Python standard library. Two optional extras, not needed
for the core pipeline:

- `pip install imageio-ffmpeg` (or any system `ffmpeg` on `PATH`) if you want
  `real_case_validation/make_animations.py` to export `.mp4` videos.
- `pip install python-docx` if you want to rebuild the Word report bundle
  (`real_case_validation/md_to_docx.py`).

There is no packaged install. Run the scripts from the repository root so the
`pipeline_config` and `real_case_validation` imports resolve.

---

## Instructions

### 1. Train the three models across body counts

```bash
python scaling_sweep.py
```

This produces single-step checkpoints under
`training_runs/N{N}/{mlp,lstm,gnn}/` for *N* ∈ {10, 25, 50, 100}.

### 2. Evaluate

```bash
python evaluate_models.py
```

Reports single-step MSE, rollout energy drift, and the parameter count per
model. Without arguments the script auto-discovers the sweep-layout
checkpoints (`training_runs/N*/{mlp,lstm,gnn}/model_best.pt`) and evaluates
each model against its matching `ml_ready_data/dataset_3d_w{N}h1s1r.npz`
dataset. Pass `--ckpt path:type[:label]` (repeatable) to evaluate specific
checkpoints instead, and `--N` to restrict the body counts.

### 3. Train the stability variants and run the stability benchmark

```bash
bash train_stable_variants.sh

for N in 10 25 50 100; do
  python stability_benchmark.py \
    --ckpt training_runs/N${N}/mlp/model_best.pt:mlp \
    --ckpt training_runs/N${N}/lstm/model_best.pt:lstm \
    --ckpt training_runs/N${N}/gnn/model_best.pt:gnn \
    --ckpt training_runs/N${N}/mlp_stable/model_best.pt:mlp \
    --ckpt training_runs/N${N}/lstm_stable/model_best.pt:lstm \
    --ckpt training_runs/N${N}/gnn_stable/model_best.pt:gnn \
    --N ${N} --K 128 --json results/N${N}/stability.json --out plots
done

python stability_benchmark.py --aggregate-only --out plots
```

This writes per-N stability JSON and plots, plus an overview plot of the slopes
versus N.

### 4. Run the real-case OOD validation

```bash
python -m real_case_validation.real_case_runner \
  --ckpt training_runs/N25/gnn/model_best.pt:gnn:GNN_N25 \
  --ckpt training_runs/N25/mlp/model_best.pt:mlp:MLP_N25 \
  --ckpt training_runs/N25/lstm/model_best.pt:lstm:LSTM_N25 \
  --out real_case_validation/report
```

The `--ckpt` flag takes `path:type` or `path:type:label`. The optional label
disambiguates same-type checkpoints in the combined report (for example
`MLP_N25` versus `MLP_N25_stable`). Omit `--preset` to run all built-in
presets, or pass `--preset <name>` to run a subset.

The runner writes a markdown report, a JSON report, and a dashboard PNG, plus a
per-preset directory with trajectory and energy plots.

---

## Real-case presets

| Preset | N | What it probes |
|---|---|---|
| `inner_planets` | 5 | Mercury through Mars at an in-distribution timestep. |
| `full_solar_system` | 9 | All 8 planets. The headline OOD case. |
| `sun_earth_only` | 2 | Two-body Keplerian reference. |
| `sun_planets_moon` | 10 | Adds Earth's Moon, a tight satellite orbit. |
| `jupiter_galileans` | 5 | Planetocentric Jupiter plus 4 Galilean moons. |
| `solar_system_extended` | 19 | Planets, Moon, 5 dwarfs, 4 Galilean moons: the limit. |
| `disc_imf_in_distribution_baseline` | 25 | In-distribution sanity check. |

The satellite presets use a planetocentric frame where appropriate and take the
largest satellite orbit as the characteristic length, so every body sits at
O(1) in N-body units and the surrogate receives a properly scaled input.

---

## Tests

Three layers of testing, each in its own script:

- **Single-step and rollout evaluation** (`evaluate_models.py`): per-model MSE
  and energy drift on the training distribution, plus a parameter-count check.
- **Rollout stability** (`stability_benchmark.py`): per-step MSE, energy drift,
  and slopes over a *K* = 128 horizon, with divergence detection. The
  in-distribution disc baseline confirms the pipeline behaves correctly before
  any OOD claim is made.
- **Real-case OOD validation** (`real_case_validation/`): position and state
  MSE, max and mean error normalised by the characteristic length, frames to
  half-length error, and max energy drift, for every checkpoint across every
  preset. A Kepler's-third-law check on the reference integrator validates the
  ground truth itself.

---

## Results and conclusions

The numbers below are representative; the exact per-checkpoint, per-preset
values live in the cross-N audit tables
(`real_case_validation/cross_N_audit.md` for rollout,
`cross_N_audit_single_step.md` for single-step, both built from the per-N
reports under `real_case_validation/report_N*/`). The stability benchmark
writes `results/N*/stability.json` when you run it; those raw JSONs are not
committed, only the rendered `plots/stability_*.png`.

- **In distribution, every checkpoint is accurate.** On the in-distribution
disc baseline preset, all six checkpoints per *N* (three single-step plus
three stable) reach 1.4--8.6% single-step error across *N* ∈ {10, 25, 50,
100}; from *N* ≥ 25 every checkpoint is within 1.4--3.2%. The GNN_stable
variant is best at *N* = 10 (3.38%) and *N* = 25 (1.40%), the GNN at *N* = 50
(1.59%), and the LSTM at *N* = 100 (1.87%). The full per-model, per-*N*
table is `real_case_validation/cross_N_audit_single_step.md`. One caveat:
the split is stride-1-overlapping (see Limitations), so these figures partly
measure interpolation on frames seen during training; the split is identical
for every model, so the cross-model comparison remains fair.
- **The LSTM generalises best out of distribution, in the single-step
regime.** Averaged across all seven presets (the in-distribution disc
baseline included), the single-step LSTM has the lowest
error at every *N* (37.8% at *N* = 10, 56.0% at *N* = 100, against
55--80% for the MLP and 64--70% for the GNN; see
`real_case_validation/cross_N_audit_single_step.md`). Under autoregressive
rollout, where errors compound, no single model dominates: the GNN is best at
*N* = 10 (108.4%), the stable GNN at *N* = 25 (120.5%), and the stable MLP at
*N* = 50 and 100 (130.0% and 116.6%; see `real_case_validation/cross_N_audit.md`).
- **The GNN scales best in the single-step regime and worst in rollout.** Its
single-step OOD error is essentially flat in *N* (70.1% → 66.7%, the only
family that improves with training budget) and it has the lowest rollout error
of all six checkpoints at *N* = 10. But its rollout error grows with *N*
(108.4% → 210.7% from *N* = 10 to 100, the largest increase of any model), and
its stability-trained variant degrades in both regimes at high *N* (single-step
61.3% → 118.1%). Message passing buys single-step accuracy and small-*N*
rollout accuracy more than long-horizon robustness.
- **Stability training pays off most for the MLP, and not at all
consistently.** Under rollout it is the MLP that improves at both ends of the
body-count range (−23.3 pp at *N* = 10, −79.8 pp at *N* = 100). For the LSTM
it helps at *N* = 10 (−46.4 pp) but hurts at *N* = 100 (+20.7 pp), and on the
in-distribution disc baseline the stable LSTM's rollout energy drift is worse
at three of the four body counts (for example 2.90 → 8.13 at *N* = 25). For
the GNN it is negative at *N* = 10 (+46.1 pp). Optimising for energy
conservation on the training distribution is not automatically a transfer win.
- **Body count is not the limiting factor at the limit preset.** On
`solar_system_extended` (19 bodies, aligned to the same horizon as
`sun_planets_moon`), the models still place bodies well at the smaller
training counts. The limiting factor is the mixed scale and the mass
hierarchy, not *N*.
- **The in-distribution baseline passes.** The 25-body disc sanity check
confirms the OOD failures come from distribution shift, not a pipeline bug.
- **The reference is faithful.** A Kepler's-third-law check on the closed-form
Sun-Earth orbit confirms the leapfrog reference the surrogates are scored
against is trustworthy.

The overall conclusion: a per-body architecture trained on synthetic discs
transfers to real planetary systems once the units are rescaled consistently.
The LSTM is the most robust of the three under single-step evaluation, the MLP
benefits most from rollout-aware stability training, and the GNN's message
passing buys in-distribution accuracy and small-*N* rollout accuracy more than
out-of-distribution robustness.

### The error-compounding lower bound

The headline number that survives every re-run. The same checkpoints, scored
two ways over the six out-of-distribution presets
(`results/cross_N_audit.md`):

- **No compounding** — the input window is rebuilt from the true reference at
  every step, so prediction errors never feed back: the OOD mean error stays
  flat at roughly 11–14% for every checkpoint, every body count.
- **Full autoregressive rollout** — predictions feed back, and the same
  checkpoints land at 64–74% OOD mean error, with no architecture separating
  from the pack (diverged cells excluded).

So feedback itself costs **×4.7–×6.3 in accuracy** on the surviving cells.
Because diverged rollout cells (error above 100% of the scale length) are
excluded from the rollout mean, this figure is a **lower bound**: at
long horizons the true compounding cost is worse, and it is nearly
independent of architecture, body count, and stability training.

Written up in more detail in
[×5 in the dark: what autoregressive rollout actually costs](https://harsh74-2.github.io/blog/compounding-cost/).

### Companion writing

- [Train a neural N-body surrogate in an afternoon](https://harsh74-2.github.io/blog/gpu-walkthrough/)
  — a hands-on walkthrough of the per-body training and evaluation pipeline,
  and when renting a GPU pays off.
- [×5 in the dark: what autoregressive rollout actually costs](https://harsh74-2.github.io/blog/compounding-cost/)
  — the compounding result above in full, with the protocol that isolates it.
- [Validate a dynamics surrogate out of distribution](https://harsh74-2.github.io/blog/ood-checklist/)
  — six ways a surrogate looks great in-distribution and fails on real
  JPL Horizons data, and how to catch each one.

Interactive result pages (168 videos, 336 plotly viewers, per-N dashboards)
live on the [benchmark site](https://harsh74-2.github.io/N-body-surrogates/).

---

## Applicability and limitations

### Where this is useful

- **Fast approximate trajectory propagation** where a full integrator is too
  expensive and some error is acceptable, for example preview renders,
  interactive visualisations, or initial scoping before a precise integration.
- **Systems with uncertain body count.** The per-body, shared-weight design
  means a single trained model applies across *N*, so the deployment body
  count does not need to be known at training time.
- **Surrogate-based screening.** Run the cheap surrogate to flag
  configurations worth integrating precisely, then spend the integrator budget
  only there.

### Limitations

- The surrogates are trained on non-Keplerian discs, so they do not learn
  Kepler's third law and will not conserve orbital structure the way a
  symplectic integrator does. They are approximators, not replacements for a
  faithful integrator in any setting that demands long-term energy
  conservation.
- Transfer degrades on extreme mass hierarchies (mass ratios of ~10⁵ and up)
  and on mixed-scale systems such as `solar_system_extended`.
- The sliding-window training split (*W* = 5, stride = 1) leaks information
  between train and validation windows. This is a known property of the dataset
  construction and is not corrected here.
- Stability training uses an energy-drift loss only, with no ground-truth MSE
  term in the rollout objective, so it improves conservation at the cost of
  positional accuracy on the training distribution as well.

---

## Methodology notes

- The stability benchmark's sliding-window rollout for the MLP and LSTM differs
  from the degenerate-window rollout in `evaluate_models.py` (which feeds the
  same frame five times to isolate energy drift). The stability benchmark
  measures position and velocity error against ground truth, so it must feed an
  in-distribution window, which means shifting the window forward each step.
- Stability training backprops through *K* steps with no detach, which is
  O(*K*) in memory and several times slower than the single-step run. Training
  batch sizes are halved accordingly, and *K* is kept small (5) during training.
- Real-case rescaling reports its chosen mass and length units in each
  per-preset summary so the mapping back to SI is auditable.

## License

Released under the [MIT License](LICENSE). The simulation results, plots, and
animations on the companion site may be reused with attribution.

---