# Opponent Preference Inference in Multi-Objective Board Games: Beyond Action Prediction

Inferring opponent preferences in multi-objective board games: going beyond action prediction to model the trade-offs and objective weights that drive opponent behavior.

> **Status:** short paper with preliminary results, due **11/30/2026**, to be expanded later into a full paper.
>
> **Paper (Overleaf):** _link to be added_ ([#34](https://github.com/AndersonGACFilho/opponent-preference-inference/issues/34))

## Overview

In multi-objective multi-agent reinforcement learning (MOMARL), each player weighs several objectives through a preference vector ω. Existing opponent modeling in this setting predicts the opponent's **next action**. This project instead infers the opponent's **preference vector ω̂** from its moves and conditions the agent's policy on (ω, ω̂).

**Base paper:** Obiang & Rădulescu (2026), *Opponent Modelling for MOMARL in Sequential Settings* (MODeM @ IJCAI-ECAI 2026). It applies action-prediction opponent modeling to MO-Connect4 with fixed per-player utilities.

### What changes from the base paper

1. **What is modeled:** the opponent's preference vector ω, not its next action.
2. **Generalization:** evaluation against opponents whose preferences were not seen during training.
3. **Evaluation:** an exact reference by backward induction on the 4×4 board, so regret can be measured exactly.

## Hypothesis

**H1:** against opponents with ω unseen during training, an agent that infers ω̂ and uses a policy conditioned on (ω, ω̂) achieves higher utility (lower regret) than MO-PPO without an opponent model. An oracle that receives the opponent's true ω sets the upper bound.

Expected ordering:

```
exact best response ≥ oracle ≥ ω̂ agent ≥ MO-PPO
```

- Gap between the exact best response and the oracle: cost of the RL approximation.
- Gap between the oracle and the ω̂ agent: cost of not knowing the opponent's preferences.

## Method

| Component | Short paper setup |
|---|---|
| **Environment** | MO-Connect4 4×4 with three objectives per player: win, win fast and column control (MOMAland column average) |
| **Utility** | Linear, u = ω·R (SER and ESR coincide) |
| **Exact solver** | Backward induction for every (ω₁, ω₂) pair, ~134k non-terminal states, solved in seconds |
| **Opponents** | Exact policies for ω on a simplex grid (step 0.25, 15 points) with softmax noise; ω split into train and test sets |
| **Metrics** | Mean utility, regret against the exact best response, win rate, \|ω̂ − ω\| error per move; 5 seeds, 95% CI |

### Agents

| Agent | Input | Role |
|---|---|---|
| **MO-PPO** | Board + own ω | Baseline without an opponent model |
| **ω̂ agent** | Board + own ω + inferred ω̂ | Proposed method: supervised inference module (inspired by DWPI) over the opponent's move history |
| **Oracle** | Board + own ω + true opponent ω | Upper bound with the same policy architecture as the ω̂ agent |

All three agents face the same population of exact opponents, for every own-ω × test-opponent-ω combination. Learning agents do not play each other in the short paper.

### What the environment provides

- **Observation (all agents):** board from the agent's point of view, own ω and column mask.
- **`info` at every step:** the opponent's move.
- **True opponent ω:** given only as input to the oracle and as a training label for the ω̂ inference module, never during evaluation.
- **ω̂:** computed inside the ω̂ agent; the environment never computes or provides it.

## Preliminary finding

On MO-Connect4 4×4 with only *win* and *win fast*, the optimal outcome is the same (a draw) for every preference pair tested, so preference heterogeneity does not matter. Adding *column control* makes the outcome depend strongly on the preference pair: a player that prioritizes winning beats one that prioritizes columns, and the result flips when roles are swapped. The study therefore uses all three objectives.

## Scope

**Short paper:** everything above.

**Extended version:** MO-PPO-OM baseline (Obiang & Rădulescu's architecture with ω as input), self-play with learning opponents, 5×4 board, MO-Breakthrough, D3PO and non-linear utilities.

## Project management

Work is tracked in the [GitHub Project](https://github.com/users/AndersonGACFilho/projects/18) (Kanban, Roadmap, Goals, Epics, Priorities and one board per person).

### Milestones

| Milestone | Due | Goal |
|---|---|---|
| M1: Validation & solver | 11/17 | Proposal validated, exact solver tables ready |
| M2: Environment & baseline | 11/22 | Gym environment and MO-PPO baseline with results |
| M3: Agents trained | 11/24 | ω̂ inference module, oracle and ω̂ agent trained |
| M4: Results | 11/26 | Experiments, results table and figures |
| M5: Paper draft | 11/28 | All sections written and reviewed |
| M6: Submission | 11/30 | Short paper submitted |

### Roles

| Role | Responsibility | Paper sections |
|---|---|---|
| **P1** (Filipe Moura) | Exact solver, policy and best-response tables, results, figures | Results |
| **P2** | MOMAland consistency test, Gym environment, MO-PPO | Methodology and setup |
| **P3** (João Augusto) | Obiang's thesis, oracle agent | Related work |
| **P4** (Anderson Gonçalves) | Professor validation, ω̂ agent, coordination, submission | Introduction, discussion, conclusion, abstract |

### Conventions

- **Issue types:** Epic, Feature, Task, Experiment, Writing, Research, Bug.
- **Templates:** Task, Experiment, Epic and Bug forms in [`.github/ISSUE_TEMPLATE`](.github/ISSUE_TEMPLATE); each sets its type and adds the issue to the Project.
- **Epics** group tasks as sub-issues; **blocked by / blocking** links follow the critical path (solver → environment → MO-PPO → agents → experiments → writing → submission).
- **Labels:** `P1`–`P4` for the people involved, plus area labels (`solver`, `environment`, `agent`, `writing`, `coordination`, `experiment`).
- **Fields:** Status, Priority, Effort, Estimate (planning-poker points), Start date, Target date, Week, Area and Owner.

### Risks and cut lines

- **PPO does not learn in time:** switch to tabular Q-learning conditioned on the ω index (the 4×4 board fits in memory).
- **ω̂ is not informative:** report it as a negative result, with the error-per-move curve.
- **The framing is not approved:** the solver and environment serve any variant; only the hypotheses change.

## Development

Requires [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`.

```bash
uv sync                  # create .venv and install dependencies
uv run pytest            # tests
uv run ruff check .      # lint
uv run python -m opponent_inference.solver   # solver demo
```

### Running experiments

All commands run from the repository root. Outputs go to `results/` (ignored by git).

```bash
# 1. Tests, including the MOMAland consistency test (needs the optional group)
uv sync --group consistency
uv run pytest
uv run ruff check .

# 2. Train the MO-PPO baseline: 5 seeds in parallel, ~10 min each on CPU
#    (writes results/mo_ppo/seed<N>/policy.pt and train_log.csv)
for s in 0 1 2 3 4; do uv run python scripts/train_mo_ppo.py --seed $s --total-steps 2000000 & done; wait

# 3. Evaluate on the held-out test opponents and compare with a random agent
#    (15 own omegas x test opponents x 2 sides x 100 games per seed)
uv run python scripts/evaluate_agent.py \
    --checkpoints results/mo_ppo/seed*/policy.pt --random --opponents test \
    --out results/mo_ppo/eval_test.csv

# 4. Evaluate on the train opponents, with the random reference in the same set
uv run python scripts/evaluate_agent.py \
    --checkpoints results/mo_ppo/seed*/policy.pt --random --opponents train \
    --out results/mo_ppo/eval_train.csv

# 5. Inspect the learning curve of one seed (every 400th update; entropy is the last column)
cut -d, -f1-4,8 results/mo_ppo/seed0/train_log.csv | awk 'NR==1 || NR%400==0' | column -s, -t
```

Full study (all numbers and figures of the paper; about two hours on 12 cores):

```bash
# Agents on the headline split (fold 0): MO-PPO, oracle, omega-hat (train and full-grid hypotheses)
for s in 0 1 2 3 4; do
  uv run python scripts/train_mo_ppo.py --seed $s &
  uv run python scripts/train_mo_ppo.py --oracle --seed $s &
  uv run python scripts/train_belief_agent.py --seed $s &
  uv run python scripts/train_belief_agent.py --hypotheses grid --seed $s &
done; wait
# Cross-validation folds 1-3 (MO-PPO and omega-hat), written to results/folds/fold<F>/
for f in 1 2 3; do for s in 0 1 2 3 4; do
  uv run python scripts/train_mo_ppo.py --fold $f --seed $s &
  uv run python scripts/train_belief_agent.py --fold $f --seed $s &
done; wait; done
# Evaluation: for each agent directory, --opponents test (and train), with --fold F for folds
uv run python scripts/evaluate_agent.py --checkpoints results/oracle/seed*/policy.pt \
    --opponents test --out results/oracle/eval_test.csv
# Exact best response, identification checks, tables and figures
uv run python scripts/best_response.py --tau 0.1
for t in 0 0.02 0.05 0.1; do uv run python scripts/phase0_identification.py --games 100 --tau $t \
    --out results/phase0_identification_tau$t.csv; done
cp results/phase0_identification_tau0.1.csv results/phase0_identification.csv
uv run python scripts/multi_game_identification.py --games 30 --repeats 50
uv run python scripts/make_tables.py      # writes paper/tables/*.tex
uv run python scripts/plot_results.py     # writes results/figures/*.png (copied to paper/media/)
```

`evaluate_agent.py` options: `--opponents {train,test,all}`, `--games N` (per cell), `--tau T`
(opponent softmax temperature), `--out FILE`. The summary prints the mean and the 95% CI across
seeds for utility, win, draw and loss rates. How to read the numbers, and what they do not show,
is in [`docs/mo_ppo_baseline.md`](docs/mo_ppo_baseline.md).

Layout:

```
src/opponent_inference/   package (solver; environment, agents and inference go here)
data/                     versioned tables (q_tables_4x4.npz)
scripts/                  table generation and experiments
tests/                    pytest
results/                  experiment outputs (ignored by git)
STATE.md                  current status, recent work and next steps
TECH_DEBT.md              everything still pending
```

Workflow: one branch per issue from `main`, PR into `main`. Everything in this project (code, docs, commits, PRs) is written in English.

## References

- Obiang & Rădulescu (2026). *Opponent Modelling for MOMARL in Sequential Settings.* MODeM @ IJCAI-ECAI 2026.
- Rădulescu et al. (2021).
- MOMAland.
- Lu et al. DWPI.
- D3PO.

Full citations will be added with the paper.

## License

[MIT](LICENSE)
