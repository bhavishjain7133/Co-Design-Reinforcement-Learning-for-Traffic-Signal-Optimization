# Joint learning of signal control policies and intersection design parameters

Code for the manuscript *Joint Learning of Signal Control Policies and Intersection Design
Parameters with Reinforcement Learning* (B. Jain and A. Srivastava, IIT Delhi).

A PPO signal controller is trained on the isolated intersection of Liang et al. (IEEE TVT, 2019)
in SUMO, together with a design parameter of the intersection: the green step Delta (main study),
the stop-line setback, and the number of lanes per approach. The cost is the time-average queue

    J_Q = (1/H) * integral over the episode of (halted vehicles on incoming lanes + vehicles waiting to enter) dt.

The design gradient is estimated either with the critic-based environment parameter gradient
(EnvPG; Srivastava, arXiv:2607.12590) or with paired finite differences under common random numbers.

## Setup

Tested with Python 3.14 on Windows, CPU only. From the repository folder:

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run.py test                # environment tests
```

`--workers N` sets the number of CPU cores used by any command. Scenarios: `normal`, `rush`
and `nrn` (normal -> rush -> normal, 20 min each). Results are written to `runs/`, figures to
`manuscript/figures/{pdf,eps,png}/`.

## Reproducing the paper

Run each block for every scenario `S` in `normal rush nrn`.

```
# calibration (saturation flow used by Webster's formula) and reference plans
python run.py p0
python run.py baselines --scenario S

# starting policy: Webster-tracker cloning + DAgger, then PPO with Delta ~ U[1, 15]
python run.py stage1 --scenario S --seed 1

# oracle J*(Delta): PPO with Delta fixed (Delta = 2 ... 12, 14; also 13 for normal)
python run.py oracle2 --scenario S --delta D --seed 1

# co-design from six starts D0 = 2, 4, 6, 8, 10, 12
python run.py codesign3  --scenario S --start D0 --seed 1     # PPO + EnvPG design gradient
python run.py codesignfd2 --scenario S --start D0 --seed 1    # PPO + paired-FD design gradient,
                                                              # design step 0.5/(1 + j/2) at update j

# held-out evaluation on 50 test seeds (writes runs/final/S.csv)
python run.py final --scenario S
```

EnvPG gradient check on a frozen oracle policy (Fig. 2), here for `nrn` at Delta = 11 s;
the other checks use `--delta 3`, `4`, `8` (nrn) and `--scenario rush --delta 8`:

```
python run.py gradcheck2 --scenario nrn --delta 11                                   # default critic
python run.py gradcheck2 --scenario nrn --delta 11 --M 16 --critic-steps 300         # larger critic
python run.py gradcheck2 --scenario nrn --delta 11 --M 16 --critic-steps 300 --lr-critic 3e-5 --window 10 --polyak 0.999   # slow critic
python run.py gradcheck2 --scenario nrn --delta 11 --M 16 --critic-steps 300 --window 1 --critic-reset              # fresh critic
```

Stop-line setback (Fig. 4), with the oracle policy at the best Delta of each scenario:

```
python run.py soprofile --scenario nrn --delta 11            # validation profile, d = 0 ... 10 m
python run.py soprofile --scenario nrn --delta 11 --test     # test check, d = 0, 2, 4 m
# rush: --delta 8, normal: --delta 13
```

Lane-count study (Fig. 5), at half the main demand, scenario `nrn`, for `L` in `3 2`
(for `L = 1` only `lanecheck`):

```
python run.py lanecheck  --scenario nrn --lanes L --scale 0.5
python run.py stage1     --scenario nrn --lanes L --scale 0.5
python run.py oracle2    --scenario nrn --lanes L --scale 0.5 --delta D
python run.py codesignfd2 --scenario nrn --lanes L --scale 0.5 --start D0
python run.py final      --scenario nrn --lanes L --scale 0.5
```

Paper figures from the saved results (no simulation):

```
python run.py paperfigs
```

Commands not listed here (`stage2`, `stage3`, `codesign`, `codesign2`, `codesignfd` (constant design
step), `oracle`, `sf`,
`gradcheck`, `fdsplit`, `profile`, `p1`, `report`) belong to earlier stages of the study and are
not needed for the paper's results.

## Code

| File | Content |
|---|---|
| `run.py` | command-line entry point |
| `src/tsc/config.py` | constants: Liang's setup, demand scale, Delta range, seed sets |
| `src/tsc/network.py` | SUMO network (lanes per approach, stop-line setback) |
| `src/tsc/demand.py` | Poisson arrivals per lane, route files |
| `src/tsc/env.py` | cycle-level SUMO environment, actions, state, cost J_Q |
| `src/tsc/controllers.py` | fixed-time and Webster plans, Webster-tracking reference controller |
| `src/tsc/models.py` | actor pi(a \| s, Delta), value net, two-copy critic Q(s, a, zeta, xi) |
| `src/tsc/rollout.py` | parallel episodes with common random numbers |
| `src/tsc/ppo.py` | starting policy (cloning, DAgger, PPO) |
| `src/tsc/envpg.py` | oracle and co-design loop (EnvPG or paired-FD design step) |
| `src/tsc/fd.py` | paired finite-difference gradient |
| `src/tsc/pilots.py` | calibration and reference plans |
| `src/tsc/final.py` | held-out evaluation |
| `src/tsc/paperfigs.py` | paper figures |
| `src/tsc/report.py`, `src/tsc/sf.py` | figures and baseline of earlier stages |
| `tests/test_env.py` | environment tests |

## Seeds

Traffic seeds are disjoint: training from 10000, validation 2001-2020, gradient checks
4001-4020, test 3001-3050. Every comparison between methods or designs uses the same arrivals
and the same random stream for the policy (common random numbers).
