# FrozenLake 8×8 (Slippery) — Q-Learning & PBRS Experiments

Experimental study on **Gymnasium `FrozenLake-v1` (`map_name="8x8"`, `is_slippery=True`)**, conducted as my individual RL exploration and hyperparameter-tuning module within an Object-Oriented Programming team project at NSYSU.

## Experiments Included

| Script | Method | Key Ideas Tested |
| :--- | :--- | :--- |
| `src/01_qlearning_tuned.py` | Tabular Q-Learning | Epsilon decay schedule & learning rate tuning on sparse 8×8 stochastic grid |
| `src/02_pbrs_qlearning.py` | Q-Learning + PBRS | Potential-Based Reward Shaping (`F(s, s') = γΦ(s') - Φ(s)`) with Manhattan distance potential & random tie-breaking argmax |
| `src/03_pbrs_multirun_eval.py` | Multi-Run PBRS + Penalty | 10-round automated training (15,000 episodes/round) with 1,000-episode greedy evaluation & best-policy tracking |

## Training Convergence Comparisons

| Tuned Q-Learning | PBRS Shaping | Best Multi-Run PBRS |
| :---: | :---: | :---: |
| ![final](figures/frozen_lake8x8_final.png) | ![pbrs](figures/frozen_lake8x8_pbrs.png) | ![best](figures/frozen_lake8x8_best.png) |

## Quick Start

```bash
pip install -r requirements.txt
python src/03_pbrs_multirun_eval.py
```
