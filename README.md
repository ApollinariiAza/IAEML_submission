# IAEML — Robotaxi Navigation

Based on the course starter repository: https://github.com/InnoRL/IAEML-assignment.

## Reports
- [Assignment 1](reports/assignment_1.md)
- [Assignment 2](reports/assignment_2.md)

## Reproduce in Google Colab
Select a GPU runtime. Open each notebook separately and run all cells. The notebooks clone the course starter and apply the compatibility fixes and environment implementation. If requested, restart the runtime after dependency installation.

1. `IAEML_Validation_Video.ipynb`: environment tests and scripted video.
2. `IAEML_PPO_Smoke.ipynb`: initial baseline; produces `ppo_smoke.zip`.
3. `IAEML_PPO_Guided.ipynb`: upload `ppo_smoke.zip` (ensure its exact name in a fresh runtime); trains guided PPO and produces `ppo_guided.zip`.
4. `IAEML_Fair_Comparison.ipynb`: upload `ppo_guided.zip`; trains the longer baseline and evaluates both models.

Dependency versions are pinned in requirements.txt based on the Google Colab environment used for the final experiments.
The upstream repository is not pinned, so exact numerical reproducibility is not guaranteed.
