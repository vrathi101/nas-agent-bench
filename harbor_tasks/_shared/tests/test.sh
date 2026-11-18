#!/bin/bash
# Scoring is host-side and post hoc (scripts/score.py retrains the final spec on fresh seeds), so
# scripts/run_matrix.py disables Harbor's verifier. This placeholder only keeps the task loadable.
mkdir -p /logs/verifier && echo 0 > /logs/verifier/reward.txt
