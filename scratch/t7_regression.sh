#!/bin/bash
# T7 A/B regression: line-search default legacy(None) vs full-step(0).
# usage: t7_regression.sh <A|B> <logfile>
set -u
CFG="$1"; LOG="$2"
export PYTHONPATH="D:/PythonCodeStudy/wht_p2_1"
export NUMBA_CACHE_DIR="D:/PythonCodeStudy/wht_p2_1/.numba_cache_$CFG"
export DISPFOLD_WARMUP_HINT=0
if [ "$CFG" = "B" ]; then export DISPFOLD_2D_LINE_SEARCH=0; else unset DISPFOLD_2D_LINE_SEARCH; fi
python -u -m pytest \
  tests/test_p2_1_extrapolation.py \
  tests/test_p2_1_variational_cr.py \
  tests/test_p2_1_cpe4h_formulation.py \
  tests/test_p2_1_cpe4h_folding_convergence.py \
  tests/test_cpe4i_plasticity_2d.py \
  tests/test_plastic_bending_2d.py \
  tests/test_plastic_history_2d.py \
  tests/test_hertz_contact_benchmark.py \
  tests/test_contact_friction.py \
  tests/test_contact_phase1.py \
  tests/test_contact.py \
  tests/test_augmented_lagrangian_contact.py \
  tests/test_contact_chatter_stabilization.py \
  tests/test_contact_nlgeom_sliding.py \
  tests/test_p1_1_rigid_line_2d.py \
  tests/test_p1_2_soft_law_area.py \
  tests/test_p1_2_mortar_friction_2d.py \
  tests/test_rigid_segment_contact2d.py \
  tests/test_dual_mortar_2d.py \
  tests/test_initial_stress_2d.py \
  -q -p no:cacheprovider --tb=line > "$LOG" 2>&1
tail -n 6 "$LOG"
