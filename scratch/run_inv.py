export PYTHONPATH="D:/PythonCodeStudy/wht_p2_1"
export NUMBA_CACHE_DIR="D:/PythonCodeStudy/wht_p2_1/.numba_cache"
export DISPFOLD_WARMUP_HINT=0
# run a single test with a hard wall-clock limit and a per-increment print
python -u - <<'EOF'
import sys, time
sys.argv = ["pytest"]
import pytest
t0 = time.time()
rc = pytest.main(["tests/test_p2_1_extrapolation.py::test_s7_inversion_falls_back_to_no_extrapolation",
                  "-q", "-p", "no:cacheprovider", "--tb=short", "--timeout=600"])
print(f"done in {time.time()-t0:.0f}s rc={rc}")
EOF
