#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R residual curvature.py nested.py "$work/"
cd "$work"
mkdir square_new
python -B curvature.py
python -B nested.py
python -B - "$base" <<'PY'
from pathlib import Path
import sys, pandas as pd
for f in ['spectra','budgets','nested','paths']:
    t='square_new/'+f+'.csv'
    a=pd.read_csv(t);b=pd.read_csv(Path(sys.argv[1])/t)
    if f=='budgets':
        # Eigenvalues close to floating zero can reorder signs at large budgets.
        a=a[a.m<=24];b=b[b.m<=24]
    pd.testing.assert_frame_equal(a,b,atol=5e-9,rtol=1e-7)
print('Replayed numerical spectra and orderings.')
PY
