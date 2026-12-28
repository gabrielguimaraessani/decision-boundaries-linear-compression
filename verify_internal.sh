#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=$PWD/internal
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R internal "$work/"
cd "$work/internal"
if [ "$#" -gt 0 ] && [ "$1" = "--retrain" ]; then
    python -B train_nets.py
    python -B distill.py
    python -B sensitivity.py
fi
python -B hull.py
python -B evaluate.py
python -B cpu.py
python -B summary.py
python -B export.py
python -B refined_cpu.py
python -B refined_stats.py
cmp results/refined_paired.csv "$base/results/refined_paired.csv"
diff -qr refined "$base/refined"
cmp results/refined_compiled.csv "$base/results/refined_compiled.csv"
for f in hull.csv hull_units.csv selection.csv; do cmp "results/$f" "$base/results/$f"; done
python -B - "$base" <<'PY'
from train_nets import *
import pandas as pd,sys
old=Path(sys.argv[1])
with np.load('split.npz') as z:
    for j,ids in zip(['fit','validation','test'],split()[2:]):assert np.array_equal(ids,z[j])
a,b=(pd.read_csv(path/'sensitivity.csv').drop(columns=['seconds']) for path in (Path('results'),old/'results'))
pd.testing.assert_frame_equal(a,b,atol=2e-8,rtol=1e-6)
for f in ['evaluation','paired','test_models','summary']:
    pd.testing.assert_frame_equal(pd.read_csv('results/'+f+'.csv'),pd.read_csv(old/'results'/(f+'.csv')),atol=2e-8,rtol=1e-6)
with np.load('results/individual.npz') as a,np.load(old/'results/individual.npz') as b:
    assert set(a)==set(b)
    for key in a:
        assert np.array_equal(a[key][:,:4],b[key][:,:4]) and np.allclose(a[key],b[key],atol=2e-6)
PY
diff -qr standalone "$base/standalone"
mkdir "$work/light"
cp -R standalone standalone_demo.py kernel.cpp "$work/light/"
cd "$work/light"
python -B -c 'from standalone_demo import demo;assert demo()==(5274,5400)'
echo "Replayed network checks."
