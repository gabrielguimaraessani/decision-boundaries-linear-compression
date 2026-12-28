#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R residual rig_new square_new two_new "$work/"
cd "$work"
mkdir replay
python -B residual/cache/guard.py
python -B residual/cache/complete.py
for f in guard.bin different_labels.csv complete.csv; do cmp "residual/cache/$f" "$base/residual/cache/$f"; done
python -B residual/box_rank.py
for f in crossings.csv classification.csv; do cmp "residual/results/$f" "$base/residual/results/$f"; done
python -B rig_new/verify.py residual replay/six.csv
cmp replay/six.csv rig_new/six.csv
python -B residual/contrast/verify.py residual replay
cmp replay/classes.csv residual/contrast/classes.csv
cmp replay/checks.csv residual/contrast/checks.csv
python -B square_new/check.py residual --out replay
cmp replay/bounds.csv square_new/bounds.csv
for k in 2 10; do
    python -B square_new/spheres.py residual --rank "$k" --out replay
    cmp replay/spheres$k.csv square_new/spheres$k.csv
done
python -B residual/envelope.py
python -B - "$base" <<'PY'
import numpy as np,sys
with np.load('residual/results/envelopes.npz') as a, np.load(sys.argv[1]+'/residual/results/envelopes.npz') as b:
    assert len(a)==478 and set(a)==set(b) and all(np.array_equal(a[k],b[k]) for k in a)
PY
cp two_new/terms.npz two_new/gram.npz replay/
python -B two_new/exact.py residual square_new --out replay
cmp replay/exact.csv two_new/exact.csv
cmp replay/curve.csv two_new/curve.csv
echo "Replayed mathematical certificates."
