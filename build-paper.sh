#!/bin/sh
set -eu
cd "$(dirname "$0")"
name=$(basename "$(cat paper/filename.txt)" .pdf)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/paper"
cp paper/*.tex "$work/paper/"
cp -R figures "$work/"
(
    cd "$work/paper"
    for i in 1 2; do
        pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex > build.log || { tail -60 build.log; exit 1; }
    done
    grep -E "Overfull" main.log || true
    if grep -E 'undefined references|There were undefined|multiply defined' main.log; then exit 1; fi
)
cp "$work/paper/main.pdf" "$name.pdf"
echo "Built $name.pdf"
