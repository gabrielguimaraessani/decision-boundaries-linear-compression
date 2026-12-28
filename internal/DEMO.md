# Compact Digits inference

These are 15 separate experimental student classifiers. Every classifier already includes the original first layer, a 24-projection quadratic replacement and the readout. The folder names refer to the teacher architectures. This is not an ensemble. Each student weighs 75,912 bytes. No original teacher arrays are used for inference.

## Start with NumPy

Use Python 3.12, NumPy and scikit-learn. The demo uses scikit-learn only to load the 8-by-8 Digits examples. From the unpacked folder run

    python -B portable.py

The reference run scored 5,279 correct predictions out of 5,400. This repeats the same 360 held-out Digits images across 15 models. For inference alone, only NumPy is required.

    from portable import MODEL_DIR, load_weights, predict
    weights = load_weights(MODEL_DIR / "net_0256_11.bin")
    # x is an n by 64 array of row-major pixels on [0,1].
    # Divide the Digits integer values by 16 before calling predict.
    labels = predict(x, weights)

For a native demonstration on little-endian x86-64 Linux with GCC 14 and C++17, run

    python -B refined_demo.py

Only use the matching, trusted parameter files. Verify SHA256SUMS before use where available. The C++ path assumes correctly sized contiguous data. NumPy and C++ can round differently at ties. No demonstrated latency applies to another machine without a fresh benchmark.

## Data and scope

The three saved blocks are stored in row-major little-endian float32 form, in the order shown in portable.py. The second block computes z = hP+q and t = zU+z²C+c, with coordinatewise squaring. The final map acts on ReLU(t). The test indices in refined/test.npy refer to scikit-learn load_digits in its standard order. See [dataset description](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

All 15 students were selected by validation hidden error among 20, 80, 320, 1280 and 5120 L-BFGS steps. All selected the last fit. The prior 80-step comparison is in the full research archive. This is an exploratory classification experiment. No exact decision guarantee applies to these fitted students.
