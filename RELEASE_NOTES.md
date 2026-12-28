# Decision boundaries under linear compression · v1.0.0

How much of a classifier's decisions can be preserved when its input is seen through a small number of linear measurements? The note separates exact agreement, worst-case loss near a regular decision boundary and agreement on a test set.

For exact decisions, a finite tree of proper rational tests must retain a full-width comparison under independence assumptions. At a regular binary crossing, with m further fixed measurements, even an arbitrary deterministic decoder cannot improve the leading worst-case regret of a centered sum of m signed squares, and the best split of signs depends on the budget. Finite certificates cover 478 boxes. In a distinct empirical study, fifteen trained ReLU networks on scikit-learn Digits admit a compact hidden-block approximation with 26 label changes in 5,400 paired comparisons and median 6.81x acceleration; a longer refit reduces the changes to 15 at the same size.

The release includes the English preprint (14 pages), proofs and mathematical supplements, certificates, verification code, data, trained models and CPU timing records. The attached `digits-quadratic-cpu-v1.0.0.zip` is a standalone portable C++/Python CPU inference demo with the 15 refined students. For a clean replay, extract the release ZIP, check the files with `sha256sum -c SHA256SUMS` and follow README.md.

The results are exploratory and await independent review. The 20 frozen rational teachers and split indices in `residual/arrays/` are byte-identical to those of the companion studies *Input Rank and Activation Degree in Rational Network Compression* and *Ordered differences and neural compression*; their original training history is unavailable.

Author — Gabriel Magalhães Nunes Guimarães · ORCID 0000-0001-6289-2233

License — CC BY 4.0

Repository — https://github.com/gabrielguimaraessani/decision-boundaries-linear-compression

Related works — https://doi.org/10.5281/zenodo.25727470 · https://doi.org/10.5281/zenodo.25728463
