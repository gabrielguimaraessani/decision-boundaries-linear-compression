# Decision boundaries under linear compression · v1.1.0

How much of a classifier's decisions can be preserved when its input is seen through a small number of linear measurements? The note separates exact agreement, worst-case loss near a regular decision boundary and agreement on a test set.

Version 1.1.0 extends v1.0.0 ([10.5281/zenodo.25728913](https://doi.org/10.5281/zenodo.25728913)) with the cubic correction to the positive quadratic local loss. When m is below the rank of the tangential half Hessian, R_m(h) = (1/2) Lambda h^2 + (1/2) C h^3 + O(h^4), where Lambda = 2 C_m is the optimal spectral interval length of Theorem 1 and C is the smallest uniform error of linear approximation to a cubic boundary term on balanced endpoint sets. Page 15 states the result and a mixed example in which measurements combining both endpoint blocks are necessary. Appendix B (pages 16-24) gives the full proof, including repeated eigenvalues, several minimizing intervals, an algebraic test for vanishing correction and the sharp fourth-order coefficient of the mixed family. Appendix F (pages 25-31) determines the leading loss when the quadratic term vanishes or higher orders dominate, and gives a sharp finite degree cutoff for algebraic boundaries. The appendices consolidate the proof supplements labeled Appendix B and Appendix F in the earlier working manuscript. Pages 1-14 keep the content of v1.0.0.

Zenodo record (v1.1.0): [https://zenodo.org/records/25764442](https://zenodo.org/records/25764442). Version DOI (v1.1.0): [10.5281/zenodo.25764442](https://doi.org/10.5281/zenodo.25764442). Concept DOI (all versions): [10.5281/zenodo.25728912](https://doi.org/10.5281/zenodo.25728912).

The release includes the English preprint (31 pages), proofs and mathematical supplements, certificates, verification code, data, trained models and CPU timing records. The attached `digits-quadratic-cpu-v1.0.0.zip` is the standalone portable C++/Python CPU inference demo with the 15 refined students, unchanged from v1.0.0. For a clean replay, extract the release ZIP, check the files with `sha256sum -c SHA256SUMS` and follow README.md.

The results are exploratory and await independent review. The 20 frozen rational teachers and split indices in `residual/arrays/` are byte-identical to those of the companion studies *Input Rank and Activation Degree in Rational Network Compression* and *Ordered differences and neural compression*; their original training history is unavailable.

Author — Gabriel Magalhães Nunes Guimarães · ORCID 0000-0001-6289-2233

License — CC BY 4.0

Repository — https://github.com/gabrielguimaraessani/decision-boundaries-linear-compression

Related works — https://doi.org/10.5281/zenodo.25727470 · https://doi.org/10.5281/zenodo.25728463 · previous version https://doi.org/10.5281/zenodo.25728913
