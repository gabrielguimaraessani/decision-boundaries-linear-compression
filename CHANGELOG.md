# Changelog

## [1.1.0] - 2026-12-29

- Added page 15, *Beyond the quadratic coefficient*: the cubic correction to the positive quadratic local loss, R_m(h) = (1/2) Lambda h^2 + (1/2) C h^3 + O(h^4) for m below the rank of the tangential half Hessian, with Lambda = 2 C_m the optimal spectral interval length of Theorem 1, and the mixed endpoint example.
- Consolidated the full higher-order proofs as Appendix B, *The cubic correction to positive quadratic loss* (pages 16-24), and Appendix F, *Higher-order loss near a smooth binary decision boundary* (pages 25-31). The labels B and F and the internal section and equation numbers of the earlier working manuscript are kept; equation tags are prefixed (B.1)-(B.9) and (F.1)-(F.5) so that references inside each appendix are unambiguous.
- Reconciled notation: the spectral length written D in Appendix B equals 2 C_m = d_m of Theorem 1 and page 6, and is written Lambda on page 15. Appendix F states that its D (a polynomial degree or the kernel dimension d - m) is unrelated.
- Replaced the former script pointer of Appendix B by `higher_order/cubic.py`, with recorded output in `higher_order/cubic.txt`, and added `higher_order/check_examples.py` for older leading-order examples.
- Removed working-draft labels and references to unpublished companion notes; cross-references now point to pages and appendices of this preprint.
- Pages 1-14 keep the content and layout of v1.0.0, apart from the version label, the date (29 December 2026) and one reading pointer on page 1. The preprint now has 31 pages.
- The data, certificates, figures, trained models and the standalone CPU inference demo `digits-quadratic-cpu` are unchanged from v1.0.0.
- Version DOI (v1.1.0): [10.5281/zenodo.25764442](https://doi.org/10.5281/zenodo.25764442) ([Zenodo record](https://zenodo.org/records/25764442)). Previous version v1.0.0: [10.5281/zenodo.25728913](https://doi.org/10.5281/zenodo.25728913). Concept DOI (all versions): [10.5281/zenodo.25728912](https://doi.org/10.5281/zenodo.25728912).

## [1.0.0] - 2026-12-28

- Initial public release of the 14-page preprint with proofs, mathematical supplements, certificates, verification code, data, trained models and CPU timing records.
- Version DOI: [10.5281/zenodo.25728913](https://doi.org/10.5281/zenodo.25728913). Concept DOI (all versions): [10.5281/zenodo.25728912](https://doi.org/10.5281/zenodo.25728912).
