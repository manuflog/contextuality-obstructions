# Contextuality as cohomological obstructions — research program

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21498498.svg)](https://doi.org/10.5281/zenodo.21498498)

**Rigidity program (Zenodo, CC BY 4.0):**
[flagship](https://doi.org/10.5281/zenodo.21488473) ·
[circle geometry](https://doi.org/10.5281/zenodo.21498342) ·
[alphabet theorems](https://doi.org/10.5281/zenodo.21498385) ·
[a second KS circle, in dimension four](https://doi.org/10.5281/zenodo.21516711) ·
[a tower of KS circles](https://doi.org/10.5281/zenodo.21680457) ·
[non-rigid critical KS sets, d = 4 to 12](https://doi.org/10.5281/zenodo.25668658)

The tower paper (version 3, December 2026) climbs the family to dimensions 4, 6, 8, 10 and 12. For
the cores built there the Wilczek–Zee holonomy has the full symmetric Galois group $S_d$. This is
data of the chosen core and lift, **not a law**: version 2 conjectured it for every core with
irreducible coupling, and two cores at $d=4$ refute that.

**December 2026 corrections.** The new versions of the papers correct false statements of the July
versions. Each paper lists its own in a "Changes" or "Corrections" paragraph.

**Obstruction program (Zenodo, CC BY 4.0, posted 2026-07-27):**
[Paper A — MASA context stack](https://doi.org/10.5281/zenodo.21630431) ·
[Paper B — obstruction spectrum](https://doi.org/10.5281/zenodo.21630630) ·
[Paper C — what contextual holonomy detects](https://doi.org/10.5281/zenodo.21633744) ·
[Paper D — observer-context category](https://doi.org/10.5281/zenodo.21630697) ·
[Note — local validity](https://doi.org/10.5281/zenodo.21630739) ·
[Peres–Mermin local systems](https://doi.org/10.5281/zenodo.25668656) ·
[Weyl certificates at d = 8, 16, 32](https://doi.org/10.5281/zenodo.25668660) ·
[What state-independent Weyl tests certify about a qudit](https://doi.org/10.5281/zenodo.25668662)

**Kochen–Specker pools (December 2026):** six further papers, with their own code in
[kochen-specker-pools](https://github.com/manuflog/kochen-specker-pools).

Paper C was held back from the first batch and went up only after three adversarial review
passes; what each pass found, and how each item was closed, is in
[`verification/INDEX.md`](verification/INDEX.md) rather than quietly fixed. It carries a labelled
retraction of an earlier $\sqrt2$ reading, and it says plainly where its own evidence is thin —
two of its sweeps drew no positive instances at all. One item is **not** closed and belongs to
Paper B, which cites a false-certificate artifact that is not in the repository; that is recorded
too.

Repository archive: [10.5281/zenodo.21498498](https://doi.org/10.5281/zenodo.21498498) (concept DOI; it always resolves to the current version)

Reproducibility and artifact companion for a research program framing quantum contextuality as
central-extension / stack-cohomological obstructions. The companion papers, their machine-checkable
verifications, hardware validation, and the supporting software package.

**Author:** Manuel Flores Gordillo · [ORCID 0009-0006-8246-0343](https://orcid.org/0009-0006-8246-0343)

## The papers (`papers/`)
- **Paper A — *The Canonical Class of the MASA Context Stack and the Peres–Mermin Obstruction*.**
  The qubit-vs-odd-qudit contextuality divide is given one geometric origin: a canonical degree-2
  class of **order exactly $n$** on the stack $[X/\mathrm{PU}(n)]$ of maximal abelian subalgebras of
  $M_n(\mathbb{C})$, with an even/odd real shadow through the signed-permutation group $B_n$, and full
  $H^2=\mathbb{Z}/n\oplus\mathbb{Z}_2$.
- **Paper B — *The Obstruction Spectrum of Weyl Context Families and the 2-adic Tower*.**
  The value classification (even/odd dichotomy; fixed value $d/2$) is **due to Abramsky--Cercelescu--Constantin
  (FSCD 2024)**; this program recasts it via an explicit commutator-carry calculus, adds a 2-adic tower
  and a 3-device hardware replication, and gives the obstruction its geometric/cohomological home (Papers A/D).
  The carry invariant has the algebraic form of a Pontryagin-square quadratic refinement.
- **Paper C — *What Contextual Holonomy Detects*.**
  The state sector: the $d=2$ codeword-polytope classification with the exact contextual-fraction
  formula, the $d=4$ tower laws, $\tau$-necessity (verified on twelve states, not proved in general), and the complete $d=4$ facet census
  (61 classes, 23,256 facets, derived twice by independent methods). Carries **Retraction 1**,
  withdrawing an earlier "Tsirelson's $\sqrt2$ sits in the tier-two bounds" reading as a
  normalization artifact — every facet functional in the census is rational.
- **Paper D — *The Observer-Context Category*.**
  Relative facts, the gauge-robust $\mathbb{Z}_2$ switching invariant, the movable cut, and the
  localization of the Frauchiger–Renner cycle.
- **Note — *Local Validity and Contextual Holonomy*.**
  The synthesis: the Copenhagen commitments stated as five structural tenets, each a theorem of the
  companion papers, with every claim mapped to a verification script.

## What's here
- `papers/` — the papers (PDF; sources where applicable). All are **preprints, not peer-reviewed**.
  All are now posted to Zenodo with DOIs (linked above); none is on arXiv, for want of an
  endorsement rather than for want of readiness. Cite the concept DOIs, which always resolve to the
  current version.
- `verification/` — ~60 self-contained Python scripts (V1–V53); **`INDEX.md` is the source of
  truth: it maps every load-bearing claim to its analytic proof and/or its verification script with
  the expected one-line result**, and it records corrections and retractions rather than erasing
  them. Heavy census artifacts (`d4_facet_classes.npz`, `d4_group_seed.pkl`) ship in-repo, so no
  verification requires heavy compute.
- `hardware/` — the $d=2$ Peres–Mermin protocol, 3-device results, and `verify_combined.py` (recomputes
  the $80\sigma$ combined figure from raw per-context correlators).
- `qkernel/` — pointer to the public package repo.

## Selected headline results (see `verification/INDEX.md` for the full ledger)
- **Obstruction spectrum** (Paper B): achievable AvN values exactly $\{0,d/2\}$ (even $d$), $\{0\}$
  (odd $d$) --- **classification due to Abramsky--Cercelescu--Constantin (FSCD 2024)**, recast here via the
  commutator-carry calculus with a 2-adic tower + hardware; geometric home in Papers A/D.
- **Detection equivalence** (note, Thm 3; V44/V45): no noncontextual $\mathbb{Z}_d$ assignment
  $\iff$ a kernel-vector pairing equals $d/2$ $\iff$ odd commutator carry — a theorem, not a
  verified coincidence.
- **Complete $d=4$ facet census** (Paper C; V43): 61 classes / 23,256 facets, derived twice
  independently; with the on-hull lemma, $\mathrm{CF}(\rho)>0 \iff$ a facet is violated,
  unconditionally.
- **Sharp local valuation** (V46): every single commuting context trivializes over $\mu_d$ (even
  $d$) and $\mu_{2d}$ (odd $d$, sharp) — local classicality is exact, with the sharp value group
  and an even/odd inversion of the naive expectation.
- **Collapse** (V37/V40): under Born statistics, repeatability, and full commutant covariance, each
  projective-block instrument belongs to a one-parameter **affine depolarizing family** with exact
  complete-positivity interval $-1/(r^2-1)\le p\le 1$ per rank-$r$ block; **Lüders is the unique
  single-Kraus member**. The classical twin is the affine family $T_t=tI+(1-t)J/m$,
  $-1/(m-1)\le t\le1$, whose deterministic member is identity/Bayes (for $m\ge3$; the swap is a second
  deterministic member at $m=2$). This is a *characterization of admissible instruments conditional on
  those axioms* — not a derivation of outcome occurrence or a solution of the measurement problem.
- **Observer sector** (Paper D; V38/V39): relative facts survive Wigner enlargement; the
  Frauchiger–Renner cycle is localized (trivial switch holonomy; the state-sector exit is a single
  CHSH facet, $\mathrm{CF}=1/6$ exactly). The observer structure is an **observer-context category**
  (switches are isomorphisms; refinement isometries are non-invertible), not a groupoid.

## Quick reproduce
```bash
cd verification
python verify_cert8.py      # Paper B attainment, d=8:  ALL CHECKS PASS (S=4)
python verify_cert16.py     # Paper B attainment, d=16: PASS (S=8)
python criterion.py         # Paper B Thm Q: odd-Q criterion on Z_d-cycles
python Wformula.py          # Paper B Thm W: value-bit formula, 0 violations
python thmG_general.py      # Paper A Thm G: order exactly n (dimension-independent)
python d4_facet_census.py   # Paper C census: 61 classes / 23,256 facets, on-hull lemma
python solvability_equivalence.py  # Note Thm 3: detection equivalence (V44)
python mu_d_valuation.py    # Sharp local valuation, even/odd inversion (V46)
cd ../hardware && python verify_combined.py   # 3-device combined S = 4.76 (80σ shot-noise only; ~7σ systematics-aware, see hardware/COMPATIBILITY.md)
```

## Contact & citation
Manuel Flores Gordillo — manuel.flores@columbia.edu · [ORCID 0009-0006-8246-0343](https://orcid.org/0009-0006-8246-0343).
See `CITATION.cff`. The `qkernel` package is at https://github.com/manuflog/qkernel.

## License
This repository is dual-licensed:
- **Code** (`verification/`, `hardware/*.py`) — **Apache-2.0** (`LICENSE`), matching the `qkernel`
  package.
- **Papers** (`papers/*.pdf`) — **CC-BY-4.0** (`papers/LICENSE`): free to share and adapt with
  attribution. The author retains copyright.

## Requirements
Python 3.10+, `numpy`, `sympy`; a few scripts additionally use `scipy`
(`verification/requirements.txt`). The core canonical set runs with
`bash verification/run_all.sh` (expect `23/23 canonical verifications passed`); every other script is
standalone with its expected output pinned in `INDEX.md`.

## Status & honesty
Claims are labelled verified / analytic / open in `verification/INDEX.md` and in the papers.
See `CLAIMS.md` (per-claim status + external dependencies), `KNOWN_LIMITATIONS.md`, `PROOF_DEPENDENCIES.md`, and `REPRODUCIBILITY.md`. An independent, no-shared-code re-derivation of the core lives in `independent_verification/`.
Open problems are flagged as such there (e.g. Paper B generativity closed form; Paper A Yu–Oh scope / gerbe refinement; the
general-$d$ facet census; the cohomological home of KCBS-type contextuality). Retractions and
corrections are recorded, not erased — the ledger includes retracted claims and the artifacts that
caused them. This companion contains no internal working notes — only the papers, the canonical
verifications, and the hardware artifacts.
