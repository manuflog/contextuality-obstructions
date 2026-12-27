# Rigidity–contextuality verification suite

Verification scripts for the papers of the rigidity program
(M. Flores Gordillo, 2026):

1. **Exact rigidity certificates for Kochen–Specker sets, the graded flex dictionary, and the
   Peres–Penrose circle** — https://doi.org/10.5281/zenodo.21488473
2. **Geometry and arithmetic of the Kochen–Specker circle** —
   https://doi.org/10.5281/zenodo.21498342
3. **The alphabet theorems: Vanishing sums, conjugate closure and flexible Kochen–Specker witnesses** — https://doi.org/10.5281/zenodo.21498385
4. **A second Kochen–Specker circle, in dimension four** —
   https://doi.org/10.5281/zenodo.21516711
Every claim in the paper carries an evidence label (PROVED / EXACT / NUMERICAL / LITERATURE / OPEN);
each label is backed by one of the scripts here. All exact certificates use rational / ℤ[√2] /
ℤ[ω] arithmetic (sympy ranks over ℚ, or two-prime modular rank bounds at primes where the relevant
quadratic is a residue) — no floating-point tolerances. Numerical results report explicit spectral
gaps.

Requirements: Python 3 with `numpy` and `sympy` (`scipy` for two scripts). Every script is
self-checking and prints PASS/FAIL. Typical runtimes: under 10 s each; a few census stages up to
~40 s (staged via CLI args).

## Core engines
| script | role |
|---|---|
| `flex_dimension.py` | numerical flex-dimension engine (spectral-gap-checked ranks) |
| `exact_rigidity.py` | exact flex certificates over ℚ (integer rays, extended Jacobian) |
| `sic_zoo.py` | ℤ[√2] exact machinery, KS-colorability, Peres-33 / CEG-18 rays |
| `torsion_layer.py` | torsion invariants t₀ (KS-colorability) and τ (forced parity) |
| `torsion_flex.py` | the real/skew block decomposition of the Hermitian rigidity matrix |
| `peres_penrose.py` | the exact Gould–Aravind circle (Laurent arithmetic over ℤ[√2]) |
| `even_cycles.py` | faithful cycle realizations; the C₄/CHSH exception |

## Theorem certificates (script → paper claim)
| script | certifies |
|---|---|
| `cycle_flex_theorem.py` | flex(Cₙ)=2n−8, odd n≥5 (Theorem, every proof ingredient) |
| `cycle_split_theorem.py` | graded split flex_ℝ=n−3, flex_skew=n−5 |
| `cycle_split_general.py` | general-d, both-parity graded split (13 realizations) |
| `sump_mechanism.py` | ΣP=11·I forced by four B₃-orbit tight frames (Schur) |
| `no_degeneration.py` | exact no-degeneration of the circle (456 non-edge Grams > 0 ∀θ) |
| `z2island.py` | the ℤ[√−2] island = Penrose-33; island identification |
| `cabello33.py` | Cabello's 14-basis set is exactly rigid over ℚ(√3) |
| `ks_flex_census.py` | exact rigidity census: Kernaghan's islands, CK-31, a new d=4 set |
| `graph_survey.py` | broad (graph, d) flex survey |
| `hermitian_bilinear.py` | the real block = classical bilinear OR-rigidity (two code paths) |
| `flex_criterion.py` | Maxwell/stress counts do not predict the skew flex |
| `dminus1_bound.py` | the identity flex_ℝ−flex_skew = d−r−(rank A−rank B); the bound ≤ d−1 is false (see `petersen_rankAB.py`) |
| `petersen_rankAB.py` | exact counterexample: Petersen graph in d=3, flex_ℝ−flex_skew = 3 |
| `branch_rank_ineq.py` | rank(A)≥rank(B) counterexample hunt (the inequality is false in general; see `petersen_rankAB.py`) + the pseudoforest lemmas (imported by `branch_rank2.py`) |
| `branch_rank2.py` | rank(A)=rank(B)=|E| proved for 2-degenerate graphs; 3-core reduction |
| `branch_second_order.py` | second-order criterion; Peres-33's flex provably integrates |
| `branch_global.py` | arithmetic points of the circle (real / ℤ[√−2] / Gaussian / no Eisenstein) |

Run any script directly, e.g. `python3 cycle_split_theorem.py`. Scripts with heavy stages take a
CLI argument to run one stage at a time (see each script's docstring).

## Circle geometry / arithmetic / open-problem suite (second wave)
| script | certifies |
|---|---|
| `branch_arith.py` | ring points of the circle exist iff 2 ramifies; 8 special points; d=7 excluded |
| `branch_berry.py` | exact rational per-ray Berry phases; sum zero; abelian holonomy trivial |
| `phi_hunt.py` | the non-abelian eigenphase phi = 2*pi*sqrt(1867)/33 (rotating-frame proof) |
| `lattice_holonomy.py` | section-lattice holonomy map; 1867 = 43^2+3^2+3^2; rank-29 sublattice |
| `branch_imag.py` | Im v(theta) = sin(theta)*y identically; exact imaginarity profiles |
| `alphabet_theorem.py` | d=3 alphabet theorem: four mechanisms, x<->1/x duality, structure theorem |
| `alphabet_d4.py` | d=4 extension: term-alphabet lemma, 16 new mechanisms, no colorable regime |
| `theta_proof.py` | Lemma Z + coset-shift theorem (partial proof of the Theta-coherence lemma) |
| `branch_m3m2.py` | the M2 mirror: circle-stable graph uncolorable; 5 exact points; the new 49-ray exactly-rigid Gaussian core (`stage10` is cache-free; stages 9a-9e need `pip install python-sat`) |
| `stage11_jsplit.py` | the J-splitting: flex = flex_+ + flex_- for any antiunitary self-symmetry; (0,1) at the Penrose modulus; the 49-core breaks conj-symmetry |
| `stage12_jexact.py` | J-splitting eigenvalue facts as exact Laurent identities (no floats): J'-even along the whole family; J-odd at Peres and Penrose |
| `branch_d4flex.py` | the d=4 landscape: 16-mechanism triage; Peres-24 anchor theorem; the M9 circle family (89 rays, exact flex=1) and M10 line family (21 rays, exact flex=2); M12/M13 Moebius-rigid |
| `branch_m9geo.py` | M9 circle geometry: ring-point collapses, imaginarity closed forms, CONSTANT WZ connection with S4-irreducible eigenphase quartic, det W = exp(2pi i 23/35) |
| `branch_m9str.py` | M9 structure card: conjugation loci degenerate+rigid (Hypothesis L inverted in d=4), J-symmetry absent on the greedy core, second-order integration check |
| `branch_d4unique.py` | the d=4 decoupling certificates (8 mechanisms, ~120k exact checks): conditional uniqueness — every modulus-motion two-symbol d=4 family arises from M9 or M10 |
| `branch_intflex.py` | integer-pool flexibility sweep: 2082 exact flex computations, all critical {0,±1}^4 KS cores rigid; the 3 non-minimal decoration flexes diagnosed |
| `branch_m10x.py` | M10's second flex identified: exactly-integrable SO(2) twin-ray rotation (core-local, not pool-portable) => mechanism-level flex(M10)=1=dim V |
| `branch_red.py` | M9 is genuinely new: operator-system irreducible (algebra dim 16 at generic points) + holonomy-inequivalent to the d=3 circle (padded d=3 forces eigenvalue 1; M9 has no rational eigenvalue) |
branch_theta2.py -> gamma_t closed form (dependency of theta_proof.py)

## Hardware results
`hardware_results/exp1_ks_loop_ibm_marrakesh_2026-07-22.ipynb` — executed Colab run of EXP1 (witness
invariance) on ibm_marrakesh (Heron): 297 circuits, 4000 shots. Grand mean Sum<P_j> = 11.0490
(+0.45% of the exact prediction 11) across 3 states x 3 points of the KS moduli circle; analysis in
`hardware_results/HARDWARE_RESULTS.md`. First hardware confirmation of the loop's witness-invariance
theorem.
`hardware_results/exp2_holonomy_ibm_marrakesh_2026-07-22.ipynb` — EXP2 Hadamard-test run: N=4 gives phi/2pi = 0.3174 vs exact sqrt(1867)/33 = 0.3094 (angle survives decoherence); N=8 decohered as predicted. See HARDWARE_RESULTS.md.
`hardware_results/exp2_shortcut_ibm_fez_2026-07-22.ipynb` — constant-connection shortcut (no Trotter error, depth 74): multi-m fit slope 0.3155 vs exact 0.3094 (+2%), cross-machine consistent with marrakesh. See HARDWARE_RESULTS.md.
mechanism_moduli.py -> mechanism audit of the census islands; forward flex theorem
uniqueness_theorem.py -> certified coloring of the M3-line graph; the uniqueness theorem

## Added December 2026
Also used by: *A tower of Kochen–Specker circles: even-dimensional unimodular families and their holonomy* and *Non-rigid critical Kochen–Specker sets in dimensions four to twelve*.

| script | certifies |
|---|---|
| `rank_exact.py`, `rank_exact_W2.py` (helpers `rankJ_circle.py`, `detlib.py`) | flagship: rank J = 156 on the whole circle (about 20 min) |
| `bargmann_all.py` | circle: Bargmann windings of all 3,472 triples |
| `circle_highdeg.py` | circle: integrality of the alphabet at higher-degree points |
| `circle_exact.py` (helper `circle_sep.py`) | nonrigid: global separation of the circles at d = 6, 10, 12 and M9 |
| `aut_pool_m9.py` | d=4: automorphism group of the M9 pool (needs nauty's `dreadnaut`) |
| `d4_mechanisms_2026-12-24/` | d=4: the 21-ray free-pair set and Proposition noX (own README) |
| `sixtorus.py` | tower, nonrigid: exact six-parameter torus of the 280-ray d=6 core (argument `d6galois_core_final.cache.json`) |
| `d6torus_independent_check.py` | tower: independent check that all 3,393 coefficient buckets vanish |
| `ds.py`, `h.py`, `hinge.py`, `explicit.py`, `hinge_examples.json` | nonrigid: direct sums and hinges |
| `tc55_flex.py` (module `flex.py`), `tc55_exact_rank.py` | flagship, nonrigid: the Trandafir–Cabello 55-ray set has flex 0 (exact rank modulo a 61-bit prime) |
| `round6_hidden_symmetry_mixed_flex.py`, `round6_flex_difference_unions.py` | tower Prop. hidden symmetry; flagship flex identity and mixed flex |
| `branch_second_order.py`, `secondorder_mixed_peres24_14.py` | flagship: second-order test; the isostatic corollary holds for pure flexes only |
| `d3_witness_2026-12-24/` | flagship: the 153-ray critical set whose flexes change sum P (own README) |
| `sump_mechanism.py` | flagship: sum P = 11 I on Peres-33 as a signed count of triads |
| `dminus1_bound.py`, `petersen_rankAB.py` | flagship: the bound flex_R - flex_skew <= d-1 is false (Petersen set) |
| `tower_sd_counterexamples_2026-12-24/` | tower: two d=4 cores without S_d (own README) |
| `branch_theta2.py`, `theta_proof.py` | Theta-coherence partial proof (paths fixed) |
