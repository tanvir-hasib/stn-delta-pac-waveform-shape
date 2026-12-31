# Extra simulated studies: cases and rules

Written before any of these studies was run. Everything here is **exploratory** and was planned after the Oxford result was known. The registered result and the registered cut-off do not change.

**Questions**
1. Does the test find true delta–beta coupling when the delta wave is also sharp?
2. How small can the coupling be?
3. Does the test stay free of false alarms when the sharp wave is not built like our artificial signals?

**Size:** 40 studies per case, 13 patients each, with the recording lengths and beta levels of the Oxford resting data. Delta–beta only.

**Verdict in each study:** the registered one, Z ≥ 4.5, corrected p < 0.05, and p < 0.05 without the two strongest patients. Only one pair is simulated, so p is multiplied by 3, the strictest Holm step.

| Case | Delta wave | Coupling | Other |
|---|---|---|---|
| smooth_k10, k20, k30, k50 | smooth | 10, 20, 30, 50% | |
| moderate_k0, k30 | 5 weak harmonics | 0, 30% | |
| sharp_k10, k20, k30, k50 | 27 harmonics (earlier "very sharp" case) | 10, 20, 30, 50% | |
| sharp_k30_pulse | very sharp | 30% | heartbeat pulse wave |
| together_k30 | sharp only while coupling is strong | 30% on average | coupling and shape change together |
| transient_k0, k30 | separate fast-rise, slow-decay waves at irregular times, not a sum of harmonics | 0, 30% | |
| irregular_k0, k30 | 1–4 Hz, no steady rhythm, moderately sharp | 0, 30% | |
| asymmetry_k0, k30 | very sharp, asymmetry drifts over time | 0, 30% | |
| tremor_k0, k30 | smooth | 0, 30% | strong non-sinusoidal 4–5.5 Hz tremor |
| longburst_k0, k30 | smooth | 0, 30% | narrow-band beta with long bursts |
| weakbeta_k30 | smooth | 30% | half the beta amplitude |
| weakdelta_k30 | smooth | 30% | half the delta amplitude |

**Rules for reading the results**
- *Detection:* at least 80% of studies detected = the test finds this coupling; 50–79% = sometimes; below 50% = it cannot be relied on.
- *False alarms (k0 cases):* 3 or more of 40 studies called "more than waveform shape" = the test fails for that kind of signal, and the paper must say so.
- *Oxford result (Z = −1.29):* for each 30% case, the data argue against such coupling only if −1.29 is below the 5th percentile of Z in that case. If this fails for the sharp cases, the paper's statement against 30% coupling must be limited to smooth delta waves.
- All cases are reported, whatever they show.

---

# Results (added after the run, 31 December 2026)

All 24 cases: `results/simulated_extra_summary.csv` and `simulated_extra_studies.csv`. No rule was changed.

Not in the plan, added afterwards: a mixed Oxford-size study in which the five patients with raised 2:1 or 3:1 locking in the real data (G23, G28, G30, XG37, XG39) had strong tremor and the other eight did not. With 30% coupling, 32 of 40 studies were detected with smooth delta (5th percentile of Z 3.93) and 23 of 40 with very sharp delta (3.56). Without coupling, 0 of 40. In the real data, Z without these five patients was -0.56 (p = 0.73).
