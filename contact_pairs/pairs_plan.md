# Other contact pairs: choices and rules

Written before coupling was computed in any pair other than the registered ones. **Exploratory**, planned after the Oxford result was known. The registered result, pairs and cut-off do not change.

**Question:** does the main conclusion (no delta–beta coupling beyond waveform shape) depend on which contact pair was used?

**Data:** rest, off medication, heartbeat kept, delta–beta only. 20 Düsseldorf and 13 Oxford patients. Cleaning, tests and limits as in the registered analysis. A pair needs at least 120 s (Düsseldorf) or 100 s (Oxford) of usable signal. Beta level uses the same formula as before.

**Pairs available**
- Düsseldorf: neighbouring pairs (0-1, 1-2, 2-3) and skip-one pairs (0-2, 1-3) on both sides, if the contacts are marked good.
- Oxford: the pairs the plan allows (labelled side only, skip-one). Neighbouring pairs exist only where single contacts were stored (G33, G34, K6), so no neighbouring-pair group is possible there.

**Choices tested as a group.** Patients without such a pair are left out of that choice, and the number is reported.

| | Düsseldorf | Oxford |
|---|---|---|
| Registered / main | most beta, neighbouring | most beta, skip-one |
| B. Next pair, same side | second most beta, neighbouring | the other skip-one pair |
| C. Other side | most beta, neighbouring | most beta, skip-one |
| D. Least beta | least beta of all neighbouring pairs | least beta of all skip-one pairs |
| E. Other spacing | most beta, skip-one, same side | not possible |
| F. All pairs | mean z over all neighbouring pairs | mean z over all skip-one pairs |
| G. Random | one random pair per patient of the type above, 2000 times | same |

**Rules**
- Verdict for B–E: the registered one (Z ≥ 4.5, 3 × p < 0.05, p < 0.05 without the two strongest patients). F is described with Z and p only, because pairs of one patient are not independent.
- *The main conclusion does not depend on the pair* if no choice B–E is called "more than waveform shape" and fewer than 5% of the random picks are.
- *Standard test:* report the share of random picks with p < 0.05. At least 80% = apparent coupling is found with most pairs; 20% or less = it is not; in between = it depends on the pair.
- *Spacing:* if the standard test in Düsseldorf is no longer significant with skip-one pairs (E), spacing is a possible reason for the difference between centres. If it stays significant, spacing alone is an unlikely reason.
- Everything is reported, whatever it shows.

**Note, added before any coupling was computed:** "most beta" uses the exact earlier rule of each centre. In Düsseldorf, pairs without beta above background count as equal and the first one is used (this matters for FIyfdR). One pair per patient can appear in more than one choice.

---

# Results (added after the run)

242 pairs were tested (182 Düsseldorf, 60 Oxford); waveform shape was matched in all. Tables: `results/contact_pairs_groups.csv`, `contact_pairs_patients.csv`, `contact_pairs_random.csv`. Figure 7.

- **Main conclusion:** does not depend on the pair. No choice B–E exceeded waveform shape (highest Z 0.82, Oxford B), and none of the random picks did (highest Z 2.04).
- **Standard test, Düsseldorf:** 94.5% of random picks significant (98.8% with skip-one pairs), so apparent coupling is found with most pairs. Choice B was not significant (z = 0.58, p = 0.27).
- **Standard test, Oxford:** 75% of random picks significant, so it depends on the pair. The registered pair was not significant (z = 0.41, p = 0.31), but the next pair on the same side was (z = 5.37, p < 0.001). An added check showed that this stays significant without the four strongest patients (p = 0.003).
- **Spacing:** skip-one pairs in Düsseldorf stayed significant (z = 6.38), so spacing alone is an unlikely reason for the difference between centres.
