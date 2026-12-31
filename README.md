# Delta phase–amplitude coupling in the subthalamic nucleus: a shape-matched test

Code, results and figures for *"Delta waveform shape can account for apparent delta–beta coupling in the subthalamic nucleus in Parkinson's disease"* (Hasib, Shunmugam, Muthusamy, Vengadasalam; manuscript in preparation, not peer reviewed).

**Question.** Is delta–beta coupling in STN local field potentials stronger than the shape of the delta wave alone can produce?

**Answer.** Not in these data. In Düsseldorf (discovery, 20 patients) and in a registered test in Oxford (13 patients), coupling did not exceed waveform shape, with any choice of contact pair. Apparent coupling in the standard test was common but changed with the contact pair. Weak coupling cannot be excluded.

| Rest, off medication, delta–beta | Standard test | Beyond waveform shape |
|---|---|---|
| Düsseldorf (exploratory) | z = 6.85, corrected p < 0.001 | Z = −1.55, p = 0.93 |
| Oxford (registered) | z = 0.41, p = 0.31 | Z = −1.29, p = 0.90 |

Registration: https://osf.io/scgwx (31 December 2026). `notebooks/12_oxford_main_test.ipynb` is the executed registered run. Do not change it.

## Folders

| Folder | Content |
|---|---|
| `paper/` | Figures and graphical abstract (the manuscript itself is not included) |
| `notebooks/` | All analysis notebooks, with their outputs, in the order they were made |
| `figures_code/` | Scripts that compute the figure values and draw every figure |
| `simulations/` | Simulated studies: `run_rest.py` and `run_stepping.py` set the cut-off and limits; `run_extra.py` (exploratory, rules in `extra_plan.md`) varies coupling strength and signal type |
| `contact_pairs/` | Exploratory check of all other contact pairs (rules in `pairs_plan.md`) |
| `validation/` | `check_artificial_signals.py`: properties of the artificial signals, number of closest signals, difference between centres; `existing_check.py`: comparison with an existing safeguard against spurious coupling |
| `results/` | Values per patient and per simulated study |

Notebooks 01–08 and 11 are the exploratory Düsseldorf stage. 09 and 10 prepare the Oxford data, 12 is the registered test, and 13 is an exploratory comparison of the centres.

## Data

No recordings are included. Download them from the original sources and respect their licences:

- Düsseldorf: OpenNeuro ds004998, https://doi.org/10.18112/openneuro.ds004998.v1.2.2 (CC0)
- Oxford, rest: NEMAR nm000446, https://doi.org/10.82901/nemar.nm000446 (CC BY-SA 4.0)
- Oxford, stepping: NEMAR nm000441, https://doi.org/10.82901/nemar.nm000441 (CC BY-NC-SA 4.0)

## Reproduce

```bash
pip install -r requirements.txt
```

1. Set the data paths in the first cell of the notebooks and run them. The number at the front of each file name was added for this repository; files that the notebooks write keep their names.
2. Copy `stn_signals_with_heartbeat.npz` (notebook 11), `oxford_rest_signals.npz` and `oxford_stepping_signals.npz` (notebook 09) into `data/`.
3. Compute and draw:

```bash
python figures_code/compute.py        # about 20 minutes on two cores
python figures_code/make_figures.py   # writes the figures into paper/
```

The peak counts in Fig. 3d are typed in from the outputs of notebooks 08 and 12.

Contact pairs: `contact_pairs/prepare_dusseldorf_pairs.py`, `prepare_oxford_pairs.py`, then `run_pairs.py`.

Simulated studies (optional, several hours): `python simulations/run_rest.py 40` and `python simulations/run_stepping.py 40`.

## Use of AI

Claude (Anthropic) was used to help write and test the code, and draft the manuscript.
