# PhaseHunter

![PhaseHunter](cover.png)

PhaseHunter finds the arrival times of P and S waves in three-component seismograms and says how sure it is of each one.
For every window it returns a probability for each sample, plus the probability that there is no arrival at all. The pick is the
median of that distribution, and the interval comes from its spread after calibration on labelled picks.

<!-- RESULTS -->

## Install

```bash
pip install "phasehunter[data] @ git+https://github.com/crimeacs/PhaseHunter"
```

Python 3.10 or newer. This installs PyTorch, NumPy, SciPy, pandas and ObsPy.

## Pick a recording

```python
from obspy import read
from phasehunter import load, pick_stream

net = load("phasehunter.pt")          # add device="cuda" for a GPU
for pick in pick_stream(net, read("my_recording.mseed"), threshold=0.5):
    print(pick["station"], pick["phase"], pick["time"], pick["low"], pick["high"], pick["probability"])
```

- The stream can hold any number of stations, any sampling rate, and gaps.
- `low` and `high` bound the 68% interval. `probability` is a score from 0 to 1 that there is an arrival. It ranks detections well
  but is not calibrated, so choose the threshold on your own data.
- A station with only a vertical component works too.
- For a plain array of shape `(3, samples)` in Z, N, E order at 100 Hz, use `pick_array`.
- `onset_curves` returns the whole answer for such an array: the probability of every sample and of no arrival, without a
  threshold. Two peaks can mean two arrivals or one uncertain arrival, and the curve cannot say which.

<!-- WEIGHTS -->

## Train and evaluate

Training and evaluation run on [Modal](https://modal.com) GPUs, with data from [SeisBench](https://github.com/seisbench/seisbench):

```bash
modal run benchmark/modal_app.py::fetch --name ETHZ        # download
modal run benchmark/modal_app.py::prepare --name ETHZ      # resample to 100 Hz
modal run benchmark/modal_app.py::leakage                  # recordings shared between datasets
modal run --detach benchmark/modal_app.py::train --name my-run --datasets ETHZ --hours 0.5
modal run benchmark/modal_app.py::compare --datasets ETHZ --runs my-run --split dev
```

Scores use the windows published with the [pick-benchmark](https://github.com/seisbench/pick-benchmark) of Münchmeyer et al.
(2022). `benchmark/verdict.py` holds the pass-or-fail rules, which were written before any test score was computed.

Those scores compare a pick with an analyst's pick, so they cannot show a model that is better than the analyst. Intervals have
the same limit: they say where an analyst would pick. A second test needs no analyst as judge. Two nearby earthquakes leave
nearly the same waveform at a station, and matching the waveforms gives the delay between them to a few milliseconds:

```bash
modal run benchmark/pairs_modal.py::prepare --tag main     # California, 2019 to 2025
modal run benchmark/pairs_modal.py::score --runs my-run --tag main
```

The rules, and what this test cannot see, are at the top of `benchmark/timing.py`.

## Tests

```bash
pip install -e ".[dev,legacy]"
pytest
```

## The 2023 model

The first PhaseHunter is still here, in `phasehunter/model.py`, and its
[published weights](https://huggingface.co/crimeacs/PhaseHunter/tree/main/ckpts) still load:

```python
from phasehunter.model import PhaseHunter   # pip install "phasehunter[legacy] @ git+https://github.com/crimeacs/PhaseHunter"

model = PhaseHunter.load_from_checkpoint("ckpts/30s_STEAD_decay-epoch=196.ckpt").eval()
predictions = model.process_continuous_waveform(stream)   # exactly three components
```

### What we found when we checked it

We ran the published checkpoints on test recordings from their own datasets, next to PhaseNet. Errors are mean absolute errors.

| | STEAD model | ETHZ model | Expected |
|---|---|---|---|
| P error, onset 1.2 s into the window | 0.05 s | 0.04 s | |
| P error, onset 5 s into the window | 0.05 s | 4.02 s | same as above |
| True P time within one stated standard deviation | 12 to 29% | 16% at best | about 68% |
| Noise accepted when 95% of earthquakes are kept | 1% | 3% | |

- **Place in the window.** The ETHZ model only works when the P wave comes about a second after the window starts. Training
  never showed it anything else. STEAD records are too short to test onsets later than 8 s.
- **Error bars.** They are several times too narrow in both models. They do rank picks: a wider spread means a larger error
  on STEAD, and the spread separates noise from earthquakes well.
- **Continuous data.** `process_continuous_waveform` removed the mean across components instead of over time, so the network
  saw input unlike its training data.

The code is repaired: onsets now fall anywhere in the window, the random band-pass and the rotation do what their names say,
and continuous picking prepares data as training does. Each repair has a test in `tests/test_legacy.py`. The published weights
were trained before these repairs and are unchanged, so the limits in the table still apply to them.

## Citation and contact

See [CITATION.cff](CITATION.cff). Questions: anovosel@stanford.edu
