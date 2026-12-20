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
- `low` and `high` bound the 68% interval. `probability` is the chance that there is an arrival.
- A station with only a vertical component works too.
- For a plain array of shape `(3, samples)` in Z, N, E order at 100 Hz, use `pick_array`.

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

<!-- AUDIT -->

## Citation and contact

See [CITATION.cff](CITATION.cff). Questions: anovosel@stanford.edu
