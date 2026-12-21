# PhaseHunter

![How PhaseHunter 1.0 reads a seismogram, from three traces to a P and an S time with intervals](docs/how-it-works.gif)

PhaseHunter finds the arrival times of P and S waves in three-component seismograms and says how sure it is of each one.
For every window it returns a probability for each sample, plus the probability that there is no arrival at all. The pick is the
median of that distribution, and the interval comes from its spread after calibration on labelled picks.

**[Watch it run live on a seismometer in Hawaii](https://crimeacs.github.io/writing/phasehunter-live/)**, in your browser.

## How it works

The animation shows the published weights reading one real recording: a magnitude 3.9 earthquake off the island of Hawaii on
15 December 2026, at station HV.AIND. The rows are the network's own activations, and all of them share one time axis.

1. **Input.** Thirty seconds of ground motion in three directions, at 100 samples a second. Each component loses its mean, and
   the window is divided by its largest standard deviation.
2. **Encoder.** Convolutions shorten the recording in four steps, from 3,000 samples to 24 steps of 1.28 seconds.
3. **Attention.** Four attention layers compare every step with every other, so any part of the recording can inform any other part.
   Positions are relative, so the network is not tied to one place in the window.
4. **Decoder.** The network returns to 100 samples a second. Links from the encoder bring back the fine timing.
5. **Output.** For P and for S, a softmax gives one probability to every sample and one to "no arrival". They add up to 1.
6. **Pick.** The pick is the median of that distribution after calibration on labelled picks. The 68% interval comes from the
   same distribution. In the animation it is ±0.02 s for P and ±0.03 s for S.

Long recordings are read in 30-second windows that start every 10 seconds, and repeated detections are merged. The network is in
[`phasehunter/net.py`](phasehunter/net.py), the picking in [`phasehunter/stream.py`](phasehunter/stream.py) and the calibration
in [`phasehunter/calibration.py`](phasehunter/calibration.py).

## Results

On these four test sets PhaseHunter 1.0 is closer to the analysts' picks than the other models we compared in 14 of 16 scores.
The other two are ties: the average P error on STEAD and the root mean square S error on ETHZ, both against SeisT. Its 68%
intervals contain the analyst's time 63 to 70% of the time when calibrated on the same dataset.

| Test set | Phase | PhaseHunter 1.0 | Best other model | Picks | Analyst inside the 68% interval |
|---|---|---|---|---|---|
| STEAD | P | 0.049 / **0.153** | 0.050 / 0.178 | 65,440 | 68% |
| STEAD | S | **0.084** / **0.201** | 0.093 / 0.227 | 94,627 | 69% |
| ETHZ | P | **0.041** / **0.174** | 0.081 / 0.268 | 9,766 | 70% |
| ETHZ | S | **0.086** / 0.329 | 0.110 / 0.342 | 6,353 | 66% |
| INSTANCE | P | **0.168** / **0.532** | 0.205 / 0.674 | 342,513 | 67% |
| INSTANCE | S | **0.184** / **0.462** | 0.221 / 0.561 | 209,935 | 67% |
| GEOFON | P | **0.343** / **0.766** | 0.385 / 0.846 | 89,227 | 68% |
| GEOFON | S | **0.555** / **0.998** | 0.619 / 1.093 | 1,334 | 63% |

Mean absolute error / root mean square error against the analyst's pick, in seconds. Bold marks a win. "Best other model" is the
lowest number from any of these: the tables of [Münchmeyer et al. (2022)](https://doi.org/10.1029/2021JB023499), the downloadable
PhaseNet and EQTransformer weights for that dataset, and the three sizes of [SeisT](https://doi.org/10.1109/TGRS.2024.3371503)
(`combined_s`, `_m` and `_l` in SeisBench 0.13). The downloadable models ran on the same windows as ours, before and after the
same calibration. The two numbers in a cell can come from different models.

- **How it was tested.** The pass-or-fail rules were fixed before training, and PhaseHunter was scored on the test sets once. We
  trained three models from different random seeds. A win means that the worst of the three is better by more than the spread
  between them. SeisT was missing from the first version of this table and was added under the same rule on 20 December 2026.
- **What is not equal.** PhaseHunter was trained on five datasets together (these four and Iquique). PhaseNet and EQTransformer
  were trained on one each. SeisT was trained on STEAD, INSTANCE, CREW and CEED, so ETHZ and GEOFON are new to it.
  Recordings that appear in another dataset's validation or test set were removed from our training.
- **Where another model is better.** On GEOFON, SeisT is better at telling P from S (Matthews correlation 0.88 against 0.86).
- **Not compared.** PhaseNet+, EQCCT and Skynet, which can also be downloaded.
- **Noise.** Set to keep 95% of earthquakes, it rejects over 99.9% of noise on STEAD, 98.6% on ETHZ, 98.0% on INSTANCE and
  97.1% on GEOFON.

### Limits

- **Intervals on your data.** The published weights carry one calibration for data of unknown origin. On validation data its 68%
  intervals held 65 to 71% of analyst picks in most cases, but only 59% for S waves on ETHZ and GEOFON.
- **Not better than an analyst.** In a test on 2019 to 2025 California earthquakes that does not use the analyst as judge,
  PhaseHunter placed arrivals as accurately as the network's routine picks, not more accurately. In Northern California it was
  more consistent from one similar earthquake to the next (P 14 to 15 ms against 19 ms, S 40 to 46 ms against 71 ms). In
  Southern California the difference was within the error of the test.
- **Dense aftershocks.** In the first hour after the 2019 M6.4 Ridgecrest earthquake it found 56 to 57% of 2,803 analyst picks
  when every model was allowed 2,000 picks. PhaseNet and EQTransformer weights found 53 to 57%, so this is a tie.
  SeisT was not run here.

## Install

```bash
pip install "phasehunter[data] @ git+https://github.com/crimeacs/PhaseHunter"
```

Python 3.10 or newer. This installs PyTorch, NumPy, SciPy, pandas and ObsPy.

## Pick a recording

```python
from obspy import read
from phasehunter import load, pick_stream

net = load()          # downloads the weights once; add device="cuda" for a GPU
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

## Weights

`load()` downloads the weights (11 MB, 2.7 million parameters) from [Hugging Face](https://huggingface.co/crimeacs/PhaseHunter)
the first time and checks them against their hash. They are the seed with the best validation score, under Apache-2.0. The code
is under GPL-3.0.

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

![The 2023 model: copies of the input go through four masked subnetworks, and the spread of their answers is the uncertainty](cover.png)

It predicted each arrival time many times with different parts of the network masked, and took the spread as the uncertainty.
The method is described in Williams, Beroza, Pace and Novoselov (2023), *Deep learning probabilistic regression for onset time
determination*, [DTIC technical report AD1211554](https://apps.dtic.mil/sti/html/trecms/AD1211554/index.html). The models in that
report were trained on International Data Center data, so they are not the two published here. PhaseHunter 1.0 keeps the aim, an
arrival time with an uncertainty, but predicts the whole distribution in one pass.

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

See [CITATION.cff](CITATION.cff). For the original method, cite the 2023 report above. Questions: anovosel@stanford.edu
