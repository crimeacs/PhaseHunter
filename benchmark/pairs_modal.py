"""The similar-earthquake test on Modal. The rules are in timing.py.

modal run benchmark/pairs_modal.py::prepare --years 2018 --tag dev          # plumbing, never reported
modal run benchmark/pairs_modal.py::score --runs all-s0,all-s1,all-s2 --tag main
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
app = modal.App("phasehunter-pairs")
volume = modal.Volume.from_name("phasehunter", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy<2", "scipy", "pandas", "obspy", "pyarrow==18.1.0", "seisbench", "huggingface_hub")
    .add_local_dir(ROOT / "phasehunter", "/repo/phasehunter")
    .add_local_dir(ROOT / "benchmark", "/repo/benchmark")
)  # fmt: skip
FOLDER, SAMPLES = Path("/data/pairs"), 12288
SOURCE = dict(repo_id="AI4EPS/CEED", repo_type="dataset")


@app.function(image=image, volumes={"/data": volume}, timeout=1800, cpu=2, memory=16384, max_containers=24, retries=2)
def read_shard(path: str, rows: list[int], out: str):
    """The chosen rows of one shard as half-precision waveforms, each scaled to its own maximum."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    file = pq.ParquetFile(hf_hub_download(filename=path, **SOURCE))
    rows, at, done = np.asarray(rows), 0, 0
    wave = np.zeros((len(rows), 3, SAMPLES), np.float16)
    names = []
    for batch in file.iter_batches(batch_size=256, columns=["waveform", "event_id"]):
        mine = rows[(rows >= at) & (rows < at + len(batch))] - at
        for r in mine:
            x = np.stack([np.asarray(c, np.float32) for c in batch.column("waveform")[int(r)].as_py()])
            x = np.nan_to_num(x)[[2, 1, 0]]  # stored E, N, Z; this repository uses Z, N, E
            wave[done] = x / max(float(np.abs(x).max()), 1e-20)
            names.append(str(batch.column("event_id")[int(r)].as_py()))
            done += 1
        at += len(batch)
    assert done == len(rows), (path, done, len(rows))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, wave=wave, event=np.array(names))
    volume.commit()
    return out


@app.function(image=image, volumes={"/data": volume}, timeout=7200, cpu=4, memory=65536)
def prepare(
    years: str = "2019,2020,2021,2022,2023,2024,2025", tag: str = "main", limit: int = 40000, families: bool = False
):
    import sys

    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/repo/benchmark")
    from timing import choose_families, choose_pairs

    for net in ("ncedc", "scedc"):
        parts = [
            pd.read_parquet(hf_hub_download(filename=f"{net}/{y}/index.parquet", **SOURCE)) for y in years.split(",")
        ]
        d = pd.concat([p.assign(year=y) for p, y in zip(parts, years.split(","))], ignore_index=True)
        begin = pd.to_datetime(d["begin_time"], format="ISO8601")
        for k in "ps":  # analyst picks on the waveform's sample grid, without rounding
            d[k] = (pd.to_datetime(d[f"{k}_phase_time"], format="ISO8601") - begin).dt.total_seconds() * 100
        use = (
            (d.component == "ENZ") & d.instrument.isin(["HH", "EH", "BH", "DP"]) & (d.raw_sampling_rate >= 100)
            & (d.coverage >= 0.99) & (d.event_type == "earthquake") & (d.s - d.p >= 150) & (d.p > 3000)
            & (d.s < SAMPLES - 3000)
        )  # fmt: skip
        d = d[use].reset_index(drop=True)
        assert ((d.p - d.p_phase_index).abs() <= 1.01).all(), "pick times do not match the waveform grid"
        east = d.event_longitude * 111.19 * np.cos(np.radians(d.event_latitude))
        xyz = np.c_[d.event_latitude * 111.19, east, d.event_depth_km].astype(float)
        sensor = d.network + "." + d.station + "." + d.location.fillna("") + "." + d.instrument
        rng = np.random.default_rng(0)
        if families:
            pairs = choose_families(xyz, sensor, d.event_id, rng, hubs=limit // 40)
        else:
            pairs = choose_pairs(xyz, sensor, d.event_id, rng, limit=limit)
        keep = np.unique(pairs)
        table = d.loc[keep].assign(sensor=sensor[keep], cell=(xyz[keep, 0] // 10).astype(int).astype(str))
        table["cell"] = net + table["cell"] + "_" + (xyz[keep, 1] // 10).astype(int).astype(str)
        table = table.sort_values(["year", "shard_id", "row_in_shard"])
        position = pd.Series(np.arange(len(table)), index=table.index)
        pairs = np.stack([position[pairs[:, 0]].to_numpy(), position[pairs[:, 1]].to_numpy()], 1)
        out = FOLDER / tag / net
        print(net, "records", len(d), "pairs", len(pairs), "waveforms", len(table), "stations", table.sensor.nunique(),
              "events", table.event_id.nunique(), "cells", table.cell.nunique(), flush=True)  # fmt: skip
        jobs = []
        for (year, shard), g in table.groupby(["year", "shard_id"], sort=True):
            jobs.append((f"{net}/{year}/{shard:04d}.parquet", g.row_in_shard.tolist(), f"{out}/{year}_{shard:04d}.npz"))
        files = []
        for f in read_shard.starmap(jobs):
            files.append(f)
            print(len(files), "of", len(jobs), f, flush=True)
        volume.reload()
        parts = [np.load(f) for f in files]
        assert (np.concatenate([p["event"] for p in parts]) == table.event_id.to_numpy().astype(str)).all()
        np.save(out / "wave.npy", np.concatenate([p["wave"] for p in parts]))
        np.save(out / "pairs.npy", pairs)
        table.reset_index(drop=True).to_parquet(out / "table.parquet")
        for f in files:
            Path(f).unlink()
        volume.commit()


@app.function(image=image, volumes={"/data": volume}, timeout=7200, gpu="L40S", cpu=8, memory=65536)
def score(runs: str = "mix3-s0", tag: str = "dev"):
    """Every picker's delay against the delay from waveform matching, on the same pairs."""
    import json
    import sys

    import numpy as np
    import pandas as pd
    import seisbench.models as sbm
    import torch

    sys.path[:0] = ["/repo", "/repo/benchmark"]
    from timing import (
        AGREE,
        BANDS,
        MIN_CC,
        RIVAL,
        advantage,
        aic_pick,
        bandpass,
        family_reference,
        match,
        summary,
        take,
    )  # fmt: skip

    from phasehunter.calibration import quantile
    from phasehunter.stream import load

    gpu = torch.device("cuda")
    models = []
    for r in runs.split(","):
        folder = Path("/data/runs") / r
        models.append(
            (r, "ours", load(folder / ("release.pt" if (folder / "release.pt").exists() else "best.pt"), gpu))
        )
    for cls, weight in (("PhaseNet", "original"), ("PhaseNet", "stead"), ("PhaseNet", "instance"),
                        ("EQTransformer", "original"), ("EQTransformer", "stead")):  # fmt: skip
        models.append((f"{cls}/{weight}", cls, getattr(sbm, cls).from_pretrained(weight).eval().to(gpu)))
    rows = []
    for net in ("ncedc", "scedc"):
        folder = FOLDER / tag / net
        wave, pairs = np.load(folder / "wave.npy", mmap_mode="r"), np.load(folder / "pairs.npy")
        table = pd.read_parquet(folder / "table.parquet")
        human = {k: torch.tensor(table[k.lower()].to_numpy(), dtype=torch.float64) for k in "PS"}
        rng = torch.Generator().manual_seed(0)
        picks = {k: {"analyst": human[k]} for k in "PS"}

        def batches(size=256):
            for at in range(0, len(wave), size):
                yield slice(at, at + size), torch.from_numpy(np.array(wave[at : at + size], np.float32)).to(gpu)

        for k in "PS":
            # the benchmark's rule: a 10 s window holding the onset at a random place, centred in the model's input
            target = (human[k] - 25 - torch.rand(len(wave), generator=rng).double() * 950).round().long()
            for name, kind, model in models:
                length, found = (3000 if kind == "ours" else model.in_samples), {}
                for part, x in batches():
                    low = target[part].to(gpu)
                    begin = low - (length - 1000) // 2
                    x = take(x, begin, length)
                    with torch.no_grad():
                        if kind == "ours":
                            with torch.autocast("cuda", torch.bfloat16):
                                y = model(x).float()[:, "PS".index(k), :-1]
                        else:
                            x = x[:, ["ZNE".index(c) for c in model.component_order]]
                            x = x - x.mean(-1, keepdim=True)
                            peak = getattr(model, "norm", "peak") == "peak"
                            size = x.abs().amax((-1, -2), keepdim=True) if peak else x.std((-1, -2), keepdim=True)
                            y = model(x / size.clamp_min(1e-10))
                            y = y["PS".index(k) + 1] if kind == "EQTransformer" else y[:, model.labels.index(k)]
                            y = y.float().clamp_min(1e-12).log()
                    y = y[:, (length - 1000) // 2 : (length - 1000) // 2 + 1000]
                    found.setdefault(name, []).append((low + y.argmax(-1)).cpu())
                    if kind == "ours":
                        calibrator = (model.calibration or {}).get(k)
                        p = calibrator(y) if calibrator else torch.softmax(y, -1)
                        found.setdefault(name + " median", []).append((low + quantile(p, 0.5)).cpu())
                for n, v in found.items():
                    picks[k][n] = torch.cat(v).double()
            # the classic label-free picker, helped by a 3 s window placed at random around the analyst pick
            start = (human[k] - 60 - torch.rand(len(wave), generator=rng).double() * 180).round().long()
            found, loud = [], []
            for part, x in batches():
                f = bandpass(x, 1, 20)
                one = f[:, 0] if k == "P" else f[:, 1] + f[:, 2]
                found.append(aic_pick(one, start[part].to(gpu)).cpu())
                loud.append(
                    (start[part].to(gpu) + take(one[:, None], start[part].to(gpu), 300)[:, 0].abs().argmax(-1)).cpu()
                )
            picks[k]["AIC"] = torch.cat(found).double()
            picks[k]["loudest peak (decoy)"] = torch.cat(loud).double()

        table = table.copy()
        snr = []
        for part, x in batches():
            f, p = bandpass(x, 1, 20), human["P"][part].round().long().to(gpu)
            snr.append((take(f, p, 200).std((1, 2)) / take(f, p - 250, 200).std((1, 2)).clamp_min(1e-12)).cpu())
        snr = torch.cat(snr).numpy()
        for k in "PS":
            jitter = (torch.rand(2, 2, len(pairs), generator=rng).double() - 0.5) * 60  # up to 0.3 s either way
            measured = []
            for b, band in enumerate(BANDS):
                got = []
                for at in range(0, len(pairs), 128):
                    i, j = torch.from_numpy(pairs[at : at + 128]).T
                    channels = [0] if k == "P" else [1, 2]
                    one, two = (bandpass(torch.from_numpy(np.array(wave[q.numpy()], np.float32)).to(gpu)[:, channels],
                                         *band) for q in (i, j))  # fmt: skip
                    ca = (human[k][i] + jitter[b, 0, at : at + 128]).round().long().to(gpu)
                    cb = (human[k][j] + jitter[b, 1, at : at + 128]).round().long().to(gpu)
                    length = torch.full((len(i),), 200, device=gpu)
                    if k == "P":  # stop before S arrives
                        gap = torch.minimum(human["S"][i] - human["P"][i], human["S"][j] - human["P"][j]).to(gpu)
                        length = (50 + 0.8 * gap).clamp(130, 200).long()
                    got.append(torch.stack([v.double() for v in match(one, two, ca, cb, 50, length)]).cpu())
                measured.append(torch.cat(got, 1))
            (d1, c1, m1), (d2, c2, m2) = measured
            good = (torch.minimum(c1, c2) >= MIN_CC) & (torch.minimum(m1, m2) >= RIVAL)
            agree = (d1 - d2).abs() <= AGREE
            use = (good & agree).numpy()
            delay = ((d1 + d2) / 2)[use]
            i, j = pairs[use].T
            errors = {n: ((v[j] - v[i] - delay) / 100).numpy() for n, v in picks[k].items()}
            cell = table["cell"].to_numpy()[i]
            base = dict(network=net, phase=k, pairs=len(pairs), good=int(good.sum()), used=int(use.sum()),
                        cells=int(len(np.unique(cell))), band_disagreement_s=float((d1 - d2)[use].std() / 100))  # fmt: skip
            print(json.dumps(base), flush=True)
            weak = np.minimum(snr[i], snr[j])
            ratio = np.log10(np.maximum(snr[j], 1e-3) / np.maximum(snr[i], 1e-3))
            for n, e in errors.items():
                row = dict(base, test="pair", picker=n, **summary(e))
                fine = np.abs(e) < 0.5
                # seconds later per tenfold loss of signal to noise: the lateness that a delay can reveal
                row["late_per_decade"] = float(-np.polyfit(ratio[fine], e[fine], 1)[0])
                cuts = np.quantile(weak, [0, 1 / 3, 2 / 3, 1])
                row["by_snr"] = [
                    dict(low=float(a), high=float(b), **summary(e[(weak >= a) & (weak <= b)]))
                    for a, b in zip(cuts, cuts[1:])
                ]
                row["advantage"] = advantage(errors["analyst"], e, cell) if n != "analyst" else None
                rows.append(row)
                print(json.dumps({q: row[q] for q in ("test", "network", "phase", "picker", "mae", "median", "spread",
                      "within20ms", "over500ms", "late_per_decade", "advantage")}), flush=True)  # fmt: skip
            record, reference, hub = family_reference(i, j, delay.numpy(), human[k].numpy())
            if len(np.unique(hub)) >= 20:
                cells = table["cell"].to_numpy()[record]
                off = {n: (v.numpy()[record] - reference) / 100 for n, v in picks[k].items()}
                for n, e in off.items():
                    row = dict(
                        test="family", network=net, phase=k, picker=n, families=len(np.unique(hub)), **summary(e)
                    )
                    row["advantage"] = advantage(off["analyst"], e, cells) if n != "analyst" else None
                    cuts = np.quantile(snr[record], [0, 1 / 3, 2 / 3, 1])
                    row["by_snr"] = [
                        dict(low=float(a), high=float(b), **summary(e[(snr[record] >= a) & (snr[record] <= b)]))
                        for a, b in zip(cuts, cuts[1:])
                    ]
                    rows.append(row)
                    print(json.dumps({q: v for q, v in row.items() if q != "by_snr"}), flush=True)
            np.savez(folder / f"errors_{k}.npz", pair=pairs[use], delay=delay.numpy(), snr=weak, cell=cell.astype(str),
                     **{n.replace("/", "_"): e for n, e in errors.items()})  # fmt: skip
    out = Path("/data/results") / f"pairs_{tag}.json"
    out.write_text(json.dumps(rows, indent=1))
    volume.commit()
