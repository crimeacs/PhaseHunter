"""PhaseHunter on Modal: data download, audit of the published checkpoints, training, evaluation.

modal run --detach benchmark/modal_app.py::fetch --name STEAD
modal run benchmark/modal_app.py::audit_paper
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
app = modal.App("phasehunter")
volume = modal.Volume.from_name("phasehunter", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "lightning==2.4.0",
        "torchmetrics",
        "numpy<2",
        "scipy",
        "pandas",
        "obspy",
        "h5py",
        "pyarrow==18.1.0",  # newer releases need NumPy 2, the 2023 model code needs NumPy 1
        "seisbench==0.13.0",  # the first release with SeisT
        "setuptools<81",
        "huggingface_hub",
        "git+https://github.com/nikitadurasov/masksembles",
    )
    .add_local_dir(ROOT / "phasehunter", "/repo/phasehunter", copy=True)
    .add_local_dir(ROOT / "benchmark", "/repo/benchmark")
)

DATA = Path("/data")
RESULTS = DATA / "results"


@app.function(image=image, volumes={"/data": volume}, timeout=20 * 3600, cpu=4, memory=32768)
def fetch(name: str = "STEAD"):
    """Download one SeisBench dataset to the volume and print what it holds."""
    import os
    import threading
    import time

    os.environ["SEISBENCH_CACHE_ROOT"] = "/data/seisbench"
    import seisbench.data as sbd

    done = threading.Event()

    def progress():
        started = time.time()
        while not done.wait(300):
            size = sum(f.stat().st_size for f in Path("/data/seisbench").rglob("*") if f.is_file())
            print(f"{name}: {size / 1e9:.1f} GB after {(time.time() - started) / 60:.0f} min", flush=True)

    threading.Thread(target=progress, daemon=True).start()
    dataset = getattr(sbd, name)()
    done.set()
    meta = dataset.metadata
    print(f"{name}: {len(dataset)} traces, columns {list(meta.columns)}", flush=True)
    for column in ("split", "trace_category", "trace_sampling_rate_hz"):
        if column in meta:
            print(column, meta[column].value_counts().to_dict(), flush=True)
    for column in (
        "trace_p_arrival_sample",
        "trace_s_arrival_sample",
        "trace_P_arrival_sample",
        "trace_S_arrival_sample",
    ):
        if column in meta:
            print(column, meta[column].describe().to_dict(), flush=True)
    volume.commit()
    return len(dataset)


def _load_paper_model(name: str = "30s_STEAD_decay-epoch=196.ckpt"):
    """The checkpoint published with the paper, loaded into the original model code."""
    import sys

    import torch
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/repo")
    from phasehunter.model import PhaseHunter

    path = hf_hub_download("crimeacs/PhaseHunter", f"ckpts/{name}", cache_dir="/data/hf")
    model = PhaseHunter(n_masks=128, n_outs=2)
    model(torch.zeros(128, 3, 3000))  # materialise the lazy output layer
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("missing", missing, "unexpected", unexpected, flush=True)
    return model.eval()


def _paper_predict(model, windows, device, chunk: int = 16):
    """All 128 ensemble members for each window: array (n, 128, 2) in seconds."""
    import numpy as np
    import torch

    out = []
    with torch.no_grad():
        for start in range(0, len(windows), chunk):
            x = torch.as_tensor(windows[start : start + chunk], dtype=torch.float32, device=device)
            n = len(x)
            preds, _ = model(torch.cat([x] * 128))  # member m sees rows m*n .. (m+1)*n
            out.append(preds.reshape(128, n, 2).permute(1, 0, 2).float().cpu().numpy() * 30.0)
    return np.concatenate(out)


def _prepare(window):
    """The paper's test-time preprocessing: remove each channel's mean, divide by the peak."""
    import numpy as np

    window = window - window.mean(axis=-1, keepdims=True)
    return window / max(np.abs(window).max(), 1e-12)


@app.function(image=image, volumes={"/data": volume}, timeout=4 * 3600, gpu="L40S", cpu=8, memory=32768)
def audit_paper(dataset: str = "STEAD", n_events: int = 4000, n_noise: int = 2000, seed: int = 0):
    """What the published checkpoint does, measured in ways the paper did not.

    1. Accuracy with the onset at the paper's test position (1.2 s into the window).
    2. The same traces with the onset somewhere else in the window.
    3. Whether the stated uncertainty matches the error actually made.
    4. What it returns on windows that hold no earthquake.
    PhaseNet (SeisBench weights) is run on the same windows.
    """
    import json
    import sys

    sys.path.insert(0, "/repo")
    import numpy as np
    import seisbench.models as sbm
    import torch
    from scipy.stats import spearmanr

    from phasehunter.windows import Prepared

    rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    # Prepared data: waveforms and arrivals both at 100 Hz. The dataset's own metadata counts samples at
    # each trace's original rate, which put the windows of the first version of this audit in the wrong place.
    local = _localise([dataset], ["test"])
    data = Prepared(local / dataset, "test")
    first = [{k: min((a[0] for a in arr if a[1] == k), default=None) for k in "PS"} for arr in data.arrivals]
    both = np.flatnonzero([f["P"] is not None and f["S"] is not None for f in first])
    events = rng.choice(both, size=min(n_events, len(both)), replace=False)
    quiet = _targets(local, dataset, "test", "1")
    quiet = [quiet[i][0].numpy() for i in np.flatnonzero(quiet.table["trace_type"] == "noise")[:n_noise]]
    print(f"{dataset}: {len(data)} test traces, {len(events)} events and {len(quiet)} noise windows used", flush=True)

    model = _load_paper_model(
        "30s_STEAD_decay-epoch=196.ckpt" if dataset == "STEAD" else "30s_ETHZ_decay-epoch=187.ckpt"
    ).to(device)
    phasenet = sbm.PhaseNet.from_pretrained("stead" if dataset == "STEAD" else "ethz").eval().to(device)
    labels = phasenet.labels
    order = phasenet.component_order

    positions = [1.2, 3.0, 5.0, 8.0, 12.0, 18.0, 24.0]
    result = {"dataset": dataset, "positions": {}, "n_events": len(events), "n_noise": len(quiet)}
    store = {}
    for position in positions:
        offset = int(position * 100)
        windows, truth, keep = [], [], []
        for index in events:
            wave = data.wave(index).T
            p, s = first[index]["P"], first[index]["S"]
            start = int(round(p)) - offset
            if start < 0 or start + 3000 > wave.shape[-1]:
                continue
            windows.append(_prepare(wave[:, start : start + 3000].astype(np.float64)))
            truth.append(((p - start) / 100.0, (s - start) / 100.0))
            keep.append(int(index))
        if len(windows) < 200:
            print(f"position {position}: only {len(windows)} traces fit, skipped", flush=True)
            continue
        windows, truth = np.stack(windows), np.array(truth)
        members = _paper_predict(model, windows, device)
        mean, std = members.mean(1), members.std(1)
        half_range = (members.max(1) - members.min(1)) / 2  # the paper's uncertainty
        s_in = truth[:, 1] < 30.0
        entry = {"n": len(windows)}
        for k, phase in enumerate("PS"):
            ok = np.ones(len(truth), bool) if phase == "P" else s_in
            err = (mean[:, k] - truth[:, k])[ok]
            sd, hr = std[ok, k], half_range[ok, k]
            entry[phase] = {
                "n": int(ok.sum()),
                "mae_s": float(np.abs(err).mean()),
                "median_abs_s": float(np.median(np.abs(err))),
                "bias_s": float(err.mean()),
                "within_0.1s": float((np.abs(err) < 0.1).mean()),
                "within_0.5s": float((np.abs(err) < 0.5).mean()),
                "mean_std_s": float(sd.mean()),
                "median_std_s": float(np.median(sd)),
                "mean_half_range_s": float(hr.mean()),
                "coverage_1std": float((np.abs(err) < sd).mean()),
                "coverage_2std": float((np.abs(err) < 2 * sd).mean()),
                "coverage_half_range": float((np.abs(err) < hr).mean()),
                "spearman_std_vs_abs_error": float(spearmanr(sd, np.abs(err)).statistic),
                "mean_predicted_s": float(mean[ok, k].mean()),
            }
        # PhaseNet on the same windows: the sample where each phase probability peaks.
        x = torch.as_tensor(windows, dtype=torch.float32, device=device)
        x = x[:, ["ZNE".index(c) for c in order]]
        probs = []
        with torch.no_grad():
            for start in range(0, len(x), 256):
                batch = x[start : start + 256, :, :3001]
                batch = torch.nn.functional.pad(batch, (0, 3001 - batch.shape[-1]))
                batch = batch - batch.mean(-1, keepdim=True)
                batch = batch / batch.abs().amax((-1, -2), keepdim=True).clamp_min(1e-9)
                probs.append(phasenet(batch).cpu().numpy())
        probs = np.concatenate(probs)
        for k, phase in enumerate("PS"):
            ok = np.ones(len(truth), bool) if phase == "P" else s_in
            channel = probs[:, labels.index(phase), :3000]
            err = (channel.argmax(-1) / 100.0 - truth[:, k])[ok]
            entry["phasenet_" + phase] = {
                "mae_s": float(np.abs(err).mean()),
                "median_abs_s": float(np.median(np.abs(err))),
                "within_0.1s": float((np.abs(err) < 0.1).mean()),
                "within_0.5s": float((np.abs(err) < 0.5).mean()),
                "mean_peak": float(channel.max(-1)[ok].mean()),
            }
        found = entry["phasenet_P"]["within_0.5s"]
        if found < 0.8:  # PhaseNet is known to work on this data, so a failure here is a broken harness
            raise RuntimeError(f"PhaseNet finds only {found:.0%} of P at {position} s: check the windows")
        result["positions"][str(position)] = entry
        store[position] = (keep, mean, std)
        print(position, json.dumps(entry), flush=True)

    # The same trace cut at two offsets: the two picks should name the same instant.
    if 1.2 in store and 5.0 in store:
        a, b = store[1.2], store[5.0]
        shared = {idx: i for i, idx in enumerate(a[0])}
        pairs = [(shared[idx], j) for j, idx in enumerate(b[0]) if idx in shared]
        ia, ib = np.array(pairs).T
        # both are relative to the true onset, so a consistent picker gives the same residual
        ra = a[1][ia, 0] - 1.2
        rb = b[1][ib, 0] - 5.0
        result["shift_consistency_P"] = {
            "n": len(ia),
            "median_abs_disagreement_s": float(np.median(np.abs(ra - rb))),
            "mean_abs_disagreement_s": float(np.abs(ra - rb).mean()),
            "mean_stated_std_s": float(np.sqrt((a[2][ia, 0] ** 2 + b[2][ib, 0] ** 2) / 2).mean()),
        }
        print("shift", json.dumps(result["shift_consistency_P"]), flush=True)

    # Windows with no earthquake.
    if quiet:
        windows = np.stack([_prepare(w.astype(np.float64)) for w in quiet])
        members = _paper_predict(model, windows, device)
        mean, std = members.mean(1), members.std(1)
        ref = store[1.2] if 1.2 in store else next(iter(store.values()))
        result["noise"] = {"n": len(windows)}
        for k, phase in enumerate("PS"):
            event_std, noise_std = ref[2][:, k], std[:, k]
            # chance that a noise window has a larger spread than an event window
            ranks = np.searchsorted(np.sort(event_std), noise_std)
            auc = float(ranks.mean() / len(event_std))
            threshold = float(np.percentile(event_std, 95))
            result["noise"][phase] = {
                "mean_predicted_s": float(mean[:, k].mean()),
                "std_of_predicted_s": float(mean[:, k].std()),
                "median_std_s": float(np.median(noise_std)),
                "event_median_std_s": float(np.median(event_std)),
                "auc_spread_separates_noise": auc,
                "noise_accepted_at_threshold_keeping_95pct_events": float((noise_std <= threshold).mean()),
            }
        print("noise", json.dumps(result["noise"]), flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"audit_paper_{dataset}.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


PHASE_COLUMNS = {
    **{f"trace_{k}_arrival_sample": "P" for k in ("p", "pP", "P", "P1", "Pg", "Pn", "PmP", "pwP", "pwPm")},
    **{f"trace_{k}_arrival_sample": "S" for k in ("s", "S", "S1", "Sg", "SmS", "Sn")},
}  # the same mapping as pick-benchmark


@app.function(image=image, volumes={"/data": volume}, timeout=6 * 3600, cpu=4, memory=16384, max_containers=24)
def prepare_shard(name: str, shard: int, start: int, stop: int, root: str = "/data/seisbench"):
    """Resample traces start..stop to 100 Hz ZNE and store them peak-normalised as float16."""
    import json
    import os

    os.environ["SEISBENCH_CACHE_ROOT"] = root
    import numpy as np
    import pandas as pd
    import seisbench.data as sbd

    out = DATA / "prepared" / name
    if (out / f"{shard:04d}.csv").exists():
        return shard, "already done"
    data = getattr(sbd, name)(sampling_rate=100, component_order="ZNE", dimension_order="NCW")
    meta = data.metadata
    columns = [c for c in PHASE_COLUMNS if c in meta]
    waves, rows, offset, failed = [], [], 0, 0
    for index in range(start, min(stop, len(data))):
        try:
            wave, info = data.get_sample(index)  # arrival samples come back at 100 Hz
        except Exception as error:  # one unreadable trace must not lose the shard
            failed += 1
            if failed <= 3:
                print(f"{name} {index}: {type(error).__name__} {error}", flush=True)
            continue
        wave = np.nan_to_num(np.asarray(wave, dtype=np.float64))
        wave -= wave.mean(-1, keepdims=True)
        wave = (wave / max(np.abs(wave).max(), 1e-30)).astype(np.float16)
        arrivals = [
            (float(info[c]), PHASE_COLUMNS[c], c.split("_")[1])
            for c in columns
            if info.get(c) is not None and np.isfinite(float(info[c])) and 0 <= float(info[c]) < wave.shape[-1]
        ]
        category = info.get("trace_category", "")
        if name == "InstanceCountsCombined" and "trace_P_arrival_sample" not in info:
            category = "noise"  # the noise half of INSTANCE has neither arrival nor category columns
        rows.append(
            dict(
                index=index,
                shard=shard,
                offset=offset,
                samples=wave.shape[-1],
                split=info.get("split", ""),
                trace_name=info["trace_name"],
                source_id=info.get("source_id", ""),
                category=category,
                arrivals=json.dumps(sorted(arrivals)),
            )
        )
        waves.append(wave)
        offset += wave.shape[-1]
    out.mkdir(parents=True, exist_ok=True)
    if waves:
        np.save(out / f"{shard:04d}.npy", np.concatenate(waves, axis=-1).T)  # (time, 3): contiguous windows
    pd.DataFrame(rows).to_csv(out / f"{shard:04d}.csv", index=False)
    volume.commit()
    return shard, f"{len(rows)} traces, {failed} failed"


@app.function(image=image, volumes={"/data": volume}, timeout=8 * 3600, cpu=2, memory=16384)
def prepare(name: str = "ETHZ", per_shard: int = 10000, root: str = "/data/seisbench"):
    import os

    os.environ["SEISBENCH_CACHE_ROOT"] = root
    import pandas as pd
    import seisbench.data as sbd

    count = len(getattr(sbd, name)())
    jobs = [(name, i, s, s + per_shard, root) for i, s in enumerate(range(0, count, per_shard))]
    print(f"{name}: {count} traces in {len(jobs)} shards", flush=True)
    for shard, message in prepare_shard.starmap(jobs, order_outputs=False):
        print(f"{name} shard {shard}: {message}", flush=True)
    volume.reload()
    folder = DATA / "prepared" / name
    index = pd.concat(
        [pd.read_csv(folder / f"{i:04d}.csv", low_memory=False) for i in range(len(jobs))], ignore_index=True
    )
    index["source_id"] = index["source_id"].astype(str)  # numbers in one half of INSTANCE, text in the other
    index.to_parquet(folder / "index.parquet")
    volume.commit()
    print(f"{name}: {len(index)} of {count} kept; splits {index['split'].value_counts().to_dict()}", flush=True)
    empty = index["arrivals"] == "[]"
    print(f"{name} categories {index['category'].value_counts(dropna=False).to_dict()}", flush=True)
    print(f"{name} without arrivals {index.loc[empty, 'category'].value_counts(dropna=False).to_dict()}", flush=True)


TARGET_NAMES = {
    "ETHZ": "ethz",
    "STEAD": "stead",
    "InstanceCountsCombined": "instance",
    "GEOFON": "geofon",
    "NEIC": "neic",
}


def _localise(names, splits):
    """Copy the shards that hold the given splits to the container's own disk. Returns the folder."""
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    local = Path("/tmp/prepared")
    jobs, began = [], time.time()
    for name in names:
        source = DATA / "prepared" / name
        (local / name).mkdir(parents=True, exist_ok=True)
        index = pd.read_parquet(source / "index.parquet", columns=["shard", "split"])
        for shard in sorted(index.loc[index["split"].isin(splits), "shard"].unique()):
            jobs.append((source / f"{shard:04d}.npy", local / name / f"{shard:04d}.npy"))
        shutil.copyfile(source / "index.parquet", local / name / "index.parquet")
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(lambda j: shutil.copyfile(*j), jobs))
    size = sum(b.stat().st_size for _, b in jobs) / 1e9
    print(f"copied {len(jobs)} shards, {size:.0f} GB in {time.time() - began:.0f} s", flush=True)
    return local


def _targets(local, name, split, task, limit=None):
    import pandas as pd

    from phasehunter.score import Targets
    from phasehunter.windows import Prepared

    table = pd.read_csv(DATA / "targets" / f"{TARGET_NAMES[name]}_task{task}.csv", low_memory=False)
    table = table[table["trace_split"] == split]
    if limit and len(table) > limit:
        table = table.sample(limit, random_state=0)
    return Targets(Prepared(local / name, split), table)


def _score_onsets(net, targets, device, workers=8, batch=512):
    """Distribution summaries for every target of task 2/3, as a table in seconds relative to the label."""
    import numpy as np
    import pandas as pd
    import torch

    from phasehunter.score import restrict, summarise

    loader = torch.utils.data.DataLoader(targets, batch_size=batch, num_workers=workers)
    phase = torch.as_tensor((targets.table["phase_label"] == "S").to_numpy().astype(int))
    onset = targets.table["phase_onset"].to_numpy()
    parts, done = [], 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for x, begin, low, high in loader:
            logp = net(x.to(device, non_blocking=True)).float()
            mine = phase[done : done + len(x)].to(device)
            inside = restrict(logp[..., :-1], low.to(device), high.to(device))
            own = inside[torch.arange(len(x), device=device), mine]
            s = summarise(own)
            # share of each phase's probability that falls in the target window
            t = torch.arange(own.shape[-1], device=device)
            hold = ((t >= low.to(device)[:, None]) & (t < high.to(device)[:, None]))[:, None]
            mass = (logp[..., :-1].exp() * hold).sum(-1)
            truth = torch.as_tensor(onset[done : done + len(x)], device=device) - begin.to(device)
            near = truth.round().long().clamp(0, own.shape[-1] - 1)
            cdf = own.exp().cumsum(-1).gather(1, near[:, None])[:, 0]
            row = {k: ((v - truth) / 100).cpu().numpy() for k, v in s.items() if k != "std"}
            row |= dict(std=(s["std"] / 100).cpu().numpy(), pit=cdf.cpu().numpy())
            row |= dict(mass_p=mass[:, 0].cpu().numpy(), mass_s=mass[:, 1].cpu().numpy())
            parts.append(pd.DataFrame(row))
            done += len(x)
    out = pd.concat(parts, ignore_index=True)
    out["phase"] = np.where(phase.numpy() == 1, "S", "P")
    return out


def _onset_summary(frame):
    from phasehunter.score import onset_scores

    result = {}
    for phase in "PS":
        f = frame[frame["phase"] == phase]
        if len(f):
            s = onset_scores(f["median"])
            s["rmse_of_mean"] = onset_scores(f["mean"])["rmse"]
            s["cover68"] = float(((f["lo68"] <= 0) & (f["hi68"] >= 0)).mean())
            s["cover95"] = float(((f["lo95"] <= 0) & (f["hi95"] >= 0)).mean())
            s["width68"] = float((f["hi68"] - f["lo68"]).median())
            result[phase] = s
    return result


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=10 * 3600,
    gpu="L40S",
    cpu=16,
    memory=65536,
    ephemeral_disk=800 * 1024,
)
def train(
    name: str = "net",
    datasets: str = "ETHZ",
    weights: str = "",
    hours: float = 0.2,
    seed: int = 0,
    batch: int = 256,
    lr: float = 1e-3,
    scale: float = 1.0,
    steps_per_eval: int = 2000,
    compiled: bool = True,
):
    """Train for a fixed number of GPU hours; the cosine schedule follows the clock, so it always completes."""
    import copy
    import json
    import math
    import sys
    import time

    import numpy as np
    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.net import PhaseHunterNet, onset_loss
    from phasehunter.windows import Prepared, TrainingWindows, augment

    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device, names = torch.device("cuda"), datasets.split(",")
    local = _localise(names, ["train", "dev"])
    folders = {"InstanceCountsCombined": "instancecounts"}
    shared = json.loads((RESULTS / "leakage.json").read_text())  # recordings that sit in another dataset's dev or test
    sets = [Prepared(local / n, "train", exclude=shared[folders.get(n, n.lower())]) for n in names]
    print("left out", {n: len(shared[folders.get(n, n.lower())]) for n in names}, flush=True)
    share = [float(w) for w in weights.split(",")] if weights else [math.sqrt(len(s)) for s in sets]
    print("training traces", {n: len(s) for n, s in zip(names, sets)}, "weights", share, flush=True)
    dev = {n: _targets(local, n, "dev", "23", 6000) for n in names if n in TARGET_NAMES}
    print("dev targets", {n: (len(t), f"{t.missing} missing") for n, t in dev.items()}, flush=True)

    widths = tuple(int(round(w * scale / 8) * 8) for w in (32, 48, 64, 96, 160))
    net = PhaseHunterNet(widths=widths).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    forward = torch.compile(net) if compiled else net  # shares its weights with net
    parameters = sum(p.numel() for p in net.parameters())
    decay = [p for p in net.parameters() if p.ndim > 1]
    plain = [p for p in net.parameters() if p.ndim <= 1]
    groups = [dict(params=decay, weight_decay=0.02), dict(params=plain, weight_decay=0.0)]
    optimiser = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), fused=True)
    run = DATA / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    config = dict(
        name=name, datasets=names, weights=share, hours=hours, seed=seed, batch=batch, lr=lr, parameters=parameters
    )
    (run / "config.json").write_text(json.dumps(config))
    log = open(run / "log.jsonl", "a", buffering=1)
    print(json.dumps(config), flush=True)

    windows = TrainingWindows(sets, share, size=10**9)
    windows.epoch = seed
    order = torch.utils.data.SequentialSampler(windows)
    loader = iter(
        torch.utils.data.DataLoader(
            windows, batch_size=batch, sampler=order, num_workers=15, pin_memory=True, prefetch_factor=6
        )
    )
    began, step, best, total, seen, waited = time.time(), 0, math.inf, 0.0, 0, 0.0
    budget, warmup = hours * 3600, 1000
    while True:
        elapsed = time.time() - began
        progress = min(elapsed / budget, 1.0)
        rate = lr * min(1, (step + 1) / warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimiser.param_groups:
            group["lr"] = rate
        asked = time.time()
        items = next(loader)
        waited += time.time() - asked
        x, onsets, known = (t.to(device, non_blocking=True) for t in items)
        with torch.autocast("cuda", torch.bfloat16):
            logp = forward(augment(x))
        loss = onset_loss(logp.float(), onsets, known)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(norm):
            optimiser.step()
        step += 1
        keep = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, 1 - keep)
        if step % 100 == 0:
            total, seen = total + float(loss), seen + 1
        if step % steps_per_eval == 0 or progress >= 1:
            row = dict(
                step=step,
                hours=(time.time() - began) / 3600,
                loss=total / max(seen, 1),
                lr=rate,
                waiting=waited / max(elapsed, 1e-9),
            )
            total, seen = 0.0, 0
            score = []
            for n, t in dev.items():
                summary = _onset_summary(_score_onsets(ema, t, device))
                row[n] = summary
                score += [s["mae"] for s in summary.values()]
            row["score"] = float(np.exp(np.mean(np.log(score))))  # a 10% gain counts the same on every dataset
            log.write(json.dumps(row) + "\n")
            short = {
                n: {p: [round(s[k], 3) for k in ("mae", "rmse", "outliers", "cover68")] for p, s in row[n].items()}
                for n in dev
            }
            print(
                f"step {step} {row['hours']:.2f} h loss {row['loss']:.3f} score {row['score']:.4f} data wait {row['waiting']:.0%} {short}",
                flush=True,
            )
            payload = dict(model=ema.state_dict(), config=net.config, training=config, step=step, score=row["score"])
            torch.save(payload, run / "last.pt")
            if row["score"] < best:
                best = row["score"]
                torch.save(payload, run / "best.pt")
            volume.commit()
        if progress >= 1:
            break
    (run / "summary.json").write_text(
        json.dumps(dict(config, steps=step, best=best, train_hours=(time.time() - began) / 3600))
    )
    volume.commit()
    print("finished", name, "steps", step, "best", best, flush=True)


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=4 * 3600,
    gpu="L40S",
    cpu=16,
    memory=65536,
    ephemeral_disk=800 * 1024,
)
def evaluate_baselines(datasets: str = "ETHZ", trained_on: str = "same", split: str = "test", limit: int = 0):
    """The benchmark's own PhaseNet and EQTransformer weights through this repository's scorer.

    Same context rules as pick-benchmark: the input is centred on the target window, and the pick is the
    peak of the phase's probability inside the target window.
    """
    import json
    import sys

    import numpy as np
    import seisbench.models as sbm
    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.score import onset_scores

    device, names, result = torch.device("cuda"), datasets.split(","), {}
    local = _localise(names, [split])
    out = RESULTS / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        weight = TARGET_NAMES[n] if trained_on == "same" else trained_on
        for cls in ("PhaseNet", "EQTransformer"):
            try:
                model = getattr(sbm, cls).from_pretrained(weight).eval().to(device)
            except ValueError as error:
                print(f"{cls} {weight}: no weights ({str(error)[:100]})", flush=True)
                continue
            length = model.in_samples
            targets = _targets(local, n, split, "23", limit or None)
            targets.length = length
            loader = torch.utils.data.DataLoader(targets, batch_size=512, num_workers=15)
            swap = ["ZNE".index(c) for c in model.component_order]
            kind = getattr(model, "norm", "peak")
            detrend = bool(getattr(model, "norm_detrend", False))
            print(
                f"{cls} {weight}: {length} samples, norm {kind}, detrend {detrend}, order {model.component_order}",
                flush=True,
            )
            picks = []
            for x, begin, low, high in loader:
                x = x[:, swap].to(device)
                x = x - x.mean(-1, keepdim=True)
                if detrend:
                    t = torch.linspace(-1, 1, length, device=device)
                    x = x - t * (x * t).mean(-1, keepdim=True) / t.square().mean()
                amp = x.abs().amax((-1, -2), keepdim=True) if kind == "peak" else x.std((-1, -2), keepdim=True)
                x = x / amp.clamp_min(1e-10)
                with torch.no_grad():
                    y = model(x)
                if cls == "EQTransformer":
                    p, s = y[1], y[2]
                else:
                    p, s = y[:, model.labels.index("P")], y[:, model.labels.index("S")]
                t = torch.arange(length, device=device)
                hold = (t >= low.to(device)[:, None]) & (t < high.to(device)[:, None])
                peaks = [(q * hold).max(-1) for q in (p, s)]
                picks.append(
                    np.stack(
                        [begin.numpy() + peaks[0].indices.cpu().numpy(), begin.numpy() + peaks[1].indices.cpu().numpy()]
                        + [peaks[0].values.cpu().numpy(), peaks[1].values.cpu().numpy()],
                        axis=1,
                    )
                )
            picks = np.concatenate(picks)
            table = targets.table.assign(p=picks[:, 0], s=picks[:, 1], peak_p=picks[:, 2], peak_s=picks[:, 3])
            own = np.where(table["phase_label"] == "P", table["p"], table["s"])
            table["error_s"] = (own - table["phase_onset"]) / 100
            entry = {p: onset_scores(table.loc[table["phase_label"] == p, "error_s"]) for p in "PS"}
            entry["missing_targets"] = targets.missing
            result[f"{n}/{cls}/{weight}"] = entry
            table.to_parquet(out / f"{n}_{cls}_{weight}_{split}.parquet")
            print(f"{n} {cls} {weight}", json.dumps(entry), flush=True)
    (out / f"summary_{'-'.join(names)}_{trained_on}_{split}.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


WINDOW = 1001  # the benchmark's 10 s target window
RIVALS = "PhaseNet,EQTransformer"  # also available: SeisT-s, SeisT-m, SeisT-l


def _load_run(name, device):
    """The run's best checkpoint, with its calibration once `calibrate` has written one."""
    from phasehunter.stream import load

    folder = DATA / "runs" / name
    released = folder / "release.pt"
    return load(released if released.exists() else folder / "best.pt", device)


def _rival(label, dataset, device):
    """A downloadable model from SeisBench. PhaseNet and EQTransformer come with weights per dataset; SeisT-s, -m and
    -l are single models trained on STEAD, INSTANCE, CREW and CEED together."""
    import seisbench.models as sbm

    kind, _, size = label.partition("-")
    weights = f"combined_{size}" if size else TARGET_NAMES[dataset]
    return label, kind, getattr(sbm, kind).from_pretrained(weights).eval().to(device)


def _rival_output(kind, model, x):
    """What the model returns for raw ZNE windows, after its own normalisation."""
    x = x[:, ["ZNE".index(c) for c in model.component_order]]
    if kind == "SeisT":  # normalises every component by itself
        return model(model.annotate_batch_pre(x, {}))
    x = x - x.mean(-1, keepdim=True)
    peak = getattr(model, "norm", "peak") == "peak"
    amp = x.abs().amax((-1, -2), keepdim=True) if peak else x.std((-1, -2), keepdim=True)
    return model(x / amp.clamp_min(1e-10))


def _curves(kind, model, targets, device):
    """Log-curve of the labelled phase over each target window, (n, WINDOW), and the onset in samples."""
    import torch

    targets.length = 3000 if kind == "ours" else model.in_samples
    loader = torch.utils.data.DataLoader(targets, batch_size=512, num_workers=15)
    phase = torch.as_tensor((targets.table["phase_label"] == "S").to_numpy().astype(int))
    onset = torch.as_tensor(
        (targets.table["phase_onset"] - targets.table["start_sample"]).to_numpy(), dtype=torch.float32
    )
    curves, done = [], 0
    for x, _, low, high in loader:
        mine = phase[done : done + len(x)].to(device)
        x, low, high = x.to(device), low.to(device), high.to(device)
        with torch.no_grad():
            if kind == "ours":
                with torch.autocast("cuda", torch.bfloat16):
                    y = model(x).float()[..., :-1]
            else:
                y = _rival_output(kind, model, x)
                if kind == "EQTransformer":
                    y = torch.stack((y[1], y[2]), 1)
                else:
                    y = y[:, [model.labels.index("P"), model.labels.index("S")]]
                y = y.float().clamp_min(1e-12).log()
        y = y[torch.arange(len(x), device=device), mine]
        at = low[:, None] + torch.arange(WINDOW, device=device)
        inside = at < high[:, None]
        y = y.gather(1, at.clamp_max(y.shape[-1] - 1)).masked_fill(~inside, -1e4)
        curves.append((y - y.amax(-1, keepdim=True)).half().cpu())
        done += len(x)
    return torch.cat(curves), onset, phase


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=4 * 3600,
    gpu="L40S",
    cpu=16,
    memory=131072,
    ephemeral_disk=800 * 1024,
)
def compare(datasets: str = "ETHZ", runs: str = "smoke-ethz", split: str = "dev", tag: str = "", rivals: str = RIVALS):
    """Our runs and the benchmark's models on the same windows, raw and after the same calibration.

    The calibration is fitted on half of the dev picks. With split=dev the scores come from the other
    half, so nothing here looks at the test picks until split=test is asked for.
    """
    import json
    import sys

    import pandas as pd
    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.calibration import Calibrator, calibration_scores
    from phasehunter.score import onset_scores

    device, names, rows = torch.device("cuda"), datasets.split(","), []
    local = _localise(names, ["dev", "test"] if split == "test" else ["dev"])
    for n in names:
        models = [(r, "ours", _load_run(r, device)) for r in runs.split(",") if r]
        models += [_rival(r, n, device) for r in rivals.split(",") if r]
        for label, kind, model in models:
            dev = _targets(local, n, "dev", "23", 40000)
            log_p, onset, phase = _curves(kind, model, dev, device)
            events = pd.factorize(dev.table["trace_name"])[0]
            fit_half = torch.as_tensor(events % 2 == 0)  # P and S of one trace stay on the same side
            if split == "test":
                test = _targets(local, n, "test", "23")
                test_p, test_onset, test_phase = _curves(kind, model, test, device)
            else:
                test_p, test_onset, test_phase = log_p[~fit_half], onset[~fit_half], phase[~fit_half]
            for k, name in enumerate("PS"):
                a, b = fit_half & (phase == k), test_phase == k
                calibrator = Calibrator.fit(log_p[a].to(device), onset[a].to(device))
                curve, truth = test_p[b].to(device).float(), test_onset[b].to(device)
                mode = ((curve.argmax(-1) - truth) / 100).cpu().numpy()
                row = dict(dataset=n, model=label, phase=name, split=split, calibration=vars(calibrator))
                row["peak"] = onset_scores(mode)
                row["raw"], row["calibrated"] = [], []
                for part in torch.arange(len(curve), device=device).split(20000):
                    c, t = curve[part], truth[part]
                    row["raw"].append(calibration_scores(torch.softmax(c.clamp_min(-60), -1), t))
                    row["calibrated"].append(calibration_scores(calibrator(c), t, reach=calibrator.reach))
                for key in ("raw", "calibrated"):
                    parts = row[key]
                    count = sum(p["n"] for p in parts)
                    row[key] = {m: sum(p[m] * p["n"] for p in parts) / count for m in parts[0] if m != "n"}
                rows.append(row)
                print(json.dumps(row), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"compare_{split}_{tag or '-'.join(names)}.json").write_text(json.dumps(rows, indent=1))
    volume.commit()


def _phase_curves(kind, model, x):
    """(n, 2, samples) onset curve for P and S, and a per-window event score, from raw ZNE windows on the GPU."""
    import torch

    if kind == "ours":
        with torch.autocast("cuda", torch.bfloat16):
            logp = model(x)
        # the chance that at least one phase has an onset here, kept in logs so that ties stay rare
        return logp[..., :-1].float().exp(), -logp[..., -1].float().sum(-1)
    y = _rival_output(kind, model, x)
    if kind == "EQTransformer":
        return torch.stack((y[1], y[2]), 1), y[0]
    if kind == "SeisT":
        return y[:, 1:], y[:, 0]
    return y[:, [model.labels.index("P"), model.labels.index("S")]], 1 - y[:, model.labels.index("N")]


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=4 * 3600,
    gpu="L40S",
    cpu=16,
    memory=131072,
    ephemeral_disk=800 * 1024,
)
def tasks(
    datasets: str = "ETHZ",
    runs: str = "ethz-s0",
    split: str = "dev",
    limit: int = 60000,
    tag: str = "",
    rivals: str = RIVALS,
):
    """Benchmark task 1 (event or noise, AUC) and task 2 (P or S, MCC), plus the moved-onset test.

    Moved onset: the same traces cut so that P sits 1.5 to 27 s into a 30 s window. An honest picker does
    not care. Thresholds (task 2, noise rejection) are always chosen on dev.
    """
    import json
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.score import auc, onset_scores
    from phasehunter.windows import Prepared, cut

    device, names, results = torch.device("cuda"), datasets.split(","), []
    local = _localise(names, sorted({"dev", split}))

    def mcc(label, guess):
        tp, tn = np.sum(label & guess), np.sum(~label & ~guess)
        fp, fn = np.sum(~label & guess), np.sum(label & ~guess)
        bottom = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
        return float((float(tp) * float(tn) - float(fp) * float(fn)) / bottom) if bottom else 0.0

    def scores(kind, model, targets):
        targets.length = 3000 if kind == "ours" else model.in_samples
        event, p_peak, s_peak = [], [], []
        for x, _, low, high in torch.utils.data.DataLoader(targets, batch_size=512, num_workers=15):
            with torch.no_grad():
                curve, seen = _phase_curves(kind, model, x.to(device))
            t = torch.arange(curve.shape[-1], device=device)
            hold = (t >= low.to(device)[:, None]) & (t < high.to(device)[:, None])
            part = (curve * hold[:, None]).float()
            own = part.sum(-1) if kind == "ours" else part.amax(-1)
            p_peak.append(own[:, 0].cpu().numpy())
            s_peak.append(own[:, 1].cpu().numpy())
            event.append((seen if kind == "ours" else (seen * hold).amax(-1)).float().cpu().numpy())
        return np.concatenate(event), np.concatenate(p_peak), np.concatenate(s_peak)

    for n in names:
        models = [(r, "ours", _load_run(r, device)) for r in runs.split(",") if r]
        models += [_rival(r, n, device) for r in rivals.split(",") if r]
        data = Prepared(local / n, split)
        # one fixed set of traces for which every position fits a 60 s context
        usable = []
        for i, arrivals in enumerate(data.arrivals):
            p = [a[0] for a in arrivals if a[1] == "P"]
            if len(p) == 1 and p[0] >= 2750 and data.samples[i] - p[0] >= 2900:
                usable.append((i, p[0]))
        usable = [usable[j] for j in np.random.default_rng(0).permutation(len(usable))[:3000]]
        for label, kind, model in models:
            row = dict(dataset=n, model=label, split=split)
            found = {}
            for which in {"dev", split}:
                t1 = _targets(local, n, which, "1", limit)
                event, _, _ = scores(kind, model, t1)
                found[which, 1] = (t1.table["trace_type"].to_numpy() == "earthquake", event)
                t2 = _targets(local, n, which, "23", limit)
                _, p, s = scores(kind, model, t2)
                found[which, 2] = (t2.table["phase_label"].to_numpy() == "P", np.log((p + 1e-9) / (s + 1e-9)))
            label1, value1 = found[split, 1]
            row["detection_auc"] = auc(value1[label1], value1[~label1]) if (~label1).any() else None
            keep95 = np.quantile(found["dev", 1][1][found["dev", 1][0]], 0.05)
            row["events_kept"], row["noise_rejected"] = float((value1[label1] >= keep95).mean()), None
            if (~label1).any():
                row["noise_rejected"] = float((value1[~label1] < keep95).mean())
            dev_label, dev_value = found["dev", 2]
            cuts = np.quantile(dev_value, np.linspace(0.01, 0.99, 99))
            best = cuts[int(np.argmax([mcc(dev_label, dev_value > c) for c in cuts]))]
            row["phase_mcc"] = mcc(found[split, 2][0], found[split, 2][1] > best)
            row["moved"] = {}
            if len(usable) >= 200:
                length, residual = (3000 if kind == "ours" else model.in_samples), {}
                for place in (1.5, 5, 10, 15, 20, 25, 27):
                    errors = []
                    for at in range(0, len(usable), 256):
                        some = usable[at : at + 256]
                        starts = [int(round(p - 100 * place)) for _, p in some]
                        # EQTransformer reads 60 s: the same 30 s plus what follows, as far as the trace goes
                        x = np.stack([cut(data.wave(i), b, 3000) for (i, _), b in zip(some, starts)])
                        x = np.pad(x, ((0, 0), (0, 0), (0, length - 3000)))
                        with torch.no_grad():
                            curve, _ = _phase_curves(kind, model, torch.from_numpy(x).to(device))
                        pick = curve[:, 0, :3000].argmax(-1).cpu().numpy()
                        errors.append((pick + np.array(starts) - np.array([p for _, p in some])) / 100)
                    residual[place] = np.concatenate(errors)
                    row["moved"][str(place)] = onset_scores(residual[place])
                stack = np.stack(list(residual.values()))
                row["same_trace_spread"] = float(np.mean(stack.max(0) - stack.min(0) > 0.1))
            results.append(row)
            print(json.dumps(row), flush=True)
    (RESULTS / f"tasks_{split}_{tag or '-'.join(names)}.json").write_text(json.dumps(results, indent=1))
    volume.commit()


RIDGECREST_STATIONS = "CLC,WRC2,LRL,WBM,SRT,JRC2,WCS2,WBS,CCC,MPM,WOR,SLA,DTP,TOW2"
records = modal.Volume.from_name("sedenoss-benchmark")


@app.function(
    image=image,
    volumes={"/data": volume, "/records": records.read_only()},
    timeout=3 * 3600,
    gpu="L40S",
    cpu=8,
    memory=32768,
)
def ridgecrest(runs: str, tolerance_s: float = 0.5, tag: str = "", quiet_start: str = "2019-07-04T08:00:00"):
    """Analyst picks recovered in the hour after the 2019 M6.4 Ridgecrest earthquake, 14 stations.

    Recall alone rewards picking everything, so every model is run at a low threshold and compared at the
    same total number of picks, and picks in an hour before the sequence began are counted as well. Picks
    that match no analyst pick are not called false: the catalogue is incomplete in exactly this hour.
    """
    import json
    import sys

    import numpy as np
    import obspy
    import seisbench.models as sbm
    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.stream import pick_array

    device, rate = torch.device("cuda"), 100.0
    main, quiet = obspy.UTCDateTime("2019-07-04T17:33:00"), obspy.UTCDateTime(quiet_start)
    minutes, folder = 61, Path("/records/ridgecrest")
    catalogue = obspy.read_events(str(folder / f"picks_{main.strftime('%Y%m%dT%H%M')}_{minutes}.xml"))
    truth: dict[str, list] = {}
    for event in catalogue:
        for pk in event.picks:
            phase = (pk.phase_hint or "")[:1].upper()
            if (
                phase in "PS"
                and phase
                and 0 <= pk.time - main < 60 * minutes
                and pk.waveform_id.channel_code[:2] == "HH"
            ):
                truth.setdefault(pk.waveform_id.station_code, []).append((phase, pk.time - main))

    def load(station, start):
        stream = obspy.Stream()
        for c in "ZNE":
            stream += obspy.read(str(folder / f"CI{station:_<5}HH{c}___{main.year}{main.julday:03d}.ms"))
        stream.merge(fill_value=0)
        stream.detrend("demean")
        stream.filter("bandpass", freqmin=1.0, freqmax=45.0, zerophase=True)
        stream.trim(start, start + 60 * minutes, pad=True, fill_value=0)
        return np.stack([stream.select(channel=f"HH{c}")[0].data[: int(60 * minutes * rate)] for c in "ZNE"])

    floor = 0.05
    models = {r: _load_run(r, device) for r in runs.split(",") if r}
    for cls, weight in (
        ("PhaseNet", "stead"),
        ("PhaseNet", "instance"),
        ("PhaseNet", "original"),
        ("EQTransformer", "stead"),
        ("EQTransformer", "original"),
    ):
        models[f"{cls}/{weight}"] = getattr(sbm, cls).from_pretrained(weight).eval().to(device)

    def pick(model, data):
        if hasattr(model, "classify"):
            traces = [
                obspy.Trace(
                    np.ascontiguousarray(data[i], np.float32),
                    dict(network="CI", station="X", channel=f"HH{c}", sampling_rate=rate, starttime=main),
                )
                for i, c in enumerate("ZNE")
            ]
            limits = dict(P_threshold=floor, S_threshold=floor)
            if "EQT" in type(model).__name__:
                limits["detection_threshold"] = floor
            found = model.classify(obspy.Stream(traces), **limits).picks
            return [(k.phase, k.peak_time - main, float(k.peak_value)) for k in found if k.phase in ("P", "S")]
        return [(k.phase, k.time, k.probability, k.low, k.high) for k in pick_array(model, data, threshold=floor)]

    def merged(picks):
        kept = []
        for q in sorted(picks, key=lambda q: -q[2]):
            if all(q[0] != k[0] or abs(q[1] - k[1]) > tolerance_s for k in kept):
                kept.append(q)
        return kept

    result = {name: dict(value=[], analyst=[], quiet=[], error=[], held=[]) for name in models}
    for station in RIDGECREST_STATIONS.split(","):
        busy, calm = load(station, main), load(station, quiet)
        for name, model in models.items():
            found = merged(pick(model, busy))
            r = result[name]
            r["value"] += [q[2] for q in found]
            r["quiet"] += [q[2] for q in merged(pick(model, calm))]
            for phase, t in truth.get(station, []):
                near = [q for q in found if q[0] == phase and abs(q[1] - t) <= tolerance_s]
                best = max(near, key=lambda q: q[2], default=None)
                r["analyst"].append(best[2] if best else -1.0)
                r["error"].append((phase, best[1] - t, best[2]) if best else (phase, None, -1.0))
                if best and len(best) == 5 and best[2] >= 0.3:
                    r["held"].append((phase, best[3] <= t <= best[4], best[4] - best[3]))
        print(
            station,
            len(truth.get(station, [])),
            "analyst picks",
            {n: len(r["value"]) for n, r in result.items()},
            flush=True,
        )

    out = {}
    for name, r in result.items():
        value, analyst, calm = (np.array(r[k]) for k in ("value", "analyst", "quiet"))
        row = dict(analyst_picks=len(analyst), at_budget={}, at_threshold={})
        for budget in (1500, 2000, 3000, 4000, 6000):
            if len(value) >= budget:
                cut = np.sort(value)[-budget]
                row["at_budget"][budget] = dict(
                    recall=float((analyst >= cut).mean()), quiet_picks=int((calm >= cut).sum()), threshold=float(cut)
                )
        for cut in (0.1, 0.3, 0.5):
            row["at_threshold"][cut] = dict(
                picks=int((value >= cut).sum()),
                recall=float((analyst >= cut).mean()),
                quiet_picks=int((calm >= cut).sum()),
            )
        for phase in "PS":
            e = np.array([x[1] for x in r["error"] if x[0] == phase and x[1] is not None and x[2] >= 0.3])
            row[f"mae_{phase}"] = float(np.abs(e).mean()) if len(e) else None
            held = [(inside, width) for ph, inside, width in r["held"] if ph == phase]
            if held:  # share of matched analyst picks inside our 68% interval; matching allows 0.5 s at most
                row[f"cover68_{phase}"] = float(np.mean([h[0] for h in held]))
                row[f"width68_{phase}"] = float(np.median([h[1] for h in held]))
        out[name] = row
        print("RESULT", name, json.dumps(row), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"ridgecrest{tag and '_' + tag}.json").write_text(json.dumps(out, indent=1))
    volume.commit()


@app.function(image=image, timeout=1800, gpu="L40S", cpu=8, memory=32768)
def speed():
    """Training steps per second, plain and compiled, with nothing else on the machine."""
    import copy
    import sys
    import time

    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.net import PhaseHunterNet, onset_loss
    from phasehunter.windows import augment

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    torch.manual_seed(0)
    start = PhaseHunterNet().to(device)
    x = torch.randn(256, 3, 3000, device=device)
    onsets = torch.full((256, 2, 4), float("nan"), device=device)
    onsets[:, :, 0] = 1500
    known = torch.ones(256, 2, dtype=torch.bool, device=device)
    losses = {}
    for label in ("plain", "compiled", "plain again"):
        net = copy.deepcopy(start)
        forward = torch.compile(net) if label == "compiled" else net
        optimiser = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            net.eval()
            a, b = net(x[:32]), forward(x[:32])
            losses[label] = float((a.exp() - b.exp()).abs().max())
            net.train()
        for i in range(230):
            if i == 30:
                torch.cuda.synchronize()
                began = time.time()
            with torch.autocast("cuda", torch.bfloat16):
                logp = forward(augment(x))
            loss = onset_loss(logp.float(), onsets, known)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        torch.cuda.synchronize()
        rate, memory = 200 / (time.time() - began), torch.cuda.max_memory_allocated() / 1e9
        print(
            f"SPEED {label}: {rate:.2f} steps/s, {memory:.1f} GB, loss {float(loss):.3f}, output gap {losses[label]:.1e}",
            flush=True,
        )


@app.function(image=image, volumes={"/data": volume}, timeout=8 * 3600, cpu=4, memory=16384, ephemeral_disk=600 * 1024)
def fetch_parts(folder: str, root: str = "/data/fast", connections: int = 6, part_mb: int = 256):
    """Download one SeisBench folder from the GFZ mirror in parts, over a few connections.

    Every part must come back with exactly the requested bytes, and the file must open and read as HDF5.
    """
    import os
    import shutil
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import h5py
    import numpy as np

    base = f"https://seisbench.gfz-potsdam.de/mirror/datasets/{folder}"
    target = Path(root) / "datasets" / folder
    target.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.csv", "waveforms.hdf5"):
        if (target / name).exists():
            print(f"{folder}/{name} is already there", flush=True)
            continue
        with urllib.request.urlopen(urllib.request.Request(f"{base}/{name}", method="HEAD"), timeout=60) as reply:
            size = int(reply.headers["Content-Length"])
        local = Path("/tmp") / f"{folder}_{name}"
        with open(local, "wb") as handle:
            handle.truncate(size)
        descriptor, step = os.open(local, os.O_WRONLY), part_mb * 2**20

        def get(start, size=size, name=name, descriptor=descriptor):
            stop = min(start + step, size)
            for attempt in range(6):
                try:
                    request = urllib.request.Request(f"{base}/{name}", headers={"Range": f"bytes={start}-{stop - 1}"})
                    at = start
                    with urllib.request.urlopen(request, timeout=120) as reply:
                        if reply.status != 206:
                            raise OSError(f"status {reply.status}")
                        while block := reply.read(4 * 2**20):
                            os.pwrite(descriptor, block, at)
                            at += len(block)
                    if at != stop:
                        raise OSError(f"{at - start} bytes of {stop - start}")
                    return stop - start
                except OSError as error:
                    print(f"part at {start}: {error}, attempt {attempt + 1}", flush=True)
                    time.sleep(5 * (attempt + 1))
            raise RuntimeError(f"part at {start} failed")

        began, done, told = time.time(), 0, 0.0
        with ThreadPoolExecutor(connections) as pool:
            for job in as_completed([pool.submit(get, at) for at in range(0, size, step)]):
                done += job.result()
                if time.time() - told > 60 or done == size:
                    told = time.time()
                    rate = done / (told - began) / 1e6
                    left = (size - done) / rate / 6e7
                    print(
                        f"{folder}/{name}: {done / 1e9:.1f} of {size / 1e9:.1f} GB, {rate:.0f} MB/s, {left:.0f} min left",
                        flush=True,
                    )
        os.close(descriptor)
        if name.endswith("hdf5"):
            with h5py.File(local) as file:
                keys = list(file["data"].keys())
                for key in np.random.default_rng(0).choice(keys, size=min(50, len(keys)), replace=False):
                    if not np.isfinite(file["data"][key][:4]).all():
                        raise RuntimeError(f"unreadable block {key}")
                print(f"{folder}: {len(keys)} blocks, 50 read back", flush=True)
        shutil.copyfile(local, target / name)
        local.unlink()
        volume.commit()
    print(f"PARTS DONE {folder}", flush=True)


@app.function(image=image, volumes={"/data": volume}, timeout=3 * 3600, cpu=8, memory=65536)
def leakage(folders: str = "ethz,stead,geofon,instancecounts,iquique", min_overlap_s: float = 10.0):
    """Test and dev recordings of one dataset that also sit in another dataset's training split.

    Two records are the same recording when network and station agree and they share `min_overlap_s` seconds.
    Writes the names of the training traces to leave out. NEIC cannot be checked: it lists neither station nor
    time, so it has no entry in the result and `train` refuses it.
    """
    import json
    import urllib.request

    import numpy as np
    import pandas as pd

    mirror = "https://seisbench.gfz-potsdam.de/mirror/datasets"
    tables = {}
    for folder in folders.split(","):
        local = Path("/tmp") / f"{folder}.csv"
        urllib.request.urlretrieve(f"{mirror}/{folder}/metadata.csv", local)
        meta = pd.read_csv(local, low_memory=False)
        # SeisBench block names end in the number of samples at the native rate: "bucket0$3,:3,:2401"
        samples = pd.to_numeric(meta["trace_name"].astype(str).str.extract(r",:(\d+)$")[0], errors="coerce")
        hertz = pd.Series(100.0, index=meta.index)
        if "trace_sampling_rate_hz" in meta:
            hertz = pd.to_numeric(meta["trace_sampling_rate_hz"], errors="coerce")
        seconds = samples / hertz
        if folder == "stead":
            seconds = seconds.fillna(60.0)  # every STEAD record is 60 s
        unknown = int(seconds.isna().sum())
        if unknown > 0.001 * len(meta):
            raise RuntimeError(f"{folder}: {unknown} traces of unknown length, e.g. {meta['trace_name'].iloc[0]}")
        began = pd.to_datetime(meta["trace_start_time"], errors="coerce", utc=True, format="mixed")
        table = pd.DataFrame(
            {
                "name": meta["trace_name"],
                "key": meta["station_network_code"].astype(str).str.strip()
                + "."
                + meta["station_code"].astype(str).str.strip(),
                "start": (began - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds(),
                "split": meta["split"] if "split" in meta else "none",
            }
        )
        table["stop"] = table["start"] + seconds
        usable = table["start"].notna() & table["stop"].notna()
        tables[folder] = table[usable]
        print(
            f"TABLE {folder}: {len(table)} traces, {int((~usable).sum())} without times, "
            f"median {seconds.median():.0f} s, splits {table['split'].value_counts().to_dict()}, e.g. {table['key'].iloc[0]}",
            flush=True,
        )
    drop = {}
    for a, left in tables.items():
        train = left[left["split"] == "train"]
        groups = {k: g.sort_values("start") for k, g in train.groupby("key")}
        for b, right in tables.items():
            if a == b:
                continue
            for split in ("test", "dev"):
                judged, hit, names = right[right["split"] == split], 0, set()
                shared = judged[judged["key"].isin(groups)]
                for key, rows in shared.groupby("key"):
                    g = groups[key]
                    start, stop, label = g["start"].to_numpy(), g["stop"].to_numpy(), g["name"].to_numpy()
                    longest = (stop - start).max()
                    for s, e in zip(rows["start"], rows["stop"], strict=True):
                        i, j = np.searchsorted(start, [s - longest, e])
                        both = np.minimum(stop[i:j], e) - np.maximum(start[i:j], s) >= min_overlap_s
                        if both.any():
                            hit += 1
                            names.update(label[i:j][both])
                drop.setdefault(a, set()).update(names)
                if hit:
                    print(
                        f"LEAK train {a} -> {split} {b}: {hit} of {len(judged)} ({hit / len(judged):.2%}), from {len(names)} training traces",
                        flush=True,
                    )
    out = {k: sorted(map(str, v)) for k, v in drop.items()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "leakage.json").write_text(json.dumps(out))
    volume.commit()
    print("DROP", {k: len(v) for k, v in out.items()}, flush=True)


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=2 * 3600,
    gpu="L40S",
    cpu=16,
    memory=65536,
    ephemeral_disk=800 * 1024,
)
def calibrate(run: str, datasets: str, per_dataset: int = 4000):
    """Writes runs/<run>/release.pt: the network with one calibration per phase for data of unknown origin.

    Fitted on the same number of validation picks from every dataset, so no dataset dominates.
    """
    import dataclasses
    import json
    import sys

    import torch

    sys.path.insert(0, "/repo")
    from phasehunter.calibration import Calibrator, calibration_scores
    from phasehunter.stream import load

    device, names = torch.device("cuda"), datasets.split(",")
    local, net = _localise(names, ["dev"]), _load_run(run, device)
    fit, check = {0: [], 1: []}, []
    for n in names:
        curve, onset, phase = _curves("ours", net, _targets(local, n, "dev", "23", 40000), device)
        for k in (0, 1):
            rows = torch.nonzero(phase == k)[:, 0]
            rows = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))]
            half = min(per_dataset, len(rows) // 2)
            fit[k].append((curve[rows[:half]], onset[rows[:half]]))
            check.append((n, k, curve[rows[half : 2 * half]], onset[rows[half : 2 * half]]))
    fitted = {}
    for k, parts in fit.items():
        curve, onset = (torch.cat([part[i] for part in parts]).to(device) for i in (0, 1))
        fitted[k] = Calibrator.fit(curve, onset, limit=40000)
    for n, k, curve, onset in check:
        scores = calibration_scores(fitted[k](curve.to(device)), onset.to(device), reach=fitted[k].reach)
        kept = {m: round(scores[m], 4) for m in ("n", "mae", "cover68", "cover95", "width68")}
        print("SHARED", n, "PS"[k], json.dumps(kept), flush=True)
    folder = DATA / "runs" / run
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    saved["calibration"] = {"PS"[k]: dataclasses.asdict(c) for k, c in fitted.items()}
    torch.save(saved, folder / "release.pt")
    assert set(load(folder / "release.pt").calibration) == {"P", "S"}
    volume.commit()
    print("RELEASE", run, json.dumps(saved["calibration"]), flush=True)
