"""
Prepare the two OPEN cohorts used in v4 and write them as one CHARTEVENTS-style CSV
(SUBJECT_ID, ITEMID, CHARTTIME, VALUENUM) that the rest of the pipeline reads unchanged.

Run this where the experiments run (your own Google Colab session or your own PC). Both sources
are open access: no PhysioNet credentialing, no data use agreement.

  mimicwdb : MIMIC-III Waveform Database Matched Subset v1.0 (PhysioNet, Open Access)
             https://doi.org/10.13026/c2294b  - bedside-monitor "numerics" records of ICU patients
             (Beth Israel Deaconess Medical Center, Boston). Channels: HR, RESP, SpO2, ABP mean,
             NBP mean. Read with the `wfdb` package directly from PhysioNet.
  vitaldb  : VitalDB v1.0.0 (CC BY 4.0) https://doi.org/10.13026/czw8-9p62 - intraoperative
             Solar8000 monitor numerics (Seoul National University Hospital). Channels: HR,
             PLETH_SPO2, ART_MBP, NIBP_MBP, RR_CO2, BT. Read with the `vitaldb` package.

Selection (pre-specified, seeded, the same for every experiment):
  * mimicwdb: patients whose numerics record has HR, RESP, SpO2 AND an arterial mean pressure
    (needed for the invasive-BP target); patients are drawn in a seeded random order until
    --n_patients are collected.
  * vitaldb : cases that have HR, PLETH_SPO2 and ART_MBP; seeded random sample of --n_patients.
  * Every signal is aggregated to the MEDIAN per --bin_min-minute bin (time-stamped at the bin
    start); empty bins produce no event. The plausibility filter of new_dataset.py is applied later,
    exactly as for MIMIC-III CHARTEVENTS.

  python open_data.py --out /content/drive/MyDrive/ct_https/OPEN_EVENTS.csv --n_patients 1000

The download is resumable: every patient is cached as a small parquet/CSV part in --parts, so a
Colab disconnect only loses the patient in progress. A JSON manifest (sources, selection, counts,
package versions) is written next to the CSV - keep it with the results, it documents the data.
"""
import argparse, glob, json, os, random, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BASE_TIME = pd.Timestamp("2100-01-01")          # VitalDB has no dates: synthetic start per case
VITALDB_SUBJECT_OFFSET = 10_000_000             # keeps VitalDB ids disjoint from MIMIC subject ids

# ---- MIMIC-III Waveform Matched Subset ---------------------------------------------------------
WDB = "mimic3wdb-matched/1.0"
# numerics channel names vary between monitor configurations: normalised (upper case, no spaces)
WDB_ALIASES = {
    900001: ("HR",),
    900002: ("RESP", "RR"),
    900003: ("ABPMEAN", "ARTMEAN"),
    900004: ("NBPMEAN",),
    900005: ("SPO2", "%SPO2"),
}
WDB_REQUIRED = (900001, 900002, 900003, 900005)

# ---- VitalDB -----------------------------------------------------------------------------------
VDB_TRACKS = {
    910001: "Solar8000/HR",
    910002: "Solar8000/RR_CO2",
    910003: "Solar8000/ART_MBP",
    910004: "Solar8000/NIBP_MBP",
    910005: "Solar8000/PLETH_SPO2",
    910006: "Solar8000/BT",
}
VDB_REQUIRED = ("Solar8000/HR", "Solar8000/PLETH_SPO2", "Solar8000/ART_MBP")


def _norm(name):
    return name.replace(" ", "").upper()


def _bin_events(times_min, cols, sid, bin_min):
    """times_min: (T,) minutes since start; cols: {itemid: (T,) values} -> long DataFrame."""
    b = np.floor(np.asarray(times_min) / bin_min).astype(np.int64)
    out = []
    for it, v in cols.items():
        v = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(v)
        if not ok.any():
            continue
        s = pd.Series(v[ok]).groupby(b[ok]).median()
        out.append(pd.DataFrame({"SUBJECT_ID": sid, "ITEMID": it, "_bin": s.index.to_numpy(),
                                 "VALUENUM": s.to_numpy(np.float32)}))
    if not out:
        return None
    return pd.concat(out, ignore_index=True)


def _wfdb_patient(sub, bin_min, max_hours):
    """sub = 'p00/p000020/' -> long frame of all numerics records of that patient, or None."""
    import wfdb
    sid = int(sub.strip("/").split("/")[-1][1:])
    recs = [r for r in wfdb.get_record_list(f"{WDB}/{sub}") if r.endswith("n")]
    frames, offset_min = [], None
    for rec in recs:
        pdir = f"{WDB}/{sub.rstrip('/')}"
        h = wfdb.rdheader(rec, pn_dir=pdir)
        names = {_norm(n): i for i, n in enumerate(h.sig_name)}
        idx = {}
        for it, al in WDB_ALIASES.items():
            for a in al:
                if a in names:
                    idx[it] = names[a]; break
        if not all(it in idx for it in WDB_REQUIRED):
            continue
        if h.base_date is None or h.base_time is None:
            continue
        start = pd.Timestamp.combine(h.base_date, h.base_time)
        n_max = int(max_hours * 3600 * h.fs) if max_hours else None
        kw = {"sampto": min(h.sig_len, n_max)} if n_max else {}
        r = wfdb.rdrecord(rec, pn_dir=pdir, channels=sorted(set(idx.values())), **kw)
        pos = {c: k for k, c in enumerate(sorted(set(idx.values())))}
        t_min = np.arange(r.p_signal.shape[0]) / h.fs / 60.0
        if offset_min is None:
            first = start
        offset_min = (start - first) / pd.Timedelta(minutes=1)
        cols = {it: r.p_signal[:, pos[c]] for it, c in idx.items()}
        f = _bin_events(t_min + offset_min, cols, sid, bin_min)
        if f is not None:
            frames.append(f)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df.groupby(["SUBJECT_ID", "ITEMID", "_bin"], as_index=False)["VALUENUM"].median()
    df["CHARTTIME"] = first.floor("min") + pd.to_timedelta(df["_bin"] * bin_min, unit="m")
    return df.drop(columns="_bin")


def _vitaldb_case(caseid, bin_min, max_hours):
    import vitaldb
    tracks = list(VDB_TRACKS.values())
    x = vitaldb.load_case(int(caseid), tracks, 60)          # one value per minute
    if x is None or len(x) == 0:
        return None
    if max_hours:
        x = x[: int(max_hours * 60)]
    t_min = np.arange(x.shape[0], dtype=np.float64)
    cols = {it: x[:, k] for k, it in enumerate(VDB_TRACKS)}
    sid = VITALDB_SUBJECT_OFFSET + int(caseid)
    df = _bin_events(t_min, cols, sid, bin_min)
    if df is None:
        return None
    df["CHARTTIME"] = BASE_TIME + pd.to_timedelta(df["_bin"] * bin_min, unit="m")
    return df.drop(columns="_bin")


def _fetch_retry(fetch, c, name):
    for attempt in range(3):
        try:
            return fetch(c), None
        except Exception as e:                    # network hiccup: retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    print(f"[{name}] {c}: giving up ({err})", flush=True)
    return None, err


def _collect(name, candidates, fetch, n_patients, parts_dir, workers=16, log_every=50):
    """Fetch candidates (seeded order) in parallel until n_patients usable ones are cached.
    Candidates are taken in order, so the selected set depends only on the seed (and on which
    candidates are usable), not on the number of workers - except that up to `workers` extra
    usable candidates may be fetched in the last batch; they are cached but only the first
    n_patients in seeded order are written to the CSV (see _selected)."""
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(parts_dir, exist_ok=True)
    keyf = lambda c: str(c).strip("/").replace("/", "_")
    done = {os.path.basename(f).split(".")[0] for f in glob.glob(os.path.join(parts_dir, "*.csv.gz"))}
    skipped_file = os.path.join(parts_dir, "_skipped.txt")
    skipped = set(open(skipped_file).read().split()) if os.path.isfile(skipped_file) else set()
    t0 = time.time()
    todo = [c for c in candidates if keyf(c) not in done and keyf(c) not in skipped]

    def n_ok():
        return sum(1 for c in candidates if keyf(c) in done)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        i = 0
        while n_ok() < n_patients and i < len(todo):
            batch = todo[i: i + workers * 2]; i += len(batch)
            for c, (df, err) in zip(batch, ex.map(lambda c: _fetch_retry(fetch, c, name), batch)):
                k = keyf(c)
                if err is not None:
                    continue                      # not marked as skipped: retried in a later run
                if df is None or df.empty:
                    skipped.add(k)
                    with open(skipped_file, "a") as f:
                        f.write(k + "\n")
                    continue
                tmp = os.path.join(parts_dir, k + ".tmp.gz")
                df.to_csv(tmp, index=False, compression="gzip")
                os.replace(tmp, os.path.join(parts_dir, k + ".csv.gz"))
                done.add(k)
            print(f"[{name}] {min(n_ok(), n_patients)}/{n_patients} patients, {len(skipped)} unusable, "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)
    return _selected(candidates, done, n_patients, keyf)


def _selected(candidates, done, n_patients, keyf):
    """The first n_patients usable candidates in seeded order (independent of download order)."""
    sel = [keyf(c) for c in candidates if keyf(c) in done][:n_patients]
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output CSV (CHARTEVENTS format), e.g. .../OPEN_EVENTS.csv")
    ap.add_argument("--parts", default=None, help="per-patient cache folder (default: <out dir>/open_parts)")
    ap.add_argument("--cohorts", nargs="+", default=["mimicwdb", "vitaldb"], choices=["mimicwdb", "vitaldb"])
    ap.add_argument("--n_patients", type=int, default=1000, help="patients per cohort")
    ap.add_argument("--bin_min", type=int, default=5, help="aggregation bin in minutes (median per bin)")
    ap.add_argument("--max_hours", type=float, default=72.0,
                    help="use at most the first N hours of each record (bounds download time)")
    ap.add_argument("--seed", type=int, default=2026, help="seed of the patient order (fixed, documented)")
    ap.add_argument("--workers", type=int, default=32, help="parallel downloads")
    a = ap.parse_args()
    parts = a.parts or os.path.join(os.path.dirname(os.path.abspath(a.out)), "open_parts")
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a), "python": sys.version.split()[0],
                "sources": {}, "counts": {}}
    selected = {}

    if "mimicwdb" in a.cohorts:
        import wfdb
        manifest["sources"]["mimicwdb"] = {
            "name": "MIMIC-III Waveform Database Matched Subset v1.0 (numerics records)",
            "doi": "10.13026/c2294b", "access": "PhysioNet Open Access", "wfdb": wfdb.__version__,
            "channels": {str(k): v for k, v in WDB_ALIASES.items()}, "required": WDB_REQUIRED}
        subs = wfdb.get_record_list(WDB)
        random.Random(a.seed).shuffle(subs)
        manifest["counts"]["mimicwdb_candidates"] = len(subs)
        selected["mimicwdb"] = _collect("mimicwdb", subs, lambda s: _wfdb_patient(s, a.bin_min, a.max_hours),
                                        a.n_patients, os.path.join(parts, "mimicwdb"), a.workers)

    if "vitaldb" in a.cohorts:
        import vitaldb
        manifest["sources"]["vitaldb"] = {
            "name": "VitalDB v1.0.0 (Solar8000 numerics)", "doi": "10.13026/czw8-9p62",
            "license": "CC BY 4.0", "vitaldb": getattr(vitaldb, "__version__", "unknown"),
            "tracks": {str(k): v for k, v in VDB_TRACKS.items()}, "required": VDB_REQUIRED}
        cases = sorted(int(c) for c in vitaldb.find_cases(list(VDB_REQUIRED)))
        random.Random(a.seed).shuffle(cases)
        manifest["counts"]["vitaldb_candidates"] = len(cases)
        selected["vitaldb"] = _collect("vitaldb", cases, lambda c: _vitaldb_case(c, a.bin_min, a.max_hours),
                                       a.n_patients, os.path.join(parts, "vitaldb"), a.workers)

    files = []
    for co in a.cohorts:
        fs = [os.path.join(parts, co, k + ".csv.gz") for k in selected[co]]
        manifest["counts"][f"{co}_patients"] = len(fs)
        manifest[f"{co}_selected"] = selected[co]
        files += fs
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[["SUBJECT_ID", "ITEMID", "CHARTTIME", "VALUENUM"]].sort_values(["SUBJECT_ID", "CHARTTIME", "ITEMID"])
    df.to_csv(a.out, index=False)
    manifest["counts"]["events"] = int(len(df))
    manifest["counts"]["events_per_itemid"] = {str(k): int(v) for k, v in df["ITEMID"].value_counts().sort_index().items()}
    with open(os.path.splitext(a.out)[0] + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    print(f"wrote {a.out}: {len(df)} events, {df['SUBJECT_ID'].nunique()} patients")


if __name__ == "__main__":
    main()
