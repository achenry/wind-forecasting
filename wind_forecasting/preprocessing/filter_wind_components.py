#!/usr/bin/env python
"""Low-pass filter the wind velocity components (ws_horz_*, ws_vert_*) of a processed AWAKEN
parquet with the same first-order filter the controllers use (`_first_ord_filter`:
y[n] = alpha * y[n-1] + (1 - alpha) * x[n], alpha = exp(-dt / time_const)), and save the result
as a separate parquet that can be used as dataset.data_path for training.

Details
  * Filtering is done separately for each continuity group (groups are not contiguous in time)
    and restarts after every gap of missing values, so NaNs/nulls never propagate.
  * The filter state is initialised to the first sample of each run (scipy lfilter_zi), so
    there is no start-up transient towards 0. Because the filter is linear with unity DC gain,
    filtering the NORMALIZED data is then exactly equivalent to normalizing filtered raw data,
    so the existing normalization_consts csv stays valid (needed when the DataModule
    denormalizes, i.e. for TACTiS and the SVR).
  * alpha is computed from each group's own sampling interval (the parquet's native
    resolution, before the DataModule resamples to dataset.resample_freq).
  * All other columns (nd_cos, nd_sin, time, continuity_group, ...) are left unchanged.

Usage
  python filter_wind_components.py                         # default local AWAKEN unsmoothed file
  python filter_wind_components.py --input /scratch/ahenry/kfs3-flash/awaken_processed_unsmoothed_normalized.parquet
  python filter_wind_components.py --input in.parquet --output out.parquet --time_const 30
  python filter_wind_components.py --print_output_path --input in.parquet   # just print the default output path

Output (default): <input dir>/<name with "_normalized" -> "_lpf<T>s_normalized">.parquet, e.g.
  awaken_processed_unsmoothed_normalized.parquet -> awaken_processed_unsmoothed_lpf30s_normalized.parquet
"""
import argparse
import logging
import os

import numpy as np
import polars as pl
from scipy.signal import lfilter, lfilter_zi

DEFAULT_INPUT = ("/Users/ahenry/Documents/toolboxes/wind-forecasting/examples/data/awaken_data/"
                 "awaken_processed_unsmoothed_normalized.parquet")
DEFAULT_PREFIXES = ("ws_horz", "ws_vert")
DEFAULT_TIME_CONST = 30.0  # s, = wind_mag_lpf_time_const used for the filtered forecast metrics


def default_output_path(input_path, time_const):
    tag = f"_lpf{time_const:g}s"
    base, ext = os.path.splitext(input_path)
    if base.endswith("_normalized"):
        return base[: -len("_normalized")] + tag + "_normalized" + ext
    return base + tag + ext


def first_ord_filter(x, alpha):
    """Controller-style first-order low-pass filter, restarted on every run of finite values
    and initialised at the first value of the run."""
    y = np.full_like(x, np.nan, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        return y
    b, a = [1.0 - alpha], [1.0, -alpha]
    zi_unit = lfilter_zi(b, a)
    # boundaries of contiguous finite runs
    edges = np.flatnonzero(np.diff(np.concatenate(([0], finite.astype(np.int8), [0]))))
    for start, stop in zip(edges[::2], edges[1::2]):
        seg = x[start:stop].astype(np.float64)
        y[start:stop], _ = lfilter(b, a, seg, zi=zi_unit * seg[0])
    return y


def filter_dataframe(df, prefixes=DEFAULT_PREFIXES, time_const=DEFAULT_TIME_CONST):
    cols = [c for c in df.columns if c.startswith(tuple(f"{p}_" for p in prefixes))]
    if not cols:
        raise ValueError(f"No columns starting with {prefixes} found.")
    df = df.sort("continuity_group", "time")
    group = df["continuity_group"].to_numpy()
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    stops = np.r_[starts[1:], len(group)]
    t_s = df["time"].dt.epoch("ns").to_numpy() / 1e9

    out = {c: df[c].to_numpy().astype(np.float64, copy=True) for c in cols}
    alphas = []
    for start, stop in zip(starts, stops):
        if stop - start < 2:
            continue
        dts = np.diff(t_s[start:stop])
        dt = float(np.median(dts))
        if not np.allclose(dts, dt, rtol=1e-3):
            logging.warning(f"continuity_group {group[start]}: non-uniform sampling "
                            f"(dt {dts.min():.3g}-{dts.max():.3g} s); using median dt={dt:.3g} s")
        alpha = float(np.exp(-dt / time_const))
        alphas.append(alpha)
        for c in cols:
            out[c][start:stop] = first_ord_filter(out[c][start:stop], alpha)

    logging.info(f"Filtered {len(cols)} columns over {len(starts)} continuity groups "
                 f"(time_const={time_const} s, alpha in [{min(alphas):.4f}, {max(alphas):.4f}]).")
    # write back with the original dtype; values that were null in the input stay null
    return df.with_columns([
        pl.when(pl.col(c).is_null()).then(None)
        .otherwise(pl.Series(f"__{c}", out[c]).cast(df.schema[c])).alias(c)
        for c in cols
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=DEFAULT_INPUT)
    p.add_argument("--output", default=None)
    p.add_argument("--time_const", type=float, default=DEFAULT_TIME_CONST)
    p.add_argument("--prefixes", nargs="+", default=list(DEFAULT_PREFIXES))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--print_output_path", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    output = args.output or default_output_path(args.input, args.time_const)
    if args.print_output_path:
        print(output)
        return
    if os.path.exists(output) and not args.overwrite:
        logging.info(f"{output} exists; use --overwrite to regenerate.")
        return

    df = pl.read_parquet(args.input)
    filtered = filter_dataframe(df, args.prefixes, args.time_const)
    tmp = f"{output}.tmp{os.getpid()}"  # unique: two pipelines may create the file concurrently
    filtered.write_parquet(tmp)
    os.replace(tmp, output)
    logging.info(f"Wrote {output}")


if __name__ == "__main__":
    main()
