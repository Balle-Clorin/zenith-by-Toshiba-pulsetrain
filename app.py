"""
TOSH-9001R Pulse Train L/R Channel Timing (Zenith / HTA) Analyzer -- Streamlit web app
--------------------------------------------------------------------------------------
Web-app version of tosh9001r_pulse_azimuth_analyzer.py. Same DSP core:
pulse detection, FFT upsampling for sub-sample L/R peak timing, MAD outlier
rejection, burst splitting, along-groove offset (um) vs radius, burst trend fits.

Note: this is a zenith/HTA test, not an azimuth test.

REV4: angle correction (default +5.6 deg); bursts assigned before outlier rejection; time axes reversed (0 s right), radius axes low to high (125 mm right); timing sign changed to R-L positive = R leads (was t_R - t_L); parabolic peak refinement (no grid quantisation); tracking angle from the L/R timing, sin(angle) = lead * v / w (lead = R earlier than L, positive = R leads),
angle trend across the bursts and its value at the expected null radius, and an optional compensation of the
once-per-revolution variation caused by an off-centre record (mean + 1/rev sinusoid fitted per burst).
"""

import gc
import io
from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import find_peaks, resample

# ----------------------------------------------------------------
# Script identity (shown in header of the result page)
# ----------------------------------------------------------------
SCRIPT_NAME = "tosh9001r_pulse_zenith_analyzer"  # display name (file on GitHub is app.py)
SCRIPT_REV = "REV4"

# ----------------------------------------------------------------
# Defaults (adjustable in sidebar)
# ----------------------------------------------------------------
DEF_PEAK_THRESHOLD_FRAC = 0.3
DEF_MIN_PEAK_DISTANCE = 50
DEF_HALF_WINDOW = 60
DEF_UPSAMPLE = 50
DEF_BURST_GAP = 5000
DEF_MAD_MULT = 6.0
DEF_RADIUS_START = 125.0
DEF_RADIUS_END = 119.5
DEF_RPM = 45.0
DEF_CONTACT_UM = 20.0      # effective contact width w (um): sin(angle) = lead * v / w
DEF_ANGLE_CORR = 5.6       # corrective angle offset (deg) at the reference speed, added to the measured angle
REF_RPM = 100.0 / 3.0      # speed at which DEF_ANGLE_CORR applies (33.33 rpm)
DEF_R_NULL = 120.9         # expected outer null radius (mm)
DEF_DESCRIPTION = "JVC QL-Y5F SHURE V15-IV SASB VTA NO SHIM PH-8, TOSH-9001R pulse zenith/HTA test"

BASE_FONT = 13
PLOT_HALF_WINDOW_US = 500   # single-pulse plot: +/- this many us around window centre (display only)


# ----------------------------------------------------------------
# DSP core
# ----------------------------------------------------------------
def load_audio_bytes(raw):
    sr, data = wavfile.read(io.BytesIO(raw))
    if data.ndim == 1:
        raise ValueError("File is mono -- this test requires a stereo L/R recording.")
    data = data.astype(np.float64)
    return sr, data[:, 0].copy(), data[:, 1].copy()


def detect_pulses(L, R, thr_frac, min_dist):
    env = np.abs(L) + np.abs(R)
    thresh = thr_frac * np.max(env)
    peaks, _ = find_peaks(env, height=thresh, distance=min_dist)
    return peaks


def peak_index(y):
    """Position of the maximum with parabolic refinement (removes the 1/upsample grid quantisation,
    which does not average out when the pulses are locked to the sample clock)."""
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1:
        d = y[i - 1] - 2.0 * y[i] + y[i + 1]
        if d < 0:
            return i + 0.5 * (y[i - 1] - y[i + 1]) / d
    return float(i)


def measure_offsets(L, R, peaks, sr, half_win, up):
    dt_list, valid = [], []
    for p in peaks:
        lo, hi = p - half_win, p + half_win
        if lo < 0 or hi >= len(L):
            continue
        segL, segR = L[lo:hi], R[lo:hi]
        upL = resample(segL, len(segL) * up)
        upR = resample(segR, len(segR) * up)
        iL = peak_index(np.abs(upL))
        iR = peak_index(np.abs(upR))
        dt_list.append((iL - iR) / up / sr * 1e6)   # R minus L timing: positive = R earlier (R leads)
        valid.append(p)
    return np.array(valid), np.array(dt_list)


def reject_outliers(peaks, dt_us, mad_mult):
    median = np.median(dt_us)
    mad = np.median(np.abs(dt_us - median)) + 1e-12
    keep = np.abs(dt_us - median) < mad_mult * mad
    return peaks[keep], dt_us[keep]


def split_into_bursts(peaks, dt_us, gap):
    if len(peaks) == 0:
        return []
    gap_idx = np.where(np.diff(peaks) > gap)[0]
    bounds = [0] + list(gap_idx + 1) + [len(peaks)]
    return [(peaks[bounds[i]:bounds[i + 1]], dt_us[bounds[i]:bounds[i + 1]])
            for i in range(len(bounds) - 1)]


def radius_at_time(t, t0, t1, r0, r1):
    frac = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return r0 + frac * (r1 - r0)


def groove_velocity_mps(radius_mm, rpm):
    return radius_mm / 1000.0 * (rpm / 60.0 * 2 * np.pi)


def compute_track_offsets_um(peaks, dt_us, sr, r0, r1, rpm, t_span=None):
    t = peaks / sr
    t0, t1 = t_span if t_span is not None else (t[0], t[-1])
    radius_mm = radius_at_time(t, t0, t1, r0, r1)
    vel = groove_velocity_mps(radius_mm, rpm)
    offset_um = vel * dt_us * 1e-6 * 1e6
    return radius_mm, vel, offset_um


def compute_burst_trend(bursts, radius_mm, offset_um, sr):
    bt, br, bdt, bof = [], [], [], []
    idx = 0
    for pk, dt in bursts:
        n = len(dt)
        if n == 0:
            continue
        bt.append(np.mean(pk / sr))
        br.append(np.mean(radius_mm[idx:idx + n]))
        bdt.append(np.mean(dt))
        bof.append(np.mean(offset_um[idx:idx + n]))
        idx += n
    bt, br, bdt, bof = map(np.array, (bt, br, bdt, bof))
    dt_fit = np.polyfit(bt, bdt, 1) if len(bt) >= 2 else np.array([np.nan, np.nan])
    of_fit = np.polyfit(br, bof, 1) if len(br) >= 2 else np.array([np.nan, np.nan])
    return dict(t_mean=bt, radius_mean=br, dt_mean=bdt, offset_mean=bof,
                dt_fit=dt_fit, offset_fit=of_fit)


def burst_ids(peaks, gap):
    ids = np.zeros(len(peaks), dtype=int)
    if len(peaks) > 1:
        ids[1:] = np.cumsum(np.diff(peaks) > gap)
    return ids


def angle_from_lead(lead_us, vel_mps, w_um):
    """Tracking angle (deg), positive = R leads L.  sin(angle) = lead * v / w  (us * m/s = um)."""
    return np.degrees(np.arcsin(np.clip(lead_us * vel_mps / w_um, -1.0, 1.0)))


def rev_fit_mean(t, y, f_rev):
    """Mean of y at the burst centre, free of a once-per-revolution variation.
    Fits y = a + d (t - tc) + b cos(w t) + c sin(w t); a is the compensated mean.  Needs >= 1.5 revolutions,
    otherwise the plain mean is returned (ok False)."""
    plain = float(np.mean(y))
    n = len(y)
    if n < 12 or (t[-1] - t[0]) < 1.5 / f_rev:
        return dict(comp=plain, plain=plain, amp=np.nan, ok=False)
    w = 2 * np.pi * f_rev
    tc = float(np.mean(t))
    A = np.column_stack([np.ones(n), t - tc, np.cos(w * t), np.sin(w * t)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return dict(comp=float(coef[0]), plain=plain, amp=float(np.hypot(coef[2], coef[3])), ok=True)


def eccentricity_fit(t_s, f_rev, r_mm):
    """Apparent eccentricity from the pulse arrival times of one burst.
    An off-centre record changes the groove speed under the stylus once per revolution, so the pulse arrival
    times deviate from a straight line by A sin(w t + phi) with A = (e / r) / (2 pi f_rev).
    Includes any once-per-revolution speed variation of the turntable."""
    n = len(t_s)
    if n < 12 or (t_s[-1] - t_s[0]) < 1.5 / f_rev:
        return None
    T = float(np.median(np.diff(t_s)))
    idx = np.round((t_s - t_s[0]) / T)
    w = 2 * np.pi * f_rev
    A = np.column_stack([np.ones(n), idx, np.cos(w * t_s), np.sin(w * t_s)])
    coef, *_ = np.linalg.lstsq(A, t_s, rcond=None)
    amp = float(np.hypot(coef[2], coef[3]))
    line = A[:, :2] @ coef[:2]
    return dict(amp_s=amp, ecc_um=amp * w * r_mm * 1000.0, resid_ms=(t_s - line) * 1e3,
                fit_ms=(A[:, 2:] @ coef[2:]) * 1e3, t=t_s)


def angle_trend(rad_c, ang_c, r_null):
    """Straight line through the burst angles; returns value at r_null, its 1-sigma, slope (deg/mm)."""
    rad_c, ang_c = np.asarray(rad_c, float), np.asarray(ang_c, float)
    ok = np.isfinite(rad_c) & np.isfinite(ang_c)
    rad_c, ang_c = rad_c[ok], ang_c[ok]
    if len(rad_c) < 2:
        return dict(value=np.nan, se=np.nan, slope=np.nan, coef=None)
    if len(rad_c) >= 4:
        p, cov = np.polyfit(rad_c, ang_c, 1, cov=True)
        var = r_null ** 2 * cov[0, 0] + 2 * r_null * cov[0, 1] + cov[1, 1]
        se = float(np.sqrt(max(var, 0.0)))
    else:
        p, se = np.polyfit(rad_c, ang_c, 1), np.nan
    return dict(value=float(np.polyval(p, r_null)), se=se, slope=float(p[0]), coef=p)


# ----------------------------------------------------------------
# Plot
# ----------------------------------------------------------------
def make_figure(L, R, sr, peaks, dt_us, bursts, radius_mm, offset_um, trend,
                half_win, up, r0, r1, rpm, title_lines, ang=None):
    plt.rcParams.update({"font.size": BASE_FONT})
    plt.style.use("dark_background")
    fig, axes = plt.subplots(7 if ang else 5, 1, figsize=(13, 27 if ang else 19), facecolor="#1e1e1e")
    for a in axes:
        a.set_facecolor("#1e1e1e")
    fig.suptitle(title_lines, fontsize=BASE_FONT, color="white")

    t = np.arange(len(L)) / sr
    ax = axes[0]
    step = max(1, len(L) // 400000)  # decimate for plotting only
    ax.plot(t[::step], L[::step], color="#00e5ff", linewidth=0.4, label="L")
    ax.plot(t[::step], R[::step], color="#ff5252", linewidth=0.4, label="R", alpha=0.7)
    ax.plot(peaks / sr, np.zeros_like(peaks), "|", color="yellow", markersize=8, label="detected pulses")
    ax.invert_xaxis()
    ax.set_title("Full waveform overview")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    ex = np.argmin(np.abs(dt_us - np.median(dt_us)))
    p = peaks[ex]
    segL, segR = L[p - half_win:p + half_win], R[p - half_win:p + half_win]
    upL, upR = resample(segL, len(segL) * up), resample(segR, len(segR) * up)
    tt = (np.arange(len(upL)) - len(upL) / 2) / (sr * up) * 1e6
    iL, iR = np.argmax(np.abs(upL)), np.argmax(np.abs(upR))
    ax.plot(tt, upL, color="#00e5ff", linewidth=1.0, label="L (upsampled)")
    ax.plot(tt, upR, color="#ff5252", linewidth=1.0, label="R (upsampled)")
    ax.axvline(tt[iL], color="#00e5ff", linestyle="--", linewidth=0.8)
    ax.axvline(tt[iR], color="#ff5252", linestyle="--", linewidth=0.8)
    ax.set_title(f"Example single pulse, upsampled {up}x  "
                 f"(this pulse: R-L timing = {(iL - iR) / up / sr * 1e6:+.3f} us)")
    ax.set_xlabel("time relative to window center (us)")
    ax.set_ylabel("amplitude")
    ax.set_xlim(-PLOT_HALF_WINDOW_US, PLOT_HALF_WINDOW_US)
    in_view = np.abs(tt) <= PLOT_HALF_WINDOW_US
    if np.any(in_view):
        ymax = max(np.max(np.abs(upL[in_view])), np.max(np.abs(upR[in_view]))) * 1.08
        ax.set_ylim(-ymax, ymax)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[2]
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, max(len(bursts), 1)))
    for i, (pk, dt) in enumerate(bursts):
        if len(dt):
            ax.plot(pk / sr, dt, ".", color=colors[i], markersize=3, label=f"burst {i + 1}")
    ax.axhline(np.median(dt_us), color="white", linestyle="--", linewidth=0.8, label="overall median")
    ax.plot(trend["t_mean"], trend["dt_mean"], "D", color="white", markersize=7,
            markeredgecolor="black", label="burst average", zorder=5)
    for tx, dy in zip(trend["t_mean"], trend["dt_mean"]):
        ax.annotate(f"{dy:+.2f}", (tx, dy), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=14, fontweight="bold", color="white", zorder=6)
    if len(trend["t_mean"]) >= 2:
        tl = np.array([trend["t_mean"].min(), trend["t_mean"].max()])
        ax.plot(tl, np.polyval(trend["dt_fit"], tl), "-", color="cyan", linewidth=1.5,
                label=f"trend: {trend['dt_fit'][0]:+.3f} us/s")
    ax.invert_xaxis()
    ax.set_title("Per-pulse L/R timing offset across the recording")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("R-L timing (us), + = R leads")
    ax.legend(loc="upper right", fontsize=7, ncol=2)

    ax = axes[3]
    ax.hist(dt_us, bins=40, color="#69f0ae", edgecolor="black", linewidth=0.3)
    ax.axvline(np.median(dt_us), color="yellow", linestyle="--", linewidth=1.2,
               label=f"median = {np.median(dt_us):+.3f} us")
    ax.set_title("Distribution of per-pulse timing offsets")
    ax.set_xlabel("R-L timing (us), + = R leads")
    ax.set_ylabel("count")
    leg = ax.legend(loc="upper right", fontsize=20)
    for tx in leg.get_texts():
        tx.set_fontweight("bold")
        tx.set_color("white")

    ax = axes[4]
    ax.plot(radius_mm, offset_um, ".", color="#ffab40", markersize=3)
    ax.axhline(np.median(offset_um), color="white", linestyle="--", linewidth=0.8,
               label=f"median = {np.median(offset_um):+.3f} um")
    ax.plot(trend["radius_mean"], trend["offset_mean"], "D", color="white", markersize=7,
            markeredgecolor="black", label="burst average", zorder=5)
    for rx, oy in zip(trend["radius_mean"], trend["offset_mean"]):
        ax.annotate(f"{oy:+.2f}", (rx, oy), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=14, fontweight="bold", color="white", zorder=6)
    if len(trend["radius_mean"]) >= 2:
        rl = np.array([trend["radius_mean"].min(), trend["radius_mean"].max()])
        ax.plot(rl, np.polyval(trend["offset_fit"], rl), "-", color="cyan", linewidth=1.5,
                label=f"trend: {trend['offset_fit'][0]:+.4f} um/mm")
    ax.set_title(f"Along-groove L/R contact-point offset vs. groove radius "
                 f"({r0:.1f}-{r1:.1f} mm, {rpm:.2f} RPM)")
    ax.set_xlabel("groove radius (mm)")
    ax.set_ylabel("offset (um)")
    ax.legend(loc="upper right", fontsize=8)

    if ang:
        # ---- angle vs radius ----
        ax = axes[5]
        ax.plot(radius_mm, ang["pulse_deg"], ".", color="#ffab40", markersize=3, label="per pulse")
        ax.axhline(0.0, color="#888888", linewidth=0.8)
        ax.plot(ang["rad_c"], ang["ang_c"], "D", color="white", markersize=8, markeredgecolor="black",
                label="burst value" + (" (1/rev compensated)" if ang["compensated"] else " (plain mean)"), zorder=5)
        for rx, ay in zip(ang["rad_c"], ang["ang_c"]):
            ax.annotate(f"{ay:+.2f}\u00b0", (rx, ay), xytext=(0, 12), textcoords="offset points",
                        ha="center", fontsize=14, fontweight="bold", color="white", zorder=6)
        tr = ang["trend"]
        if tr["coef"] is not None:
            rl = np.array([min(radius_mm.min(), ang["r_null"]), max(radius_mm.max(), ang["r_null"])])
            ax.plot(rl, np.polyval(tr["coef"], rl), "-", color="cyan", linewidth=1.5,
                    label=f"trend: {tr['slope']:+.3f} deg/mm")
            ax.plot([ang["r_null"]], [tr["value"]], "o", color="#69f0ae", markersize=11, markeredgecolor="black",
                    zorder=7, label=f"at {ang['r_null']:.1f} mm: {tr['value']:+.2f}\u00b0"
                                    + (f" \u00b1 {tr['se']:.2f}" if np.isfinite(tr["se"]) else ""))
            ax.axvline(ang["r_null"], color="#69f0ae", linestyle=":", linewidth=1.0)
        ax.set_title(f"Tracking angle from L/R timing, sin(angle) = lead x v / w, w = {ang['w_um']:.1f} um, "
                     f"{rpm:.2f} RPM, correction {ang['corr']:+.2f} deg  (positive = R leads L)")
        ax.set_xlabel("groove radius (mm)")
        ax.set_ylabel("angle (deg)")
        ax.legend(loc="best", fontsize=8)

        # ---- eccentricity diagnostic ----
        ax = axes[6]
        colors_e = plt.cm.plasma(np.linspace(0.15, 0.9, max(len(ang["ecc"]), 1)))
        for i, e in enumerate(ang["ecc"]):
            if e is None:
                continue
            ax.plot(e["t"], e["resid_ms"], ".", color=colors_e[i], markersize=3)
            ax.plot(e["t"], e["fit_ms"], "-", color="white", linewidth=1.0)
            ax.annotate(f"burst {i + 1}: {e['ecc_um']:.0f} um", (e["t"].mean(), e["fit_ms"].max()),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color="white")
        ax.invert_xaxis()
        ax.set_title("Pulse arrival time minus straight line, with the once-per-revolution sinus "
                     "(apparent eccentricity, includes any 1/rev speed variation)")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("deviation (ms)")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


ECC_GUIDE = """
**What the dots are**
- The pulses should arrive at perfectly even intervals, 20 ms apart at 45 rpm.
- Each dot is one pulse's arrival time minus where it would be on an ideal evenly spaced line.
  The vertical axis is that deviation in milliseconds.
- The white sinus is a once-per-revolution curve fitted through the dots.
- Each coloured group is one burst (four groups, with the gaps between bursts not plotted).
  At 45 rpm a 5 s burst holds 3.75 turns, so each group shows about four waves.

**Why it is a sinus**
- If the record's centre hole is not exactly on the spindle, the groove swings toward and away from the
  stylus once per turn.
- The groove then moves slightly faster, then slower, under the stylus. The pulses arrive a little early,
  then a little late, and the pattern repeats every revolution.
- The height of the wave is the amplitude.

**What um means**
- It is the *apparent eccentricity*: how far the record centre is displaced from the spindle centre,
  in micrometres.
- It follows from the wave amplitude: eccentricity = amplitude x 2 pi x revolutions per second x radius.
  The same amplitude gives a larger um at a larger radius, because the radius is part of the formula.
- Real records are typically a few hundred um off-centre.

**How to use it**
- The same um in all four bursts, with clean sinus waves: a real off-centre record, and the compensation
  works as intended.
- A flat line near 0 um: a well-centred record.
- Bursts that disagree, or a ragged curve: something else adds to the timing, such as speed instability.
- The plot cannot separate an off-centre record from a turntable that speeds up and slows down once per
  revolution, so the um value is an upper limit for the record alone.

The matching wobble in the angle is the "1/rev amp" column in the burst table. At 400 um it is roughly
+/-0.2 deg, which is why the plain average over a burst is already close.
"""


# ----------------------------------------------------------------
# UI
# ----------------------------------------------------------------
st.set_page_config(page_title="TOSH-9001R Zenith/HTA Analyzer", layout="wide")

st.title("TOSH-9001R Pulse Train L/R Timing (Zenith / HTA) Analyzer")
st.caption(f"Script: **{SCRIPT_NAME}**  |  Revision: **{SCRIPT_REV}**")

with st.sidebar:
    st.header("Input")
    uploaded = st.file_uploader("Stereo WAV recording", type=["wav"])
    description = st.text_area("User description", value=DEF_DESCRIPTION, height=100)

    st.header("Groove model")
    r_start = st.number_input("Radius at first pulse (mm)", value=DEF_RADIUS_START, step=0.1)
    r_end = st.number_input("Radius at last pulse (mm)", value=DEF_RADIUS_END, step=0.1)
    rpm = st.number_input("Turntable RPM", value=DEF_RPM, step=0.01, format="%.2f")

    st.header("Angle from timing")
    w_um = st.number_input("Contact width w (um)", value=DEF_CONTACT_UM, min_value=1.0, step=1.0,
                           help="Effective width between the two contact points: sin(angle) = lead x v / w. "
                                "Sets the scale of the angle; the timing itself does not depend on it.")
    static_off = st.number_input("Static timing offset (us)", value=0.0, step=0.1, format="%.2f",
                                 help="Fixed L/R delay of the chain, subtracted from the R-before-L lead.")
    corr_ref = st.number_input("Angle correction at 33.33 rpm (deg)", value=DEF_ANGLE_CORR, step=0.1, format="%.2f",
                               help="Constant corrective offset ADDED to the measured angle, as measured at "
                                    "33.33 rpm. Default +5.6 deg for this record.")
    corr_scale = st.checkbox("Scale the correction with RPM (fixed L/R time delay)", value=True,
                             help="A fixed time delay gives an angle proportional to groove speed: "
                                  "sin(correction) scales with RPM / 33.33. Untick if the correction is a real "
                                  "angle that does not depend on speed.")
    angle_corr = (float(np.degrees(np.arcsin(min(1.0, np.sin(np.radians(corr_ref)) * rpm / REF_RPM))))
                  if corr_scale else corr_ref)
    st.caption(f"Correction used at {rpm:.2f} rpm: **{angle_corr:+.2f} deg**")
    r_null = st.number_input("Radius of interest / expected null (mm)", value=DEF_R_NULL, step=0.1,
                             help="The angle trend is evaluated at this radius (outer null 120.9 mm).")
    comp_rev = st.checkbox("Compensate once-per-revolution variation (off-centre record)", value=True,
                           help="Fits mean + a once-per-revolution sinus to each burst, so an uncentred record "
                                "does not bias the burst value when a burst is not a whole number of turns.")

    with st.expander("Detection / DSP settings"):
        thr = st.slider("Peak threshold (fraction of max envelope)", 0.05, 0.9, DEF_PEAK_THRESHOLD_FRAC, 0.05)
        min_dist = st.number_input("Min pulse spacing (samples)", value=DEF_MIN_PEAK_DISTANCE, min_value=1, step=1)
        half_win = st.number_input("Half window (samples)", value=DEF_HALF_WINDOW, min_value=8, step=1)
        up = st.number_input("Upsample factor", value=DEF_UPSAMPLE, min_value=1, step=1)
        gap = st.number_input("Burst gap (samples)", value=DEF_BURST_GAP, min_value=1, step=100)
        mad_mult = st.number_input("Outlier MAD multiplier", value=DEF_MAD_MULT, min_value=1.0, step=0.5)

    run = st.button("Analyze", type="primary", disabled=uploaded is None)

if uploaded is None:
    st.info("Upload a stereo WAV of the TOSH-9001R pulse track in the sidebar, then press Analyze.")
    st.stop()

if run:
    try:
        raw = uploaded.getvalue()
        sr, L, R = load_audio_bytes(raw)
        del raw

        with st.spinner("Detecting pulses and measuring L/R offsets..."):
            peaks = detect_pulses(L, R, thr, int(min_dist))
            if len(peaks) < 3:
                st.error("Too few pulses detected -- lower the peak threshold.")
                st.stop()
            peaks, dt_us = measure_offsets(L, R, peaks, sr, int(half_win), int(up))
            if len(peaks) < 3:
                st.error("Too few valid pulses after windowing.")
                st.stop()
            # Bursts are assigned BEFORE the outlier rejection, so that rejected pulses cannot split a burst.
            # The gap is at least 4 pulse spacings (matters at 33.33 rpm).
            peaks_all = peaks
            gap_eff = max(int(gap), int(4 * np.median(np.diff(peaks_all))))
            bid_all = burst_ids(peaks_all, gap_eff)
            peaks, dt_us = reject_outliers(peaks_all, dt_us, mad_mult)
            keep = np.isin(peaks_all, peaks)
            n_rejected = int(len(peaks_all) - len(peaks))
            _, bid = np.unique(bid_all[keep], return_inverse=True)
            bursts = [(peaks[bid == b], dt_us[bid == b]) for b in range(bid.max() + 1)]
            # radius runs from the first to the last detected pulse (not the first/last kept one)
            radius_mm, vel, offset_um = compute_track_offsets_um(
                peaks, dt_us, sr, r_start, r_end, rpm, t_span=(peaks_all[0] / sr, peaks_all[-1] / sr))
            trend = compute_burst_trend(bursts, radius_mm, offset_um, sr)

            # ---- angle from L/R timing, per pulse and per burst ----
            vel_p = groove_velocity_mps(radius_mm, rpm)
            lead_us = dt_us - static_off                        # R-L timing, positive = R leads
            pulse_deg = angle_from_lead(lead_us, vel_p, w_um) + angle_corr   # + constant corrective offset
            ids = bid
            f_rev = rpm / 60.0
            rad_c, ang_c, ang_plain, rev_amp, ecc_list, burst_rows_ang = [], [], [], [], [], []
            for b in range(ids.max() + 1 if len(ids) else 0):
                mk = ids == b
                if mk.sum() < 3:
                    rad_c.append(np.nan); ang_c.append(np.nan); ang_plain.append(np.nan)
                    rev_amp.append(np.nan); ecc_list.append(None)
                    continue
                t_b = peaks[mk] / sr
                fit = rev_fit_mean(t_b, pulse_deg[mk], f_rev)
                rad_c.append(float(np.mean(radius_mm[mk])))
                ang_c.append(fit["comp"] if comp_rev else fit["plain"])
                ang_plain.append(fit["plain"])
                rev_amp.append(fit["amp"])
                ecc_list.append(eccentricity_fit(t_b, f_rev, float(np.mean(radius_mm[mk]))))
            atrend = angle_trend(rad_c, ang_c, r_null)
            ang = dict(pulse_deg=pulse_deg, rad_c=np.array(rad_c), ang_c=np.array(ang_c), trend=atrend,
                       r_null=r_null, w_um=w_um, compensated=comp_rev, ecc=ecc_list, corr=angle_corr)

        # ---- Result page header ----
        st.divider()
        st.subheader("Results")
        h1, h2 = st.columns(2)
        h1.markdown(f"**Script:** {SCRIPT_NAME}  \n**Revision:** {SCRIPT_REV}")
        h2.markdown(f"**File:** {uploaded.name}  \n**Description:** {description}")

        m = st.columns(5)
        m[0].metric("Sample rate", f"{sr} Hz")
        m[1].metric("Pulses analyzed", f"{len(dt_us)}")
        m[2].metric("Median R-L timing", f"{np.median(dt_us):+.3f} us")
        m[3].metric("Median offset", f"{np.median(offset_um):+.3f} um")
        m[4].metric("Std dev dt", f"{np.std(dt_us):.3f} us")
        st.caption("R leads L (R arrives earlier)" if np.median(dt_us) > 0
                   else "R lags L (R arrives later)")

        if gap_eff != int(gap):
            st.caption(f"Burst gap raised from {int(gap)} to {gap_eff} samples (4 x the pulse spacing) "
                       "so that a rejected pulse does not split a burst.")
        st.caption(f"{n_rejected} of {len(peaks_all)} pulses rejected as outliers "
                   f"(MAD multiplier {mad_mult:g}).")
        if len(bursts) != 4:
            st.warning(f"{len(bursts)} bursts found, 4 expected. Check the peak threshold and the burst gap.")

        # ---- angle summary ----
        a = st.columns(4)
        tr = ang["trend"]
        a[0].metric(f"Angle at {r_null:.1f} mm (trend)",
                    f"{tr['value']:+.2f} deg" if np.isfinite(tr["value"]) else "n/a",
                    f"\u00b1 {tr['se']:.2f}" if np.isfinite(tr["se"]) else None, delta_color="off")
        a[1].metric("Angle trend", f"{tr['slope']:+.3f} deg/mm" if np.isfinite(tr["slope"]) else "n/a")
        ecc_ok = [e["ecc_um"] for e in ecc_list if e is not None]
        a[2].metric("Apparent eccentricity", f"{np.median(ecc_ok):.0f} um" if ecc_ok else "n/a")
        a[3].metric("Contact width w", f"{w_um:.1f} um")
        st.caption("Angle convention: positive = R leads L (R arrives earlier). Timing is R minus L as in the "
                   "other apps (positive = R leads), so positive timing gives positive angle. "
                   f"A constant correction of {angle_corr:+.2f} deg is added to the angle. "
                   "The angle scale follows the contact width w.")

        # ---- Burst table ----
        rows, idx = [], 0
        for i, (pk, dt) in enumerate(bursts, start=1):
            n = len(dt)
            if n == 0:
                continue
            seg_r, seg_um = radius_mm[idx:idx + n], offset_um[idx:idx + n]
            idx += n
            rows.append({
                "Burst": i, "n": n, "Radius (mm)": round(float(np.mean(seg_r)), 2),
                "dt mean (us)": round(float(np.mean(dt)), 3),
                "dt median (us)": round(float(np.median(dt)), 3),
                "dt std (us)": round(float(np.std(dt)), 3),
                "offset mean (um)": round(float(np.mean(seg_um)), 3),
                "offset std (um)": round(float(np.std(seg_um)), 3),
                **({"angle (deg)": round(float(ang["ang_c"][len(rows)]), 3),
                    "angle plain mean (deg)": round(float(ang_plain[len(rows)]), 3),
                    "1/rev amp (deg)": (round(float(rev_amp[len(rows)]), 3)
                                        if np.isfinite(rev_amp[len(rows)]) else None),
                    "ecc (um)": (round(float(ecc_list[len(rows)]["ecc_um"]), 0)
                                 if ecc_list[len(rows)] is not None else None)}
                   if len(rows) < len(ang["ang_c"]) else {}),
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

        if len(trend["t_mean"]) >= 2:
            st.write(f"Trend across burst averages: dt vs time **{trend['dt_fit'][0]:+.4f} us/s**, "
                     f"offset vs radius **{trend['offset_fit'][0]:+.4f} um/mm**")

        # ---- Figure ----
        title = (f"TOSH-9001R Pulse Zenith/HTA Timing Analysis  |  {SCRIPT_NAME}  {SCRIPT_REV}\n"
                 f"{description}\n{uploaded.name}")
        fig = make_figure(L, R, sr, peaks, dt_us, bursts, radius_mm, offset_um, trend,
                          int(half_win), int(up), r_start, r_end, rpm, title, ang)
        st.pyplot(fig)

        with st.expander("Guide: the eccentricity plot (bottom panel)", expanded=False):
            st.markdown(ECC_GUIDE)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
        st.download_button("Download figure (PNG)", buf.getvalue(),
                           file_name=f"{Path(uploaded.name).stem}_zenith_hta_timing.png",
                           mime="image/png")

        csv = "pulse_sample,radius_mm,dt_us,offset_um,angle_deg\n" + "\n".join(
            f"{p},{r:.4f},{d:.4f},{o:.4f},{g:.4f}"
            for p, r, d, o, g in zip(peaks, radius_mm, dt_us, offset_um, pulse_deg))
        st.download_button("Download per-pulse data (CSV)", csv, file_name="pulse_offsets.csv",
                           mime="text/csv")

        plt.close("all")
        del L, R, fig, buf
        gc.collect()

    except Exception as e:
        st.error(f"Analysis failed: {e}")
else:
    st.info("Press **Analyze** in the sidebar.")
