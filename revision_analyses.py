# -*- coding: utf-8 -*-
"""
Revision analyses for the postoperative catheter / CAB study (MIMIC-IV v3.1).

Runs automatically at the end of catheter_cab_analysis.py, or on its own from the cache written by that
script, so that a failure here does not require re-reading the whole database:

    python revision_analyses.py --root <path-to-MIMIC-IV> --cache results/rev_cache.pkl

Analyses, grouped by question (comments addressed in brackets: R1/R2/R3 = Reviewer 1/2/3; Editor = Academic Editor)
  A  Follow-up and catheter exposure
     A1 rule for removal in the ICU, follow-up of catheters <=48 h            [R1, R2]   Table S4 note
     A2 CAB with ICU discharge as a competing event                           [R1, R2]   Table S4
     A3 prolonged catheterisation in patients with known status at 48 h       [R1]       Table S14
     A4 time to removal in the ICU, ICU discharge and death competing         [R3]       Table S16
  B  Catheter identification and cohort definition
     B1 catheter documentation by period/service; insertion-time validation   [R1, R3]   Table S11
     B2 Foley urine output without a Foley procedure event                    [R3]       Table S17
     B3 results by postoperative verification criterion                       [R3]       Table S17
     B4-B7 catheter episodes defined from charted Foley urine output          [R1, R3]   Table S19
  C  Culture sampling (detection bias)
     C1 urine cultures per 1000 days at risk, Poisson rate ratios             [R1, R2]   Table S12
     C2 cultures by insertion type; Cox model in cultured patients            [R3]       Table S15
     C3 organisms at the first CAB                                            [R2]       Table S3
     C4 culture timing, culture testing by catheter duration and patient group [Editor]  Table S20
  D  Confounding and model specification
     D1 time-varying antibiotics; four-component SOFA                         [R1, R2]   Table S6
     D2 first-day SOFA, MIMIC Code Repository definition                      [R3]       Table S18
     D3 unadjusted estimates                                                  [R2]       Table S13
     D4 Table 1 p values for merged categories                                [R1]       Table 1
  E  Nursing care processes
     E1 mobilisation landmark with ICU discharge as a competing event         [R1, R3]   Table S7
     E2 re-catheterisation with ICU discharge and death as competing events   [R1]       Table S8
     E3 complete vs incomplete re-catheterisation follow-up; IPCW             [Editor]   Table S21
  F  Figures
     F1 revised Figure 2 (Aalen-Johansen curves; first 48 h marked)           [Editor, R1, R3] Figure 2
  G  Second-round additions
     G1 mobilisation with commode transfers excluded                          [R3]       Table S7
     G2 culture rates with all follow-up days as the denominator              [R3]       Table S12
Every block runs inside its own try/except; a failing block prints its error and the rest continue.
Counts below 10 are suppressed. Output: results/revision_summary.txt and results/revision_tables.xlsx
"""
import argparse
import pickle
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
LOG, SHEETS = [], {}
FOLEY_OUT = 226559
UO_ITEMS = [226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227489]
UO_IRRIG_IN = 227488
FIO2_CHART = 223835
GCS = [220739, 223900, 223901]
MAP = [220052, 220181, 225312]
LAB = {"plt": 51265, "bili": 50885, "crea": 50912, "pao2": 50821, "fio2": 50816}
NOREPI, EPI, DOPA, DOBU = 221906, 221289, 221662, 221653


def out(s=""):
    print(s, flush=True)
    LOG.append(str(s))


def sup(n):
    n = int(n)
    return "<10" if 0 < n < 10 else str(n)


def npct(k, n):
    return f"{sup(k)} ({100 * k / n:.1f})" if n else "-"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def med_iqr(x):
    x = pd.Series(x).dropna()
    return f"{x.median():.1f} ({x.quantile(.25):.1f}–{x.quantile(.75):.1f})" if len(x) else "-"


def poisson_ci(k, t):
    lo = stats.chi2.ppf(.025, 2 * k) / 2 if k else 0.0
    hi = stats.chi2.ppf(.975, 2 * (k + 1)) / 2
    return 1000 * k / t, 1000 * lo / t, 1000 * hi / t


def rate_str(k, t):
    r, lo, hi = poisson_ci(k, t)
    return f"{r:.2f} ({lo:.2f}–{hi:.2f})"


def find(root, name):
    hits = list(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def block(title):
    def deco(fn):
        def run(*a, **k):
            out("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
            try:
                return fn(*a, **k)
            except Exception:
                out("  !! BLOCK FAILED:\n" + traceback.format_exc())
        return run
    return deco


def aj_at(times, events, cause, days=(3, 5, 7, 10, 14)):
    from lifelines import AalenJohansenFitter
    ajf = AalenJohansenFitter(calculate_variance=True, seed=1).fit(pd.Series(times), pd.Series(events),
                                                                     event_of_interest=cause)
    cd = ajf.cumulative_density_
    ci = getattr(ajf, "confidence_interval_cumulative_density_", None)
    res = {}
    for d_ in days:
        v = cd.loc[:d_].iloc[-1, 0]
        s = f"{100 * v:.2f}"
        if ci is not None:
            c = ci.ffill().loc[:d_].iloc[-1]
            if c.notna().all():
                s += f" ({100 * c.min():.2f}–{100 * c.max():.2f})"
        res[d_] = s
    return res


def scan(path, usecols, keep, chunksize=5_000_000, label=""):
    parts, t0 = [], time.time()
    for i, ch in enumerate(pd.read_csv(path, usecols=usecols, chunksize=chunksize), 1):
        ch = keep(ch)
        if len(ch):
            parts.append(ch)
        print(f"   {label} part {i} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)


def cox_table(df, tcol, ecol, covs, label):
    from lifelines import CoxPHFitter
    m = df[[tcol, ecol] + covs].dropna().copy()
    m = m[m[tcol] > 0]
    covs = [c for c in covs if m[c].nunique() > 1]
    f = CoxPHFitter().fit(m[[tcol, ecol] + covs], tcol, ecol)
    s = f.summary
    rows = [{"Model": label, "Variable": c,
             "HR (95% CI)": f"{s.loc[c, 'exp(coef)']:.2f} ({s.loc[c, 'exp(coef) lower 95%']:.2f}–{s.loc[c, 'exp(coef) upper 95%']:.2f})",
             "p": fmt_p(s.loc[c, 'p'])} for c in covs]
    out(f"  {label}: n={sup(len(m))}, events={sup(m[ecol].sum())}, C={f.concordance_index_:.3f}")
    return rows


def reduced_covs(df):
    df = df.copy()
    df["neuro_trauma"] = ((df.get("Neurosurgery", 0) == 1) | (df.get("Trauma_surgery", 0) == 1)).astype(int)
    return df, ["age10", "female", "periop", "sofa", "neuro_trauma"]



# ======================================================================
@block("A1. RULE FOR 'REMOVED IN THE ICU' AND END OF FOLLOW-UP FOR CATHETERS <=48 h")
def r_removal_rule(mp):
    out("  Rule: removed in the ICU = documented catheter end time >1 h before ICU discharge and patient alive "
        "at that time (died_cath = death at or before catheter end).")
    n = len(mp)
    out(f"  Removed in ICU: {npct(mp.removed_icu.sum(), n)}; in place at ICU discharge: "
        f"{npct(((~mp.removed_icu) & (~mp.died_cath)).sum(), n)}; in place at death: {npct(mp.died_cath.sum(), n)}")
    s = mp[mp.dur_d <= 2]
    out(f"  Documented duration <=48 h (n={sup(len(s))}): removed in ICU {npct(s.removed_icu.sum(), len(s))}; "
        f"in place at ICU discharge {npct(((~s.removed_icu) & (~s.died_cath)).sum(), len(s))}; "
        f"in place at death {npct(s.died_cath.sum(), len(s))}")
    l_ = mp[mp.dur_d > 2]
    out(f"  Documented duration >48 h (n={sup(len(l_))}): removed in ICU {npct(l_.removed_icu.sum(), len(l_))}; "
        f"in place at ICU discharge {npct(((~l_.removed_icu) & (~l_.died_cath)).sum(), len(l_))}")
    # HICPAC 24 h
    r24 = mp.dur_d <= 1
    rem24 = mp.removed_icu & r24
    out(f"  Removed in the ICU within 24 h: {npct(rem24.sum(), n)}; documented duration <=24 h (any end): {npct(r24.sum(), n)}")
    ex24 = np.clip(mp.dur_d - 1, 0, None).sum()
    ex48 = np.clip(mp.dur_d - 2, 0, None).sum()
    out(f"  Catheter-days beyond 24 h: {ex24:.0f} / {mp.dur_d.sum():.0f} ({100 * ex24 / mp.dur_d.sum():.1f}%); "
        f"beyond 48 h: {ex48:.0f} ({100 * ex48 / mp.dur_d.sum():.1f}%)")
    rm_ = mp[mp.removed_icu]
    e2 = np.clip(rm_.dur_d - 2, 0, None).sum()
    out(f"  Catheters removed in the ICU only (n={sup(len(rm_))}): catheter-days beyond 48 h {e2:.0f} / "
        f"{rm_.dur_d.sum():.0f} ({100 * e2 / rm_.dur_d.sum():.1f}%); removed <=48 h {npct((rm_.dur_d <= 2).sum(), len(rm_))}; "
        f"removed <=24 h {npct((rm_.dur_d <= 1).sum(), len(rm_))}")
    SHEETS["R1_removal_rule"] = pd.DataFrame([
        {"Item": "Removed in ICU", "Value": npct(mp.removed_icu.sum(), n)},
        {"Item": "<=48 h: removed in ICU", "Value": npct(s.removed_icu.sum(), len(s))},
        {"Item": "<=48 h: in place at ICU discharge", "Value": npct(((~s.removed_icu) & (~s.died_cath)).sum(), len(s))},
        {"Item": "<=48 h: in place at death", "Value": npct(s.died_cath.sum(), len(s))},
        {"Item": "Removed in ICU within 24 h", "Value": npct(rem24.sum(), n)},
        {"Item": "Catheter-days beyond 24 h (%)", "Value": f"{100 * ex24 / mp.dur_d.sum():.1f}"},
        {"Item": "Removed-in-ICU subset: catheter-days beyond 48 h (%)", "Value": f"{100 * e2 / rm_.dur_d.sum():.1f}"}])


@block("B1. CATHETER DOCUMENTATION BY PERIOD AND SERVICE; VALIDATION OF INSERTION TIME (Table S11)")
def r_documentation(root, coh, ep_ids, mp):
    c = coh.copy()
    c["has_foley"] = c.stay_id.isin(ep_ids).astype(int)
    c["period3"] = c.anchor_year_group.replace({"2008 - 2010": "2008 - 2013", "2011 - 2013": "2008 - 2013",
                                                "2017 - 2019": "2017 - 2022", "2020 - 2022": "2017 - 2022"})
    out(f"  Eligible stays: {sup(len(c))}; Foley documented: {npct(c.has_foley.sum(), len(c))}")
    rows = []
    for lab, col in [("Calendar period", "period3"), ("Surgical service", "curr_service")]:
        for k, g in c.groupby(col):
            rows.append({"Group": lab, "Level": k, "Eligible stays": sup(len(g)),
                         "Foley documented, n (%)": npct(g.has_foley.sum(), len(g))})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["S11a_documentation"] = t
    # insertion-time validation: first Foley urine output vs documented insertion
    oe = pd.read_csv(find(root, "outputevents.csv.gz"), usecols=["stay_id", "charttime", "itemid"],
                     parse_dates=["charttime"])
    oe = oe[(oe.itemid == FOLEY_OUT) & oe.stay_id.isin(mp.stay_id)]
    first = oe.groupby("stay_id").charttime.min()
    v = mp[["stay_id", "cath_start", "intime", "periop"]].copy()
    v["first_out"] = v.stay_id.map(first)
    v = v[v.first_out.notna()]
    v["diff_h"] = (v.cath_start - v.first_out).dt.total_seconds() / 3600   # >0: output charted BEFORE insertion
    rows = []
    for lab, g in [("Perioperative", v[v.periop == 1]), ("Inserted later in ICU", v[v.periop == 0])]:
        early = (g.diff_h > 1).sum()
        rows.append({"Catheters": lab, "With Foley output charted": sup(len(g)),
                     "Output >1 h before documented insertion, n (%)": npct(early, len(g)),
                     "Hours documented insertion after first output, median (IQR) [if >1 h]": med_iqr(g.diff_h[g.diff_h > 1]),
                     "Documented insertion relative to ICU admission, h, median (IQR)":
                         med_iqr((g.cath_start - g.intime).dt.total_seconds() / 3600)})
    t2 = pd.DataFrame(rows)
    out(t2.to_string(index=False))
    SHEETS["S11b_insertion_validation"] = t2


@block("A2. CAB WITH ICU DISCHARGE AS A COMPETING EVENT (Table S4 addition)")
def r_cab_discharge(mp, full):
    for lab, p in [("Verified postoperative", mp), ("Full surgical-service", full)]:
        ev = p.ev_cab.values.copy()
        ev[ev == 0] = 4   # 0 = catheter in place at ICU discharge -> competing event 4
        a1 = aj_at(p.time_cab.values, ev, 1)
        a4 = aj_at(p.time_cab.values, ev, 4)
        a2 = aj_at(p.time_cab.values, ev, 2)
        rows = [{"Day": k, "CAB %": a1[k], "Discharged with catheter %": a4[k], "Removed in ICU %": a2[k]} for k in a1]
        t = pd.DataFrame(rows)
        out(f"  {lab} (n={sup(len(p))}); competing: removal, death, ICU discharge with catheter")
        out(t.to_string(index=False))
        SHEETS[f"S4_AJ_discharge_{lab.split()[0]}"] = t
    out("  Note: cause-specific hazard ratios are unchanged by labelling discharge as a competing event, because "
        "cause-specific models treat all competing events as censoring.")


@block("A3. PROLONGED CATHETERISATION - PATIENTS WITH KNOWN STATUS AT 48 h (Table S14)")
def r_prolonged_known(mp, cv4):
    import statsmodels.api as sm
    known = (mp.dur_d > 2) | mp.removed_icu | mp.died_cath
    k = mp[known].copy()
    out(f"  Known status at 48 h: {npct(len(k), len(mp))}; unknown (left ICU with catheter before 48 h): "
        f"{sup((~known).sum())}")
    ml = k[["prolonged"] + cv4].dropna()
    lg = sm.Logit(ml.prolonged, sm.add_constant(ml[cv4])).fit(disp=0)
    ci = np.exp(lg.conf_int())
    t = pd.DataFrame({"Variable": cv4, "OR": np.exp(lg.params[cv4]).round(2).values,
                      "lo": ci.loc[cv4, 0].round(2).values, "hi": ci.loc[cv4, 1].round(2).values,
                      "p": [fmt_p(v) for v in lg.pvalues[cv4]]})
    out(f"  Logistic (n={sup(len(ml))}, events={sup(ml.prolonged.sum())}, McFadden={lg.prsquared:.3f})")
    out(t.to_string(index=False))
    SHEETS["S14_prolonged_known"] = t


@block("E1. MOBILISATION LANDMARK WITH ICU DISCHARGE AS A COMPETING EVENT (Table S7 addition)")
def r_landmark_competing(mp, base, sdum):
    from lifelines import CoxPHFitter
    L = mp[mp.cath_stop > mp.cath_start + pd.Timedelta("24h")].copy()
    L["mob24"] = (L.oob_t.notna() & (L.oob_t <= L.cath_start + pd.Timedelta("24h"))).astype(int)
    end = L[["cath_stop"]].assign(c72=L.cath_start + pd.Timedelta("72h")).min(axis=1)
    L["t_h"] = (end - (L.cath_start + pd.Timedelta("24h"))).dt.total_seconds() / 3600
    L["ev"] = np.select([L.removed_icu & (L.cath_stop <= L.cath_start + pd.Timedelta("72h")),
                         (~L.removed_icu) & (L.cath_stop <= L.cath_start + pd.Timedelta("72h"))], [1, 2], 0)
    out(f"  Landmark n={sup(len(L))}: removed by 72 h {npct((L.ev == 1).sum(), len(L))}; "
        f"discharged/died with catheter by 72 h {npct((L.ev == 2).sum(), len(L))}; catheter in place at 72 h {npct((L.ev == 0).sum(), len(L))}")
    rows = []
    for g, lab in [(1, "Mobilised by 24 h"), (0, "Not mobilised by 24 h")]:
        s = L[L.mob24 == g]
        a = aj_at(s.t_h.values, s.ev.values, 1, days=(48,))
        b = aj_at(s.t_h.values, s.ev.values, 2, days=(48,))
        rows.append({"Group": lab, "n": sup(len(s)), "CIF removal by 72 h, %": a[48], "CIF discharge/death with catheter by 72 h, %": b[48]})
    cov = ["mob24"] + base + sdum
    m = L[["t_h", "ev"] + cov].dropna()
    m = m[m.t_h > 0]
    m["E"] = (m.ev == 1).astype(int)
    cov = [c for c in cov if m[c].nunique() > 1]
    f = CoxPHFitter().fit(m[["t_h", "E"] + cov], "t_h", "E")
    s_ = f.summary.loc["mob24"]
    res = f"{s_['exp(coef)']:.2f} ({s_['exp(coef) lower 95%']:.2f}–{s_['exp(coef) upper 95%']:.2f}), p={fmt_p(s_['p'])}"
    out(f"  Cause-specific Cox for removal 24-72 h (discharge/death censored), mobilised by 24 h: HR {res}")
    rows.append({"Group": "Cause-specific HR (mobilised vs not)", "n": sup(len(m)), "CIF removal by 72 h, %": res,
                 "CIF discharge/death with catheter by 72 h, %": ""})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["S7_landmark_competing"] = t


@block("E2. RE-CATHETERISATION WITH ICU DISCHARGE/DEATH AS COMPETING EVENTS (Table S8 addition)")
def r_recath_competing(rm):
    r = rm.copy()
    # event: 1 recath within 48 h; 2 ICU discharge or death before 48 h without recath; 0 in ICU at 48 h
    left = (r.recath == 0) & (r.fu_h < 48 - 1e-6)
    r["ev"] = np.where(r.recath == 1, 1, np.where(left, 2, 0))
    rows = []
    for g, lab in [(1, "Removal <=48 h"), (0, "Removal >48 h")]:
        s = r[(r.early_rm == g) & (r.fu_h > 0)]
        a = aj_at(s.fu_h.values, s.ev.values, 1, days=(24, 48))
        b = aj_at(s.fu_h.values, s.ev.values, 2, days=(48,))
        rows.append({"Group": lab, "n": sup(len(s)), "Recath 24 h, %": a[24], "Recath 48 h, %": a[48],
                     "Left ICU/died by 48 h, %": b[48]})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    out(f"  Complete 48-h follow-up: {npct(r.complete48.sum(), len(r))}")
    SHEETS["S8_recath_competing"] = t


@block("C4. URINE CULTURE TESTING PATTERNS: TIMING, CATHETER DURATION AND PATIENT GROUP (Table S20)")
def t_culture_patterns(mp, allspec):
    m = mp.copy()
    m["fu_d"] = (m.fu_end - m.cath_start).dt.total_seconds() / 86400
    s = m[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(allspec, on="subject_id")
    s = s[(s.t >= s.cath_start) & (s.t <= s.fu_end)].drop_duplicates(["stay_id", "micro_specimen_id"]).copy()
    s["day"] = (s.t - s.cath_start).dt.total_seconds() / 86400
    m["n_cult"] = m.stay_id.map(s.groupby("stay_id").size()).fillna(0).astype(int)
    m["n_win"] = m.stay_id.map(s[s.day > 2].groupby("stay_id").size()).fillna(0).astype(int)
    first = s.groupby("stay_id").day.min()
    out(f"  Patients with >=1 urine culture during follow-up: {npct(int((m.n_cult > 0).sum()), len(m))}; "
        f"cultures: {sup(len(s))}; cultures per tested patient, median (IQR): {med_iqr(m.n_cult[m.n_cult > 0])}")
    out(f"  First culture, days after insertion, median (IQR): {med_iqr(first)}; first culture within 48 h: "
        f"{npct(int((first <= 2).sum()), len(first))}")
    out(f"  Patients with >=1 culture more than 48 h after insertion (the CAB window): {npct(int((m.n_win > 0).sum()), len(m))}")
    rows = []
    for a, b, lab in [(0, 2, "Day 0-2 (CAB not possible)"), (2, 4, "Day >2-4"), (4, 7, "Day >4-7"), (7, np.inf, "Day >7")]:
        days = float((np.clip(m.fu_d, a, b) - a).clip(lower=0).sum())
        k = int(((s.day >= a) & (s.day < b)).sum())
        rows.append({"Catheter-time interval": lab, "Cultures": sup(k), "Days at risk": f"{days:.0f}",
                     "Cultures per 1000 days at risk (95% CI)": rate_str(k, days)})
    t1 = pd.DataFrame(rows)
    out("  Cultures by interval of catheter time (all patients; follow-up to removal + 24 h, ICU discharge or death):")
    out(t1.to_string(index=False))
    m["dcat"] = pd.cut(m.dur_d, [-1, 2, 4, 7, np.inf], labels=["<=2 days", ">2-4 days", ">4-7 days", ">7 days"])
    m["nt"] = ((m.get("Neurosurgery", 0) == 1) | (m.get("Trauma_surgery", 0) == 1)).astype(int)
    groups = [("Total", m)]
    groups += [(f"Catheter {c}", m[m.dcat == c]) for c in ["<=2 days", ">2-4 days", ">4-7 days", ">7 days"]]
    groups += [("Female", m[m.female == 1]), ("Male", m[m.female == 0])]
    groups += [(f"Service: {v}", m[m.svc == v]) for v in ["General surgery", "Cardiac surgery", "Neurosurgery", "Trauma surgery", "Other surgery"]]
    groups += [("Neurosurgery or trauma surgery", m[m.nt == 1]), ("Other services", m[m.nt == 0])]
    rows = []
    for lab, g in groups:
        nw = int((g.n_win > 0).sum()); ev = int((g.ev_cab == 1).sum())
        fd = first[first.index.isin(g.stay_id)]
        days = float(g.fu_d.sum()); k = int(g.n_cult.sum())
        rows.append({"Group": lab, "Patients": sup(len(g)),
                     ">=1 culture, n (%)": npct(int((g.n_cult > 0).sum()), len(g)),
                     ">=1 culture >48 h after insertion, n (%)": npct(nw, len(g)),
                     "Cultures per 1000 follow-up days (95% CI)": rate_str(k, days),
                     "First culture, day, median (IQR)": med_iqr(fd) if len(fd) >= 10 else "Not reported",
                     "CAB, n": sup(ev),
                     "CAB among patients cultured >48 h, %": (f"{100 * ev / nw:.1f}" if ev >= 10 and nw else "Not reported")})
    t2 = pd.DataFrame(rows)
    out(t2.to_string(index=False))
    SHEETS["S20_culture_timing"] = t1
    SHEETS["S20_culture_groups"] = t2


@block("D1. ANTIBIOTICS (time-varying) AND FOUR-COMPONENT SOFA (Table S6 addition)")
def r_antibiotics_sofa(root, mp, covs):
    from lifelines import CoxPHFitter, CoxTimeVaryingFitter
    di = pd.read_csv(find(root, "d_items.csv.gz"))
    abx_ids = set(di[(di.linksto == "inputevents") & (di.category.fillna("").str.contains("Antibiotic", case=False))].itemid)
    out(f"  Antibiotic itemids (d_items category 'Antibiotics', inputevents): {len(abx_ids)}")
    ie = pd.read_csv(find(root, "inputevents.csv.gz"), usecols=["stay_id", "starttime", "itemid"], parse_dates=["starttime"])
    ie = ie[ie.itemid.isin(abx_ids) & ie.stay_id.isin(mp.stay_id)]
    x = ie.merge(mp[["stay_id", "cath_start", "fu_end"]], on="stay_id")
    x = x[(x.starttime >= x.cath_start) & (x.starttime <= x.fu_end)]
    first = x.groupby("stay_id").starttime.min()
    m = mp.copy()
    m["abx_t"] = (m.stay_id.map(first) - m.cath_start).dt.total_seconds() / 86400
    m["abx48"] = (m.abx_t <= 2).fillna(False).astype(int)
    out(f"  Any IV antibiotic during follow-up: {npct(m.abx_t.notna().sum(), len(m))}; within 48 h of insertion: "
        f"{npct(m.abx48.sum(), len(m))}; among CAB, antibiotic before CAB: "
        f"{npct(((m.ev_cab == 1) & (m.abx_t < m.time_cab)).sum(), (m.ev_cab == 1).sum())}")
    keep = ["female", "Neurosurgery", "Trauma_surgery", "periop", "age10", "braden_high", "sofa"]
    rows = []
    # time-varying antibiotic exposure
    cv = [c for c in covs]
    base = m[["stay_id", "time_cab", "ev_cab", "abx_t"] + cv].dropna(subset=cv + ["time_cab"])
    recs = []
    for r in base.itertuples(index=False):
        T, E = r.time_cab, int(r.ev_cab == 1)
        cvals = [getattr(r, c) for c in cv]
        if pd.notna(r.abx_t) and 0 < r.abx_t < T:
            recs.append([r.stay_id, 0, r.abx_t, 0, 0] + cvals)
            recs.append([r.stay_id, r.abx_t, T, 1, E] + cvals)
        else:
            recs.append([r.stay_id, 0, T, int(pd.notna(r.abx_t) and r.abx_t <= 0), E] + cvals)
    tv = pd.DataFrame(recs, columns=["id", "start", "stop", "abx", "E"] + cv)
    tv = tv[tv.stop > tv.start]
    ctv = CoxTimeVaryingFitter(penalizer=0.0).fit(tv, id_col="id", start_col="start", stop_col="stop", event_col="E")
    s = ctv.summary
    for c in ["abx"] + keep:
        if c in s.index:
            rows.append({"Model": "Time-varying antibiotic", "Variable": c,
                         "HR (95% CI)": f"{s.loc[c, 'exp(coef)']:.2f} ({s.loc[c, 'exp(coef) lower 95%']:.2f}–{s.loc[c, 'exp(coef) upper 95%']:.2f})",
                         "p": fmt_p(s.loc[c, 'p'])})
    # baseline antibiotic within 48 h
    mc = m[["time_cab", "ev_cab", "abx48"] + cv].dropna()
    mc["E"] = (mc.ev_cab == 1).astype(int)
    f = CoxPHFitter().fit(mc[["time_cab", "E", "abx48"] + cv], "time_cab", "E")
    s = f.summary
    for c in ["abx48"] + keep:
        if c in s.index:
            rows.append({"Model": "Antibiotic within 48 h (baseline)", "Variable": c,
                         "HR (95% CI)": f"{s.loc[c, 'exp(coef)']:.2f} ({s.loc[c, 'exp(coef) lower 95%']:.2f}–{s.loc[c, 'exp(coef) upper 95%']:.2f})",
                         "p": fmt_p(s.loc[c, 'p'])})
    # four-component SOFA
    if "sofa4" in m.columns:
        cv4 = [c if c != "sofa" else "sofa4" for c in cv]
        mc = m[["time_cab", "ev_cab"] + cv4].dropna()
        mc["E"] = (mc.ev_cab == 1).astype(int)
        f = CoxPHFitter().fit(mc[["time_cab", "E"] + cv4], "time_cab", "E")
        s = f.summary
        for c in [k_ if k_ != "sofa" else "sofa4" for k_ in keep]:
            if c in s.index:
                rows.append({"Model": "Four-component SOFA", "Variable": c,
                             "HR (95% CI)": f"{s.loc[c, 'exp(coef)']:.2f} ({s.loc[c, 'exp(coef) lower 95%']:.2f}–{s.loc[c, 'exp(coef) upper 95%']:.2f})",
                             "p": fmt_p(s.loc[c, 'p'])})
        out(f"  Four-component SOFA median (IQR): {med_iqr(m.sofa4)}; full modified SOFA: {med_iqr(m.sofa)}")
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["S6_abx_sofa4"] = t


@block("C1. URINE CULTURE SAMPLING PER 1000 CATHETER-DAYS (Table S12)")
def r_culture_intensity(mp, allspec, sdum):
    import statsmodels.api as sm
    x = mp[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(allspec, on="subject_id")
    x = x[(x.t >= x.cath_start) & (x.t <= x.fu_end)]
    n = x.groupby("stay_id").micro_specimen_id.nunique()
    m = mp.copy()
    m["n_cult"] = m.stay_id.map(n).fillna(0)
    m["days"] = m.time_cab.clip(lower=1 / 24)   # follow-up days at risk incl. 24 h post-removal window
    rows = []
    groups = [("Total", m)] + [(f"Sex: {'female' if v else 'male'}", m[m.female == v]) for v in (1, 0)] + \
             [(f"Service: {s}", m[m.svc == s]) for s in ["General surgery", "Cardiac surgery", "Neurosurgery", "Trauma surgery", "Other surgery"]] + \
             [(f"Braden <=12: {v}", m[m.braden_high == v]) for v in (1, 0)] + \
             [(f"Period: {v}", m[m.anchor_year_group == v]) for v in sorted(m.anchor_year_group.dropna().unique())]
    for lab, g in groups:
        k = int(g.n_cult.sum())
        rows.append({"Group": lab, "Patients": sup(len(g)), "Cultures": sup(k), "Days": f"{g.days.sum():.0f}",
                     "Cultures per 1000 days (95% CI)": rate_str(k, g.days.sum()),
                     "Patients with >=1 culture, n (%)": npct((g.n_cult > 0).sum(), len(g))})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    # Poisson regression, offset log(days)
    cv = ["age10", "female", "emergency", "vent24", "braden_high", "periop", "sofa", "period_2014_2016", "period_2017_2022"] + sdum
    mm = m[["n_cult", "days"] + cv].dropna()
    glm = sm.GLM(mm.n_cult, sm.add_constant(mm[cv]), family=sm.families.Poisson(), offset=np.log(mm.days)).fit(cov_type="HC0")
    ci = np.exp(glm.conf_int())
    t2 = pd.DataFrame({"Variable": cv, "IRR": np.exp(glm.params[cv]).round(2).values,
                       "lo": ci.loc[cv, 0].round(2).values, "hi": ci.loc[cv, 1].round(2).values,
                       "p": [fmt_p(v) for v in glm.pvalues[cv]]})
    out("  Poisson regression of culture count (offset log days at risk; robust SE):")
    out(t2.to_string(index=False))
    SHEETS["S12a_culture_rates"] = t
    SHEETS["S12b_culture_poisson"] = t2


@block("C3. ORGANISMS AT FIRST CAB (Table S3 addition)")
def r_organisms(mp, cab):
    c = cab[cab.stay_id.isin(mp[mp.cab == 1].stay_id)].copy()
    first_t = c.groupby("stay_id").t.min()
    c = c[c.t == c.stay_id.map(first_t)]
    pts = c.groupby("org_name").stay_id.nunique().sort_values(ascending=False)
    tot = mp.cab.sum()
    rows, other = [], 0
    for org, k in pts.items():
        if k >= 10:
            rows.append({"Organism": org, "Patients, n (% of CAB)": npct(k, tot)})
        else:
            other += k
    rows.append({"Organism": "Other organisms (each <10 patients)", "Patients, n (% of CAB)": npct(other, tot) if other else "0"})
    out(f"  Polymicrobial first specimen: {npct((c.groupby('stay_id').org_name.nunique() > 1).sum(), tot)}")
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    out("  Note: patients with >1 organism are counted under each organism; 'Other' may double count.")
    SHEETS["S3_organisms"] = t


@block("D3. UNADJUSTED ESTIMATES (Table S13)")
def r_unadjusted(mp, covs, cv4, sdum):
    from lifelines import CoxPHFitter
    import statsmodels.api as sm
    blocks = {"Calendar period": ["period_2014_2016", "period_2017_2022"], "Surgical service": sdum}
    singles = [c for c in covs if c not in sum(blocks.values(), [])]
    rows = []
    m = mp.copy()
    m["E"] = (m.ev_cab == 1).astype(int)
    for nm, vars_ in [(c, [c]) for c in singles] + list(blocks.items()):
        vv = [v for v in vars_ if v in m.columns]
        d_ = m[["time_cab", "E"] + vv].dropna()
        vv = [v for v in vv if d_[v].nunique() > 1]
        f = CoxPHFitter().fit(d_[["time_cab", "E"] + vv], "time_cab", "E")
        for v in vv:
            s = f.summary.loc[v]
            rows.append({"Outcome": "CAB (cause-specific Cox)", "Variable": v, "n": sup(len(d_)),
                         "Unadjusted (95% CI)": f"{s['exp(coef)']:.2f} ({s['exp(coef) lower 95%']:.2f}–{s['exp(coef) upper 95%']:.2f})",
                         "p": fmt_p(s['p'])})
    singles4 = [c for c in cv4 if c not in sum(blocks.values(), [])]
    for nm, vars_ in [(c, [c]) for c in singles4] + list(blocks.items()):
        vv = [v for v in vars_ if v in m.columns]
        d_ = m[["prolonged"] + vv].dropna()
        lg = sm.Logit(d_.prolonged, sm.add_constant(d_[vv])).fit(disp=0)
        ci = np.exp(lg.conf_int())
        for v in vv:
            rows.append({"Outcome": "Catheter >48 h (logistic)", "Variable": v, "n": sup(len(d_)),
                         "Unadjusted (95% CI)": f"{np.exp(lg.params[v]):.2f} ({ci.loc[v, 0]:.2f}–{ci.loc[v, 1]:.2f})",
                         "p": fmt_p(lg.pvalues[v])})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["S13_unadjusted"] = t


@block("D4. TABLE 1 CHECKS: p VALUES FOR CATEGORICAL BLOCKS AND MERGED CATEGORIES")
def r_table1(mp):
    rows = []
    for lab, col in [("Surgical service", "svc"), ("ICU type", "icu_type"), ("Calendar period (3 groups)", "period3")]:
        m = mp.copy()
        m["period3"] = m.anchor_year_group.replace({"2008 - 2010": "2008 - 2013", "2011 - 2013": "2008 - 2013",
                                                   "2017 - 2019": "2017 - 2022", "2020 - 2022": "2017 - 2022"})
        tab = pd.crosstab(m[col], m.cab)
        chi = stats.chi2_contingency(tab)
        rows.append({"Variable": lab, "Chi-square p": fmt_p(chi[1]), "Min expected count": f"{chi[3].min():.1f}"})
        # Fisher-Freeman-Halton not in scipy for >2x2; report Monte Carlo chi-square as a check
        rng = np.random.default_rng(1)
        obs = chi[0]; y = m.cab.values; g = m[col].values; cnt = 0; B = 2000
        for _ in range(B):
            yp = rng.permutation(y)
            cnt += stats.chi2_contingency(pd.crosstab(g, yp))[0] >= obs
        rows[-1]["Permutation p (2000)"] = fmt_p((cnt + 1) / (B + 1))
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["T1_pvalues"] = t


@block("C2. URINE CULTURES BY INSERTION TYPE; COX MODEL RESTRICTED TO CULTURED PATIENTS")
def t_cultured(mp, allspec, covs):
    x = mp[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(allspec, on="subject_id")
    x = x[(x.t >= x.cath_start) & (x.t <= x.fu_end)]
    n = x.groupby("stay_id").micro_specimen_id.nunique()
    m = mp.copy()
    m["n_cult"] = m.stay_id.map(n).fillna(0)
    m["days"] = m.time_cab.clip(lower=1 / 24)
    rows = []
    for lab, g in [("Inserted perioperatively", m[m.periop == 1]), ("Inserted later in the ICU", m[m.periop == 0])]:
        k = int(g.n_cult.sum())
        rows.append({"Group": lab, "Patients": sup(len(g)), "Cultures": sup(k), "Days at risk": f"{g.days.sum():.0f}",
                     "Cultures per 1000 days at risk (95% CI)": rate_str(k, g.days.sum()),
                     "Patients with >=1 culture, n (%)": npct((g.n_cult > 0).sum(), len(g))})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["T1a_cultures_insertion"] = t
    c = m[m.n_cult > 0].copy()
    c["E"] = (c.ev_cab == 1).astype(int)
    out(f"  Cultured patients: {npct(len(c), len(m))}; CAB events among them: {sup(c.E.sum())} of {sup((m.ev_cab == 1).sum())}")
    rows = cox_table(c, "time_cab", "E", covs, "Full model, cultured patients")
    cr, rc = reduced_covs(c)
    rows += cox_table(cr, "time_cab", "E", rc, "Reduced model, cultured patients")
    t2 = pd.DataFrame(rows)
    out(t2.to_string(index=False))
    SHEETS["T1b_cox_cultured"] = t2


@block("A4. TIME TO CATHETER REMOVAL IN THE ICU (ICU DISCHARGE AND DEATH AS COMPETING EVENTS)")
def t_removal_competing(mp, cv4):
    m = mp.copy()
    m["ev_rm"] = np.where(m.removed_icu, 1, np.where(m.died_cath, 3, 2))   # 1 removal, 2 ICU discharge, 3 death
    m["E_rm"] = (m.ev_rm == 1).astype(int)
    m["E_dc"] = (m.ev_rm == 2).astype(int)
    rows = []
    for svc in ["All", "General surgery", "Cardiac surgery", "Neurosurgery", "Trauma surgery", "Other surgery"]:
        g = m if svc == "All" else m[m.svc == svc]
        a = aj_at(g.dur_d.values, g.ev_rm.values, 1, (1, 2, 3, 7))
        b = aj_at(g.dur_d.values, g.ev_rm.values, 2, (1, 2, 3, 7))
        rows.append({"Group": svc, "n": sup(len(g)), "Removal in ICU by day 1, %": a[1], "by day 2, %": a[2],
                     "by day 3, %": a[3], "by day 7, %": a[7], "ICU discharge with catheter by day 2, %": b[2]})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["T2a_removal_cif"] = t
    rows = cox_table(m, "dur_d", "E_rm", cv4, "Cause-specific Cox: removal in the ICU")
    rows += cox_table(m, "dur_d", "E_dc", cv4, "Cause-specific Cox: ICU discharge with catheter in place")
    t2 = pd.DataFrame(rows)
    out(t2.to_string(index=False))
    SHEETS["T2b_removal_cox"] = t2


@block("B2. CATHETER IDENTIFICATION: FOLEY URINE OUTPUT WITHOUT A FOLEY PROCEDURE EVENT")
def t_triangulation(root, coh, ep_ids):
    stays = set(coh.stay_id)
    oe = scan(find(root, "outputevents.csv.gz"), ["stay_id", "charttime", "itemid", "value"],
              lambda ch: ch[(ch.itemid == FOLEY_OUT) & ch.stay_id.isin(stays)], label="outputevents")
    with_out = set(oe.stay_id.dropna().astype("int64"))
    no_proc = stays - set(ep_ids)
    both = with_out & set(ep_ids)
    only_out = with_out & no_proc
    rows = [{"Item": "Eligible ICU stays", "n (%)": sup(len(stays))},
            {"Item": "Foley procedure event documented", "n (%)": npct(len(set(ep_ids) & stays), len(stays))},
            {"Item": "Foley urine output charted", "n (%)": npct(len(with_out), len(stays))},
            {"Item": "Both procedure event and urine output", "n (%)": npct(len(both), len(stays))},
            {"Item": "Procedure event, no Foley urine output", "n (%)": npct(len((set(ep_ids) & stays) - with_out), len(stays))},
            {"Item": "Foley urine output, no procedure event", "n (%)": npct(len(only_out), len(stays))},
            {"Item": "Foley urine output among stays without a procedure event", "n (%)": npct(len(only_out), len(no_proc))}]
    # how long was Foley output charted in stays without a procedure event?
    o = oe[oe.stay_id.isin(only_out)].copy()
    o["charttime"] = pd.to_datetime(o.charttime)
    gg = o.groupby("stay_id").charttime
    span = (gg.max() - gg.min()).dt.total_seconds() / 86400
    rows.append({"Item": "Days between first and last Foley output (output only), median (IQR)", "n (%)": med_iqr(span)})
    rows.append({"Item": "Output only, Foley output charted on >=2 days", "n (%)": npct((span >= 1).sum(), len(span))})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["T3_identification"] = t


@block("B3. RESULTS BY POSTOPERATIVE VERIFICATION CRITERION")
def t_verification(mp, covs):
    m = mp.copy()
    m["crit"] = np.select([(m.or_proc == 1) & (m.pacu == 0), (m.or_proc == 1) & (m.pacu == 1), (m.or_proc == 0) & (m.pacu == 1)],
                          ["Procedure code only", "Both criteria", "PACU only"], "None")
    m["E"] = (m.ev_cab == 1).astype(int)
    rows = []
    for k in ["Procedure code only", "Both criteria", "PACU only"]:
        g = m[m.crit == k]
        if not len(g):
            continue
        ev = g.E.sum()
        aj = aj_at(g.time_cab.values, g.ev_cab.values, 1, (14,))[14] if ev >= 10 else "Not reported (<10 events)"
        rows.append({"Criterion": k, "Patients": sup(len(g)), "CAB events": sup(ev),
                     "Per 1000 days at risk (95% CI)": rate_str(ev, g.time_cab.sum()) if ev >= 10 else "Not reported",
                     "Aalen–Johansen day 14, %": aj,
                     "Female, %": f"{100 * g.female.mean():.1f}", "Neurosurgery or trauma surgery, %":
                         f"{100 * ((g.get('Neurosurgery', 0) == 1) | (g.get('Trauma_surgery', 0) == 1)).mean():.1f}"})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["T4a_by_criterion"] = t
    rows = []
    for k in ["Procedure code only", "Both criteria"]:
        g = m[m.crit == k]
        if g.E.sum() >= 20:
            gr, rc = reduced_covs(g)
            rows += cox_table(gr, "time_cab", "E", rc, f"Reduced model, {k.lower()}")
        else:
            out(f"  {k}: fewer than 20 events, Cox model not fitted")
    if rows:
        t2 = pd.DataFrame(rows)
        out(t2.to_string(index=False))
        SHEETS["T4b_cox_by_criterion"] = t2


@block("D2. FIRST-DAY SOFA (MIMIC CODE REPOSITORY DEFINITION) AND MODELS USING IT")
def t_sofa_mc(root, d, mp, covs, cv4):
    w = d[["stay_id", "hadm_id", "intime"]].copy()
    w["hadm_id"] = w.hadm_id.astype("int64")
    stays, hadms = set(w.stay_id), set(w.hadm_id)
    # labs
    lb = scan(find(root, "labevents.csv.gz"), ["hadm_id", "specimen_id", "itemid", "charttime", "valuenum"],
              lambda ch: ch[ch.itemid.isin(LAB.values()) & ch.hadm_id.isin(hadms)], label="labevents")
    lb["hadm_id"] = lb.hadm_id.astype("int64"); lb["charttime"] = pd.to_datetime(lb.charttime)
    lb = lb.merge(w, on="hadm_id")
    lb = lb[(lb.charttime >= lb.intime - pd.Timedelta("6h")) & (lb.charttime <= lb.intime + pd.Timedelta("24h"))]
    inv = {v: k for k, v in LAB.items()}
    lb["name"] = lb.itemid.map(inv)
    plt_ = lb[lb.name == "plt"].groupby("stay_id").valuenum.min()
    bil = lb[lb.name == "bili"].groupby("stay_id").valuenum.max()
    cre = lb[lb.name == "crea"].groupby("stay_id").valuenum.max()
    # charted: FiO2, GCS, MAP
    ids = {FIO2_CHART} | set(GCS) | set(MAP)
    ce = scan(find(root, "chartevents.csv.gz"), ["stay_id", "charttime", "itemid", "valuenum"],
              lambda ch: ch[ch.itemid.isin(ids) & ch.stay_id.isin(stays)], label="chartevents")
    ce["stay_id"] = ce.stay_id.astype("int64"); ce["charttime"] = pd.to_datetime(ce.charttime)
    ce = ce.merge(w[["stay_id", "intime"]], on="stay_id")
    c24 = ce[(ce.charttime >= ce.intime - pd.Timedelta("6h")) & (ce.charttime <= ce.intime + pd.Timedelta("24h"))]
    # PaO2/FiO2: lab FiO2 from the same specimen, otherwise the last charted FiO2 within 4 h before the gas
    pao2 = lb[lb.name == "pao2"][["stay_id", "specimen_id", "charttime", "valuenum"]].rename(columns={"valuenum": "pao2"})
    fl = lb[lb.name == "fio2"][["specimen_id", "valuenum"]].rename(columns={"valuenum": "fio2_lab"}).drop_duplicates("specimen_id")
    bg = pao2.merge(fl, on="specimen_id", how="left").sort_values("charttime")
    fc = c24[(c24.itemid == FIO2_CHART) & c24.valuenum.notna()][["stay_id", "charttime", "valuenum"]].rename(
        columns={"valuenum": "fio2_chart", "charttime": "ft"}).sort_values("ft")
    bg = pd.merge_asof(bg, fc, left_on="charttime", right_on="ft", by="stay_id", direction="backward",
                       tolerance=pd.Timedelta("4h"))
    bg["fio2"] = bg.fio2_lab.fillna(bg.fio2_chart)
    bg["fio2"] = np.where(bg.fio2 > 1, bg.fio2 / 100, bg.fio2)
    bg = bg[(bg.fio2 >= 0.21) & (bg.fio2 <= 1) & (bg.pao2 > 0)]
    pf = (bg.pao2 / bg.fio2).groupby(bg.stay_id).min()
    mapm = c24[c24.itemid.isin(MAP) & c24.valuenum.between(10, 200)].groupby("stay_id").valuenum.min()
    g = c24[c24.itemid.isin(GCS)].pivot_table(index=["stay_id", "charttime"], columns="itemid", values="valuenum",
                                               aggfunc="first").dropna()
    gcs = g.sum(axis=1).groupby(level=0).min() if len(g) else pd.Series(dtype=float)
    # urine output, first 24 h
    oe = scan(find(root, "outputevents.csv.gz"), ["stay_id", "charttime", "itemid", "value"],
              lambda ch: ch[ch.itemid.isin(UO_ITEMS + [UO_IRRIG_IN]) & ch.stay_id.isin(stays)], label="outputevents")
    oe["stay_id"] = oe.stay_id.astype("int64"); oe["charttime"] = pd.to_datetime(oe.charttime)
    oe = oe.merge(w[["stay_id", "intime"]], on="stay_id")
    oe = oe[(oe.charttime > oe.intime) & (oe.charttime <= oe.intime + pd.Timedelta("24h"))]
    oe["v"] = np.where(oe.itemid == UO_IRRIG_IN, -oe.value, oe.value)
    uo = oe.groupby("stay_id").v.sum()
    # vasopressor doses (mcg/kg/min), first 24 h
    ie = pd.read_csv(find(root, "inputevents.csv.gz"),
                     usecols=["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "patientweight"],
                     parse_dates=["starttime", "endtime"])
    ie = ie[ie.itemid.isin([NOREPI, EPI, DOPA, DOBU]) & ie.stay_id.isin(stays)].merge(w[["stay_id", "intime"]], on="stay_id")
    ie = ie[(ie.starttime <= ie.intime + pd.Timedelta("24h")) & (ie.endtime >= ie.intime)]
    r = ie.rate.astype(float)
    u = ie.rateuom.fillna("")
    wt = ie.patientweight.where(ie.patientweight > 20)
    ie["dose"] = np.select([u == "mcg/kg/min", u == "mcg/min", u == "mg/kg/min"], [r, r / wt, r * 1000], np.nan)
    vmax = ie.pivot_table(index="stay_id", columns="itemid", values="dose", aggfunc="max")
    vent = set(d[d.vent24 == 1].stay_id)

    def band(x, cuts):
        return 0 if pd.isna(x) else int(sum(x >= c for c in cuts))
    s = pd.DataFrame(index=d.stay_id.values)
    s["coag"] = [0 if pd.isna(v) else (4 if v < 20 else 3 if v < 50 else 2 if v < 100 else 1 if v < 150 else 0)
                 for v in plt_.reindex(s.index)]
    s["liver"] = [band(v, [1.2, 2.0, 6.0, 12.0]) for v in bil.reindex(s.index)]
    ren = []
    for c_, u_ in zip(cre.reindex(s.index), uo.reindex(s.index)):
        sc = band(c_, [1.2, 2.0, 3.5, 5.0])
        if not pd.isna(u_):
            sc = max(sc, 4 if u_ < 200 else 3 if u_ < 500 else 0)
        ren.append(sc)
    s["renal"] = ren
    s["cns"] = [0 if pd.isna(v) else (0 if v >= 15 else 1 if v >= 13 else 2 if v >= 10 else 3 if v >= 6 else 4)
                for v in gcs.reindex(s.index)]
    cv = []
    for sid in s.index:
        ne = vmax.at[sid, NOREPI] if (sid in vmax.index and NOREPI in vmax.columns) else np.nan
        ep = vmax.at[sid, EPI] if (sid in vmax.index and EPI in vmax.columns) else np.nan
        dp = vmax.at[sid, DOPA] if (sid in vmax.index and DOPA in vmax.columns) else np.nan
        db = vmax.at[sid, DOBU] if (sid in vmax.index and DOBU in vmax.columns) else np.nan
        if (dp > 15) or (ep > 0.1) or (ne > 0.1):
            cv.append(4)
        elif (dp > 5) or (ep > 0) or (ne > 0):
            cv.append(3)
        elif (dp > 0) or (db > 0):
            cv.append(2)
        else:
            mm_ = mapm.get(sid, np.nan)
            cv.append(1 if (not pd.isna(mm_) and mm_ < 70) else 0)
    s["cardio"] = cv
    rs = []
    for sid, v in zip(s.index, pf.reindex(s.index)):
        if pd.isna(v):
            rs.append(0)
        elif v < 100 and sid in vent:
            rs.append(4)
        elif v < 200 and sid in vent:
            rs.append(3)
        elif v < 300:
            rs.append(2)
        elif v < 400:
            rs.append(1)
        else:
            rs.append(0)
    s["resp"] = rs
    s["sofa_mc"] = s[["coag", "liver", "renal", "cns", "cardio", "resp"]].sum(axis=1)
    po = s.loc[s.index.isin(mp.stay_id)]
    av = pd.DataFrame({"Component": ["Platelets", "Bilirubin", "Creatinine", "Urine output", "GCS", "MAP",
                                     "Vasopressor dose", "PaO2/FiO2 (lab or charted FiO2)"],
                       "Patients with data, % (verified postoperative cohort)": [
                           f"{100 * plt_.reindex(po.index).notna().mean():.1f}", f"{100 * bil.reindex(po.index).notna().mean():.1f}",
                           f"{100 * cre.reindex(po.index).notna().mean():.1f}", f"{100 * uo.reindex(po.index).notna().mean():.1f}",
                           f"{100 * gcs.reindex(po.index).notna().mean():.1f}", f"{100 * mapm.reindex(po.index).notna().mean():.1f}",
                           f"{100 * pd.Series(po.index.isin(vmax.index)).mean():.1f}",
                           f"{100 * pf.reindex(po.index).notna().mean():.1f}"]})
    out(av.to_string(index=False))
    m = mp.copy()
    m["sofa_mc"] = m.stay_id.map(s.sofa_mc)
    out(f"  First-day SOFA (MIMIC code definition), median (IQR): {med_iqr(m.sofa_mc)}; CAB {med_iqr(m[m.cab == 1].sofa_mc)}; "
        f"no CAB {med_iqr(m[m.cab == 0].sofa_mc)}; Spearman with modified SOFA: {stats.spearmanr(m.sofa_mc, m.sofa, nan_policy='omit')[0]:.2f}")
    m["E"] = (m.ev_cab == 1).astype(int)
    c2 = [c if c != "sofa" else "sofa_mc" for c in covs]
    rows = cox_table(m, "time_cab", "E", c2, "Cox for CAB with first-day SOFA (MIMIC code)")
    mr, rc = reduced_covs(m)
    rc = [c if c != "sofa" else "sofa_mc" for c in rc]
    rows += cox_table(mr, "time_cab", "E", rc, "Reduced Cox with first-day SOFA (MIMIC code)")
    import statsmodels.api as sm
    c4 = [c if c != "sofa" else "sofa_mc" for c in cv4]
    ml = m[["prolonged"] + c4].dropna()
    lg = sm.Logit(ml.prolonged, sm.add_constant(ml[c4])).fit(disp=0)
    ci = np.exp(lg.conf_int())
    for c in c4:
        rows.append({"Model": "Logistic for catheter >48 h with first-day SOFA (MIMIC code)", "Variable": c,
                     "HR (95% CI)": f"OR {np.exp(lg.params[c]):.2f} ({ci.loc[c, 0]:.2f}–{ci.loc[c, 1]:.2f})", "p": fmt_p(lg.pvalues[c])})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["T5a_sofa_availability"] = av
    SHEETS["T5b_models_sofa_mc"] = t


GAP = pd.Timedelta("24h")
OPEN_END = pd.Timedelta("4h")


def output_episodes(root, coh):
    stays = set(coh.stay_id)
    oe = scan(find(root, "outputevents.csv.gz"), ["stay_id", "charttime", "itemid", "value"],
              lambda ch: ch[(ch.itemid == FOLEY_OUT) & ch.stay_id.isin(stays)], label="outputevents")
    oe = oe.dropna(subset=["stay_id", "charttime"]).copy()
    oe["stay_id"] = oe.stay_id.astype("int64")
    oe["charttime"] = pd.to_datetime(oe.charttime)
    oe = oe.sort_values(["stay_id", "charttime"]).reset_index(drop=True)
    newrun = (oe.groupby("stay_id").charttime.diff() > GAP).astype(int)
    oe["run"] = newrun.groupby(oe.stay_id).cumsum()
    first = oe[oe.run == 0].groupby("stay_id").charttime.agg(["min", "max", "size"])
    ep = first.rename(columns={"min": "cath_start", "max": "cath_end", "size": "n_out"}).reset_index()
    ep["n_runs"] = ep.stay_id.map(oe.groupby("stay_id").run.max() + 1)
    return ep


def build(root, ctx, ep, flow):
    import catheter_cab_analysis as cca
    coh = ctx["coh"]
    d = coh.merge(ep, on="stay_id")
    flow.append(("Eligible surgical-service ICU stays", len(coh)))
    flow.append(("Foley urine output charted", len(d)))
    d["died_cath"] = d.deathtime.notna() & (d.deathtime <= d.cath_end + OPEN_END)
    d["removed_icu"] = (~d.died_cath) & (d.cath_end < d.outtime - OPEN_END)
    d["cath_stop"] = pd.to_datetime(np.where(d.died_cath, d.deathtime, d.cath_end))
    d = d[d.cath_stop > d.cath_start].copy()
    flow.append(("Episode longer than zero (at least two output entries)", len(d)))
    d["dur_d"] = (d.cath_stop - d.cath_start).dt.total_seconds() / 86400
    fu = d.cath_stop + pd.Timedelta("24h")
    fu = fu.where(~(d.deathtime.notna() & (d.deathtime < fu)), d.deathtime)
    d["fu_end"] = pd.to_datetime(np.where(d.removed_icu, fu, d.cath_stop))

    pos, _, _, allspec = cca.cultures(root, set(d.subject_id))
    x = d[["stay_id", "subject_id", "cath_start"]].merge(pos, on="subject_id")
    pre = x[(x.t >= x.cath_start - pd.Timedelta("48h")) & (x.t < x.cath_start + pd.Timedelta("48h"))]
    d = d[~d.stay_id.isin(pre.stay_id)].copy()
    flow.append(("After excluding positive culture 48 h before to 48 h after the start", len(d)))

    orp, pacu = cca.or_procedure_flag(root, coh), cca.pacu_flag(root, coh)
    _, vent24, _ = cca.catheters(root, coh)
    d["or_proc"] = d.stay_id.isin(orp).astype(int)
    d["pacu"] = d.stay_id.isin(pacu).astype(int)
    d["postop_confirmed"] = ((d.or_proc == 1) | (d.pacu == 1)).astype(int)
    d = d[d.postop_confirmed == 1].copy()
    flow.append(("Postoperative status verified (output-defined cohort)", len(d)))
    d["proc_event"] = d.stay_id.isin(ctx["ep_ids"]).astype(int)
    flow.append(("   with a Foley procedure event", int(d.proc_event.sum())))
    flow.append(("   without a Foley procedure event", int((d.proc_event == 0).sum())))

    dx = pd.read_csv(find(root, "diagnoses_icd.csv.gz"), dtype={"icd_code": "string"})
    dm = dx[((dx.icd_version == 10) & dx.icd_code.str.match(r"E0[89]|E1[013]")) |
            ((dx.icd_version == 9) & dx.icd_code.str.startswith("250"))].hadm_id
    d["diabetes"] = d.hadm_id.isin(dm).astype(int)
    d["female"] = (d.gender == "F").astype(int)
    d["age10"] = d.anchor_age / 10
    d["vent24"] = d.stay_id.isin(vent24).astype(int)
    d["emergency"] = (~d.admission_type.fillna("").str.contains("ELECTIVE|SAME DAY", case=False)).astype(int)
    d["svc"] = d.curr_service.map(cca.SVC).fillna("Other surgery")
    d["periop"] = ((d.cath_start - d.intime) <= pd.Timedelta("6h")).astype(int)
    yg = d.anchor_year_group.fillna("")
    d["period_2014_2016"] = (yg == "2014 - 2016").astype(int)
    d["period_2017_2022"] = yg.isin(["2017 - 2019", "2020 - 2022"]).astype(int)
    d = cca.add_dummies(d)

    ce = cca.chart_scan(root, d, [])
    lb = cca.lab_scan(root, d)
    sofa_s, _, _ = cca.sofa(d, ce, lb, root, vent24)
    d["sofa"] = d.stay_id.map(sofa_s)
    br = ce[ce.itemid.isin(cca.BRADEN) & (ce.charttime <= ce.intime + pd.Timedelta("24h"))]
    bw = br.pivot_table(index=["stay_id", "charttime"], columns="itemid", values="valuenum", aggfunc="first").dropna()
    if len(bw):
        d["braden"] = d.stay_id.map(bw.sum(axis=1).reset_index().sort_values("charttime").groupby("stay_id")[0].first())
    else:
        d["braden"] = np.nan
    d["braden_high"] = (d.braden <= 12).astype(float).where(d.braden.notna())

    x = d[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(pos, on="subject_id")
    cab = x[(x.t >= x.cath_start + pd.Timedelta("48h")) & (x.t <= x.fu_end)]
    cab1 = cab.sort_values("t").groupby("stay_id").t.first()
    d["cab"] = d.stay_id.isin(cab1.index).astype(int)
    d["cab_t"] = d.stay_id.map(cab1)
    has = d.cab == 1
    d["time_cab"] = np.where(has, (d.cab_t - d.cath_start).dt.total_seconds() / 86400,
                             (d.fu_end - d.cath_start).dt.total_seconds() / 86400)
    d["ev_cab"] = np.where(has, 1, np.where(d.removed_icu, 2, np.where(d.died_cath, 3, 0)))

    s = d[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(allspec, on="subject_id")
    s = s[(s.t >= s.cath_start) & (s.t <= s.fu_end)]
    d["n_cult"] = d.stay_id.map(s.groupby("stay_id").micro_specimen_id.nunique()).fillna(0).astype(int)
    return d


def neuro_trauma(g):
    return ((g.get("Neurosurgery", 0) == 1) | (g.get("Trauma_surgery", 0) == 1))


def describe(name, g):
    ev = int((g.ev_cab == 1).sum())
    T = g.time_cab.sum()
    aj = aj_at(g.time_cab.values, g.ev_cab.values, 1, (7, 14)) if ev >= 10 else {7: "Not reported", 14: "Not reported"}
    nc = g["n_cult"].sum() if "n_cult" in g else np.nan
    row = {"Cohort": name, "Patients": sup(len(g)), "CAB events": sup(ev), "Days at risk": f"{T:.0f}",
           "CAB per 1000 days at risk (95% CI)": rate_str(ev, T) if ev >= 10 else "Not reported",
           "Aalen–Johansen day 7, %": aj[7], "Aalen–Johansen day 14, %": aj[14],
           "Catheter days, median (IQR)": med_iqr(g.dur_d),
           "Removed in the ICU, %": f"{100 * g.removed_icu.mean():.1f}",
           "Female, %": f"{100 * g.female.mean():.1f}",
           "Neurosurgery or trauma surgery, %": f"{100 * neuro_trauma(g).mean():.1f}",
           "Perioperative start, %": f"{100 * g.periop.mean():.1f}",
           "Modified SOFA, median (IQR)": med_iqr(g.sofa),
           "Patients with >=1 urine culture, n (%)": npct(int((g["n_cult"] > 0).sum()), len(g)) if "n_cult" in g else "-",
           "Cultures per 1000 days at risk (95% CI)": rate_str(int(nc), T) if "n_cult" in g else "-"}
    return row


@block("B4. OUTPUT-DEFINED EPISODES, COHORT FLOW: CATHETER EPISODES DEFINED FROM FOLEY URINE OUTPUT")
def u_flow(flow, ep):
    t = pd.DataFrame([{"Step": k, "n": sup(v)} for k, v in flow])
    out(t.to_string(index=False))
    out(f"  Stays with more than one output run (gap >24 h; only the first run used): "
        f"{npct(int((ep.n_runs > 1).sum()), len(ep))}")
    SHEETS["U1_flow"] = t


@block("B5. OUTPUT-DEFINED EPISODES, CAB INCIDENCE: MAIN ANALYSIS VS OUTPUT-DEFINED EPISODES (VERIFIED POSTOPERATIVE)")
def u_incidence(ctx, d):
    import catheter_cab_analysis as cca
    mp = ctx["mp"].copy()
    if "svc" in mp and "Neurosurgery" not in mp:
        mp = cca.add_dummies(mp)
    if "fu_end" in mp:
        s = mp[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(ctx["allspec"], on="subject_id")
        s = s[(s.t >= s.cath_start) & (s.t <= s.fu_end)]
        mp["n_cult"] = mp.stay_id.map(s.groupby("stay_id").micro_specimen_id.nunique()).fillna(0).astype(int)
    rows = [describe("Main analysis: procedure-defined episodes", mp),
            describe("Output-defined episodes, all", d),
            describe("Output-defined, stays without a procedure event", d[d.proc_event == 0]),
            describe("Output-defined, stays with a procedure event", d[d.proc_event == 1])]
    t = pd.DataFrame(rows)
    out(t.T.to_string(header=False))
    SHEETS["U2_incidence"] = t
    out("\n  End of follow-up, output-defined episodes (all): " + ", ".join(
        f"{lbl} {npct(int((d.ev_cab == k).sum()), len(d))}" for k, lbl in
        [(1, "CAB"), (2, "removal in ICU"), (3, "death"), (0, "ICU discharge with catheter")]))
    # culture rate ratio, stays without vs with a procedure event
    try:
        import statsmodels.api as sm
        g = d[d.time_cab > 0]
        X = sm.add_constant(pd.DataFrame({"no_proc_event": (g.proc_event == 0).astype(int)}))
        f = sm.GLM(g.n_cult, X, family=sm.families.Poisson(), offset=np.log(g.time_cab)).fit(cov_type="HC0")
        rr, lo, hi = np.exp(f.params.iloc[1]), *np.exp(f.conf_int().iloc[1])
        out(f"  Urine culture rate ratio, no procedure event vs procedure event: {rr:.2f} ({lo:.2f}–{hi:.2f})")
    except Exception as ex:
        out(f"  culture rate ratio not computed ({ex})")


@block("B6. OUTPUT-DEFINED EPISODES, COX MODELS IN OUTPUT-DEFINED EPISODES (VERIFIED POSTOPERATIVE)")
def u_cox(ctx, d):
    m = d.copy()
    m["E"] = (m.ev_cab == 1).astype(int)
    rows = []
    covs = [c for c in ctx["COVS"] if c in m.columns]
    if m.E.sum() >= 20:
        rows += cox_table(m, "time_cab", "E", covs, "Full model, output-defined episodes")
    for lbl, g in [("all", m), ("stays without a procedure event", m[m.proc_event == 0]),
                   ("stays with a procedure event", m[m.proc_event == 1])]:
        if g.E.sum() >= 20:
            gr, rc = reduced_covs(g)
            rows += cox_table(gr, "time_cab", "E", rc, f"Reduced model, {lbl}")
        else:
            out(f"  {lbl}: fewer than 20 events, reduced model not fitted")
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["U3_cox"] = t


@block("B7. OUTPUT-DEFINED EPISODES, AGREEMENT WITH PROCEDURE-DEFINED EPISODES (STAYS IN BOTH VERIFIED COHORTS)")
def u_agree(ctx, d):
    pd_ = ctx["mp"][["stay_id", "cath_start", "cath_stop", "dur_d", "cab"]]
    b = d.merge(pd_, on="stay_id", suffixes=("", "_proc"))
    out(f"  Stays in both cohorts: {sup(len(b))}")
    if not len(b):
        return
    ds = (b.cath_start - b.cath_start_proc).dt.total_seconds() / 3600
    de = (b.cath_stop - b.cath_stop_proc).dt.total_seconds() / 3600
    rho = stats.spearmanr(b.dur_d, b.dur_d_proc).correlation
    rows = [{"Measure": "Start, output minus procedure (h), median (IQR)", "Value": med_iqr(ds)},
            {"Measure": "Start within ±6 h, n (%)", "Value": npct(int((ds.abs() <= 6).sum()), len(b))},
            {"Measure": "First output >1 h before documented insertion, n (%)", "Value": npct(int((ds < -1).sum()), len(b))},
            {"Measure": "End, output minus procedure (h), median (IQR)", "Value": med_iqr(de)},
            {"Measure": "End within ±6 h, n (%)", "Value": npct(int((de.abs() <= 6).sum()), len(b))},
            {"Measure": "Catheter days, output-defined, median (IQR)", "Value": med_iqr(b.dur_d)},
            {"Measure": "Catheter days, procedure-defined, median (IQR)", "Value": med_iqr(b.dur_d_proc)},
            {"Measure": "Spearman correlation of catheter days", "Value": f"{rho:.2f}"},
            {"Measure": "CAB in both definitions", "Value": sup(int(((b.cab == 1) & (b.cab_proc == 1)).sum()))},
            {"Measure": "CAB in output-defined only", "Value": sup(int(((b.cab == 1) & (b.cab_proc == 0)).sum()))},
            {"Measure": "CAB in procedure-defined only", "Value": sup(int(((b.cab == 0) & (b.cab_proc == 1)).sum()))}]
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    SHEETS["U4_agreement"] = t


@block("E3. RE-CATHETERISATION: PATIENTS WITH AND WITHOUT COMPLETE 48-h FOLLOW-UP (Table S21)")
def r_recath_selection(rm, sdum):
    import statsmodels.api as sm
    r = rm.copy()
    r["rem_d"] = (r.rem_t - r.cath_start).dt.total_seconds() / 86400
    inc = r[r.complete48 == 0]
    died = int(inc.death48.sum())
    out(f"  Complete 48-h follow-up: {npct(int(r.complete48.sum()), len(r))}; incomplete: {sup(len(inc))} "
        f"(ICU discharge alive within 48 h {npct(len(inc) - died, len(inc))}; death within 48 h {npct(died, len(inc))})")
    out(f"  Re-catheterisation documented before leaving the ICU among patients with incomplete follow-up: "
        f"{npct(int(inc.recath.sum()), len(inc))}")
    def cont(v, f):
        a, b = r.loc[r.complete48 == 1, v].dropna(), r.loc[r.complete48 == 0, v].dropna()
        if f == "mean":
            return (f"{a.mean():.1f} ± {a.std():.1f}", f"{b.mean():.1f} ± {b.std():.1f}", fmt_p(stats.ttest_ind(a, b, equal_var=False).pvalue))
        return (med_iqr(a), med_iqr(b), fmt_p(stats.mannwhitneyu(a, b).pvalue))
    def binr(mask):
        tab = pd.crosstab(r.complete48, mask)
        p = stats.chi2_contingency(tab)[1] if tab.shape == (2, 2) else np.nan
        a = mask[r.complete48 == 1]; b = mask[r.complete48 == 0]
        return (npct(int(a.sum()), len(a)), npct(int(b.sum()), len(b)), fmt_p(p))
    rows = [("Patients, n", sup(int(r.complete48.sum())), sup(len(inc)), "")]
    rows.append(("Age, years, mean ± SD", *cont("anchor_age", "mean")))
    rows.append(("Female sex, n (%)", *binr(r.female == 1)))
    rows.append(("Emergency admission, n (%)", *binr(r.emergency == 1)))
    rows.append(("Invasive MV within 24 h, n (%)", *binr(r.vent24 == 1)))
    rows.append(("Braden score <=12, n (%)", *binr(r.braden_high == 1)))
    rows.append(("Modified SOFA score, median (IQR)", *cont("sofa", "median")))
    rows.append(("Removal within 48 h, n (%)", *binr(r.early_rm == 1)))
    rows.append(("Time from insertion to removal, days, median (IQR)", *cont("rem_d", "median")))
    tab = pd.crosstab(r.svc, r.complete48)
    psvc = fmt_p(stats.chi2_contingency(tab)[1])
    for v in ["General surgery", "Cardiac surgery", "Neurosurgery", "Trauma surgery", "Other surgery"]:
        mk = r.svc == v
        a, b = mk[r.complete48 == 1], mk[r.complete48 == 0]
        rows.append((f"Service: {v}, n (%)", npct(int(a.sum()), len(a)), npct(int(b.sum()), len(b)), psvc if v == "General surgery" else ""))
    rows.append(("Re-catheterisation within 48 h, n (%)", *binr(r.recath == 1)))
    t = pd.DataFrame(rows, columns=["Characteristic", "Complete 48-h follow-up", "Incomplete follow-up", "p"])
    out(t.to_string(index=False))
    SHEETS["S21_recath_selection"] = t
    # inverse probability of censoring weighting
    cvr = ["early_rm", "age10", "female", "emergency", "vent24", "sofa"] + list(sdum)
    d = r[["complete48", "recath"] + cvr].dropna()
    ps = sm.Logit(d.complete48, sm.add_constant(d[cvr])).fit(disp=0)
    pr = ps.predict(sm.add_constant(d[cvr]))
    out(f"  Model for complete follow-up: C statistic {roc_auc(d.complete48.values, pr.values):.3f}; OR for removal within 48 h "
        f"{np.exp(ps.params['early_rm']):.2f} ({np.exp(ps.conf_int().loc['early_rm', 0]):.2f}–{np.exp(ps.conf_int().loc['early_rm', 1]):.2f})")
    c = d[d.complete48 == 1].copy()
    w = (d.complete48.mean() / pr[d.complete48 == 1]).values
    c["w"] = w
    out(f"  Stabilised weights: median {np.median(w):.2f}, range {w.min():.2f}–{w.max():.2f}")
    un = sm.Logit(c.recath, sm.add_constant(c[cvr])).fit(disp=0)
    wt = sm.GLM(c.recath, sm.add_constant(c[cvr]), family=sm.families.Binomial(), var_weights=c.w).fit(cov_type="HC0")
    for lab, f in [("Complete follow-up, unweighted", un), ("Complete follow-up, IPCW", wt)]:
        o = np.exp(f.params["early_rm"]); lo, hi = np.exp(f.conf_int().loc["early_rm"])
        out(f"  {lab}: adjusted OR for re-catheterisation, removal within 48 h vs later {o:.2f} ({lo:.2f}–{hi:.2f}), p={fmt_p(f.pvalues['early_rm'])}")


def roc_auc(y, p):
    from scipy.stats import rankdata
    rk = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


@block("F1. REVISED FIGURE 2 (CUMULATIVE INCIDENCE AND INTERVAL INCIDENCE OF CAB)")
def f_figure2(mp, odir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lifelines import AalenJohansenFitter
    BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    T = mp.time_cab.values
    ev1 = mp.ev_cab.values.copy()
    ev2 = ev1.copy(); ev2[ev2 == 0] = 4
    tmax = max([u for u in np.sort(T) if (T >= u).sum() >= 10] or [14])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=600)
    ymax = 0.0
    for ev, col, ls, lab in [(ev1, BLUE, "-", "ICU discharge censored"),
                             (ev2, ORANGE, "--", "ICU discharge as a competing event")]:
        aj = AalenJohansenFitter(calculate_variance=True, seed=1).fit(pd.Series(T), pd.Series(ev), event_of_interest=1)
        cd = aj.cumulative_density_.loc[:tmax]
        ci = getattr(aj, "confidence_interval_cumulative_density_", None)
        if ci is not None:
            ci = ci.ffill().fillna(0).loc[:tmax]
            a1.fill_between(ci.index, 100 * ci.min(axis=1), 100 * ci.max(axis=1), step="post", color=col, alpha=.15, lw=0)
        a1.step(cd.index, 100 * cd.iloc[:, 0], where="post", color=col, lw=1.6, ls=ls, label=lab)
        ymax = max(ymax, 100 * (ci.max(axis=1).max() if ci is not None else cd.iloc[:, 0].max()))
        out(f"  {lab}: day 14 {100 * cd.loc[:14].iloc[-1, 0]:.2f}%")
    a1.axvspan(0, 2, color="#efefec", lw=0, zorder=0)
    ytop1 = max(3.0, np.ceil(ymax * 1.35 * 2) / 2)
    a1.text(1, ytop1 * .97, "CAB not\npossible by\ndefinition", ha="center", va="top", fontsize=6.2, color=MUTED)
    a1.set_xlim(0, 14); a1.set_ylim(0, ytop1); a1.set_xticks(range(0, 15, 2))
    a1.set_xlabel("Days since catheter insertion"); a1.set_ylabel("Cumulative incidence of CAB (%)")
    a1.legend(loc="upper right", fontsize=6.5, frameon=False, handlelength=2.2,
              title="Aalen–Johansen; removal and death competing", title_fontsize=6.5)
    a1.grid(axis="y", color=GRID, lw=.6); a1.set_axisbelow(True)
    a1.set_title("A", loc="left", fontweight="bold", fontsize=10)
    for kd in range(0, 15, 2):
        a1.annotate(sup(int((T >= kd).sum())), (kd, 0), xycoords=("data", "axes fraction"), xytext=(0, -34),
                    textcoords="offset points", ha="center", fontsize=6, color=MUTED)
    a1.annotate("At risk", (0, 0), xycoords=("data", "axes fraction"), xytext=(-14, -34), textcoords="offset points",
                ha="right", fontsize=6, color=MUTED)
    edges = [2, 3, 5, 6, 8, float(T.max()) + 1e-9]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = int(((T >= a) & (T < b) & (ev1 == 1)).sum())
        days = float((np.clip(T, a, b) - a).clip(min=0).sum())
        rt, lo, hi = poisson_ci(k, days)
        rows.append((a, b, k, days, rt, lo, hi))
        out(f"  Interval day {a:g}-{'' if b > 99 else int(b)}: events {sup(k)}, days at risk {days:.0f}, rate {rt:.2f} ({lo:.2f}–{hi:.2f})")
    a2.axvspan(0, 2, color="#efefec", lw=0, zorder=0)
    ytop2 = max(r_[6] for r_ in rows) * 1.08
    a2.text(1, ytop2 * .97, "CAB not\npossible by\ndefinition", ha="center", va="top", fontsize=6.2, color=MUTED)
    for a, b, k, days, rt, lo, hi in rows:
        x1 = min(b, 14)
        a2.fill_between([a, x1], lo, hi, color=BLUE, alpha=.15, lw=0)
        a2.plot([a, x1], [rt, rt], color=BLUE, lw=1.8)
    a2.set_xlim(0, 14); a2.set_xticks(range(0, 15, 2)); a2.set_ylim(0, ytop2)
    a2.set_xlabel("Days since catheter insertion"); a2.set_ylabel("CAB per 1000 days at risk")
    a2.text(14, ytop2 * .97, "last interval: day ≥8", color=MUTED, fontsize=6.5, ha="right", va="top")
    a2.grid(axis="y", color=GRID, lw=.6); a2.set_axisbelow(True)
    a2.set_title("B", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout(w_pad=2.5)
    for ext in ("png", "tiff"):
        fig.savefig(Path(odir) / f"Figure2_revised.{ext}", bbox_inches="tight", dpi=600)
    plt.close(fig)
    out(f"  Saved: {Path(odir) / 'Figure2_revised.png'} (and .tiff)")


@block("G1. MOBILISATION WITHOUT COMMODE TRANSFERS (Table S7 addition)")
def r_mob_no_commode(root, mp, base, sdum):
    import re
    import statsmodels.api as sm
    from lifelines import CoxPHFitter
    oob_all = re.compile(r"chair|ambul|walk|stand|commode|step|march|oob|out of bed", re.I)
    oob_nc = re.compile(r"chair|ambul|walk|stand|step|march|oob|out of bed", re.I)
    di = pd.read_csv(find(root, "d_items.csv.gz"))
    lab = di.label.fillna("")
    act = di[(di.linksto == "chartevents") & lab.str.contains(r"^activity$|activity / mobility \(jh-hlm\)", case=False, regex=True)]
    ids, stays = set(act.itemid), set(mp.stay_id)
    ce = scan(find(root, "chartevents.csv.gz"), ["stay_id", "charttime", "itemid", "value"],
              lambda ch: ch[ch.itemid.isin(ids) & ch.stay_id.isin(stays)], label="chartevents (activity)")
    ce["stay_id"] = ce.stay_id.astype("int64")
    ce["charttime"] = pd.to_datetime(ce.charttime)
    ce = ce.merge(mp[["stay_id", "intime"]], on="stay_id")
    ce = ce[ce.charttime >= ce.intime].copy()
    val = ce.value.astype("string").fillna("")
    hlm = ce.itemid.map(dict(zip(act.itemid, act.label))).str.contains("JH-HLM", case=False).fillna(False)
    num = pd.to_numeric(val.str.extract(r"^\s*(\d)")[0], errors="coerce")
    has_commode = val.str.contains("commode", case=False).fillna(False)
    commode = (hlm & (num == 4)) | ((~hlm) & has_commode)
    ce["oob"] = np.where(hlm, num >= 4, val.str.contains(oob_all).fillna(False))
    ce["oob_nc"] = np.where(hlm, num >= 5, val.str.contains(oob_nc).fillna(False) & ~has_commode)
    ce["oob"] = ce.oob.astype(bool)
    ce["oob_nc"] = ce.oob_nc.astype(bool)
    out(f"  Out-of-bed entries: {sup(int(ce.oob.sum()))}; entries that include a commode transfer (text item or JH-HLM level 4): "
        f"{npct(int((ce.oob & commode).sum()), int(ce.oob.sum()))}")
    m = mp.copy()
    m["oob_main"] = m.stay_id.map(ce[ce.oob].groupby("stay_id").charttime.min())
    m["oob_nc"] = m.stay_id.map(ce[ce.oob_nc].groupby("stay_id").charttime.min())
    if "oob_t" in m.columns:
        agree = (m.oob_main.fillna(pd.Timestamp(0)) == m.oob_t.fillna(pd.Timestamp(0))).mean()
        out(f"  Check: first out-of-bed time recomputed here agrees with the main analysis in {100 * agree:.1f}% of patients")
    rows = []
    for col, labl in [("oob_main", "Main definition (commode transfers included)"), ("oob_nc", "Commode transfers excluded")]:
        rm_ = m[m.removed_icu]
        before = int((rm_[col].notna() & (rm_[col] < rm_.cath_stop)).sum())
        L = m[m.cath_stop > m.cath_start + pd.Timedelta("24h")].copy()
        L["mob24"] = (L[col].notna() & (L[col] <= L.cath_start + pd.Timedelta("24h"))).astype(int)
        t72 = L.cath_start + pd.Timedelta("72h")
        end = pd.concat([L.cath_stop, t72], axis=1).min(axis=1)
        L["t_h"] = (end - (L.cath_start + pd.Timedelta("24h"))).dt.total_seconds() / 3600
        L["ev"] = np.select([L.removed_icu & (L.cath_stop <= t72), (~L.removed_icu) & (L.cath_stop <= t72)], [1, 2], 0)
        L["rem72"] = (L.ev == 1).astype(int)
        mob = L[L.mob24 == 1]
        left = int((~mob.removed_icu.astype(bool)).sum())
        cif = {}
        for g in (1, 0):
            s_ = L[L.mob24 == g]
            cif[g] = (aj_at(s_.t_h.values, s_.ev.values, 1, days=(48,))[48],
                      aj_at(s_.t_h.values, s_.ev.values, 2, days=(48,))[48])
        cov = ["mob24"] + base + sdum
        c = L[["t_h", "ev"] + cov].dropna()
        c = c[c.t_h > 0].copy()
        c["E"] = (c.ev == 1).astype(int)
        cv = [x for x in cov if c[x].nunique() > 1]
        f = CoxPHFitter().fit(c[["t_h", "E"] + cv], "t_h", "E").summary.loc["mob24"]
        hr = f"{f['exp(coef)']:.2f} ({f['exp(coef) lower 95%']:.2f}–{f['exp(coef) upper 95%']:.2f}), p={fmt_p(f['p'])}"
        lg_ = L[["rem72"] + cov].dropna()
        cv2 = [x for x in cov if lg_[x].nunique() > 1]
        lg = sm.Logit(lg_.rem72, sm.add_constant(lg_[cv2].astype(float))).fit(disp=0)
        lo, hi = np.exp(lg.conf_int().loc["mob24"])
        orr = f"{np.exp(lg.params['mob24']):.2f} ({lo:.2f}–{hi:.2f}), p={fmt_p(lg.pvalues['mob24'])}"
        rows.append({"Definition": labl,
                     "First out-of-bed before removal (removed in ICU), n (%)": npct(before, len(rm_)),
                     "Mobilised by 24 h (landmark), n (%)": npct(len(mob), len(L)),
                     "Mobilised by 24 h who left the ICU with the catheter in place, n (%)": npct(left, len(mob)),
                     "CIF removal by 72 h, mobilised vs not, %": f"{cif[1][0]} vs {cif[0][0]}",
                     "CIF discharge/death with catheter by 72 h, mobilised vs not, %": f"{cif[1][1]} vs {cif[0][1]}",
                     "Adjusted OR, removal by 72 h": orr,
                     "Cause-specific HR, removal 24-72 h": hr})
    t = pd.DataFrame(rows)
    out(t.set_index("Definition").T.to_string())
    SHEETS["S7_no_commode"] = t


@block("G2. URINE CULTURE RATES WITH ALL FOLLOW-UP DAYS AS THE DENOMINATOR (Table S12, harmonised with Table S20)")
def r_culture_harmonised(mp, allspec, sdum):
    import statsmodels.api as sm
    x = mp[["stay_id", "subject_id", "cath_start", "fu_end"]].merge(allspec, on="subject_id")
    x = x[(x.t >= x.cath_start) & (x.t <= x.fu_end)]
    n = x.groupby("stay_id").micro_specimen_id.nunique()
    m = mp.copy()
    m["n_cult"] = m.stay_id.map(n).fillna(0)
    m["days_fu"] = ((m.fu_end - m.cath_start).dt.total_seconds() / 86400).clip(lower=1 / 24)
    m["days_cab"] = m.time_cab.clip(lower=1 / 24)
    rows = []
    groups = [("Total", m)] + [(f"Sex: {'female' if v else 'male'}", m[m.female == v]) for v in (1, 0)] + \
             [(f"Service: {s}", m[m.svc == s]) for s in ["General surgery", "Cardiac surgery", "Neurosurgery", "Trauma surgery", "Other surgery"]] + \
             [(f"Braden <=12: {v}", m[m.braden_high == v]) for v in (1, 0)] + \
             [(f"Period: {v}", m[m.anchor_year_group == v]) for v in sorted(m.anchor_year_group.dropna().unique())]
    for lab, g in groups:
        k = int(g.n_cult.sum())
        rows.append({"Group": lab, "Patients": sup(len(g)), "Cultures": sup(k),
                     "Follow-up days": f"{g.days_fu.sum():.0f}",
                     "Cultures per 1000 follow-up days (95% CI)": rate_str(k, g.days_fu.sum()),
                     "Previous Table S12 (days at risk for CAB)": rate_str(k, g.days_cab.sum())})
    t = pd.DataFrame(rows)
    out(t.to_string(index=False))
    out(f"  Follow-up days: total {m.days_fu.sum():.0f}; days at risk for CAB (follow-up stops at the first CAB): {m.days_cab.sum():.0f}")
    cv = ["age10", "female", "emergency", "vent24", "braden_high", "periop", "sofa", "period_2014_2016", "period_2017_2022"] + sdum
    mm = m[["n_cult", "days_fu"] + cv].dropna()
    glm = sm.GLM(mm.n_cult, sm.add_constant(mm[cv].astype(float)), family=sm.families.Poisson(),
                 offset=np.log(mm.days_fu)).fit(cov_type="HC0")
    ci = np.exp(glm.conf_int())
    t2 = pd.DataFrame({"Variable": cv, "IRR": np.exp(glm.params[cv]).round(2).values,
                       "lo": ci.loc[cv, 0].round(2).values, "hi": ci.loc[cv, 1].round(2).values,
                       "p": [fmt_p(v) for v in glm.pvalues[cv]]})
    out("  Poisson regression of culture count (offset log follow-up days; robust SE):")
    out(t2.to_string(index=False))
    SHEETS["S12a_harmonised"] = t
    SHEETS["S12b_harmonised"] = t2


# ======================================================================
def run_all(ctx, root):
    mp, full = ctx["mp"], ctx["d"]
    # A  follow-up and catheter exposure
    r_removal_rule(mp)
    r_cab_discharge(mp, full)
    r_prolonged_known(mp, ctx["cv4"])
    t_removal_competing(mp, ctx["cv4"])
    # B  catheter identification and cohort definition
    r_documentation(root, ctx["coh"], ctx["ep_ids"], mp)
    t_triangulation(root, ctx["coh"], ctx["ep_ids"])
    t_verification(mp, ctx["COVS"])
    try:
        flow = []
        ep = output_episodes(root, ctx["coh"])
        d_out = build(root, ctx, ep, flow)
        u_flow(flow, ep)
        u_incidence(ctx, d_out)
        u_cox(ctx, d_out)
        u_agree(ctx, d_out)
    except Exception:
        out("  !! OUTPUT-DEFINED EPISODES FAILED:\n" + traceback.format_exc())
    # C  culture sampling
    r_culture_intensity(mp, ctx["allspec"], ctx["SDUM"])
    t_cultured(mp, ctx["allspec"], ctx["COVS"])
    r_organisms(mp, ctx["cab"])
    t_culture_patterns(mp, ctx["allspec"])
    # D  confounding and model specification
    r_antibiotics_sofa(root, mp, ctx["COVS"])
    t_sofa_mc(root, full, mp, ctx["COVS"], ctx["cv4"])
    r_unadjusted(mp, ctx["COVS"], ctx["cv4"], ctx["SDUM"])
    r_table1(mp)
    # E  nursing care processes
    r_landmark_competing(mp, ctx["base"], ctx["SDUM"])
    r_recath_competing(ctx["rm"])
    r_recath_selection(ctx["rm"], ctx["SDUM"])
    # F  revised figure
    f_figure2(mp, ctx.get("odir", Path(__file__).with_name("results")))
    # G  second-round additions
    r_mob_no_commode(root, mp, ctx["base"], ctx["SDUM"])
    r_culture_harmonised(mp, ctx["allspec"], ctx["SDUM"])
    odir = Path(ctx.get("odir", Path(__file__).with_name("results")))
    odir.mkdir(exist_ok=True)
    (odir / "revision_summary.txt").write_text("\n".join(LOG), encoding="utf-8")
    with pd.ExcelWriter(odir / "revision_tables.xlsx") as xw:
        for k, v in SHEETS.items():
            v.to_excel(xw, k[:31], index=False)
    print(f"\nRevision results: {odir / 'revision_summary.txt'}, {odir / 'revision_tables.xlsx'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", default=str(Path(__file__).with_name("results") / "rev_cache.pkl"))
    ap.add_argument("--only", default="", help="comma-separated block letters to run, e.g. C4,E3,F1 (default: all)")
    a = ap.parse_args()
    with open(a.cache, "rb") as fh:
        ctx = pickle.load(fh)
    if a.only:
        sel = {x.strip().upper() for x in a.only.split(",")}
        mp = ctx["mp"]
        if "C4" in sel:
            t_culture_patterns(mp, ctx["allspec"])
        if "E3" in sel:
            r_recath_selection(ctx["rm"], ctx["SDUM"])
        if "F1" in sel:
            f_figure2(mp, ctx.get("odir", Path(__file__).with_name("results")))
        if "G1" in sel:
            r_mob_no_commode(a.root, mp, ctx["base"], ctx["SDUM"])
        if "G2" in sel:
            r_culture_harmonised(mp, ctx["allspec"], ctx["SDUM"])
        odir = Path(ctx.get("odir", Path(__file__).with_name("results")))
        odir.mkdir(exist_ok=True)
        (odir / "revision_new_blocks.txt").write_text("\n".join(LOG), encoding="utf-8")
        print(f"\nResults: {odir / 'revision_new_blocks.txt'}")
    else:
        run_all(ctx, a.root)
