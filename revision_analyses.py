# -*- coding: utf-8 -*-
"""
Revision analyses (Nursing Reports, nursrep-4712257, round 1).

Called at the end of catheter_cab_analysis.py (objects passed in memory), or run on its own from the
cache written by that script, so that a failure here does not require re-reading chartevents:

    python revision_analyses.py --root <path-to-MIMIC-IV> --cache results/rev_cache.pkl

Every block runs inside its own try/except; a failing block prints its error and the rest continue.
All counts below 10 are suppressed with sup().
Output: results/revision_summary.txt and results/revision_tables.xlsx
"""
import argparse
import pickle
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
LOG, SHEETS = [], {}
FOLEY_OUT = 226559   # outputevents: urine output, Foley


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


# ======================================================================
@block("R1. RULE FOR 'REMOVED IN THE ICU' AND END OF FOLLOW-UP FOR CATHETERS <=48 h")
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


@block("R2. CATHETER DOCUMENTATION BY PERIOD AND SERVICE; VALIDATION OF INSERTION TIME (Table S11)")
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


@block("R3. CAB WITH ICU DISCHARGE AS A COMPETING EVENT (Table S4 addition)")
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


@block("R4. PROLONGED CATHETERISATION - PATIENTS WITH KNOWN STATUS AT 48 h (Table S14)")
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


@block("R5. MOBILISATION LANDMARK WITH ICU DISCHARGE AS A COMPETING EVENT (Table S7 addition)")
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


@block("R6. RE-CATHETERISATION WITH ICU DISCHARGE/DEATH AS COMPETING EVENTS (Table S8 addition)")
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


@block("R7. ANTIBIOTICS (time-varying) AND FOUR-COMPONENT SOFA (Table S6 addition)")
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


@block("R8. URINE CULTURE SAMPLING PER 1000 CATHETER-DAYS (Table S12)")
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


@block("R9. ORGANISMS AT FIRST CAB (Table S3 addition)")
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


@block("R10. UNADJUSTED ESTIMATES (Table S13)")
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


@block("R11. TABLE 1 CHECKS: p VALUES FOR CATEGORICAL BLOCKS AND MERGED CATEGORIES")
def r_table1(mp):
    rows = []
    for lab, col in [("Surgical service", "svc"), ("ICU type", "icu_type"), ("Calendar period (3 groups)", "period3")]:
        m = mp.copy()
        m["period3"] = m.anchor_year_group.replace({"2017 - 2019": "2017 - 2022", "2020 - 2022": "2017 - 2022"})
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


# ======================================================================
def run_all(ctx, root):
    mp, full = ctx["mp"], ctx["d"]
    r_removal_rule(mp)
    r_documentation(root, ctx["coh"], ctx["ep_ids"], mp)
    r_cab_discharge(mp, full)
    r_prolonged_known(mp, ctx["cv4"])
    r_landmark_competing(mp, ctx["base"], ctx["SDUM"])
    r_recath_competing(ctx["rm"])
    r_antibiotics_sofa(root, mp, ctx["COVS"])
    r_culture_intensity(mp, ctx["allspec"], ctx["SDUM"])
    r_organisms(mp, ctx["cab"])
    r_unadjusted(mp, ctx["COVS"], ctx["cv4"], ctx["SDUM"])
    r_table1(mp)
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
    a = ap.parse_args()
    with open(a.cache, "rb") as fh:
        ctx = pickle.load(fh)
    run_all(ctx, a.root)
