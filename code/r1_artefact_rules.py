#!/usr/bin/env python3
"""Artefact controls applied to the two rules of the specificity audit themselves (added in v1.1.1; Supplementary S10.8):
the distal rule (mean 8–30 Hz log-power of the distal channels) and the occipital-alpha rule (mean 8–13 Hz log-power of O1/O2/Oz),
under amplitude trimming and EOG regression. Rule definitions are those of the main analysis; the reference median is estimated on
the reference windows of the training folds. The C3/C4 rule is computed alongside only to check against the existing results.
Windows, filters, folds, EOG regression and trimming are those of r1_analyses.py / paper2_strengthen.py, which are not modified.
Usage:
  r1_artefact_rules.py unit <acute|ll|sf> <sub>   → results/paper2_r1/artrules/<dataset>/<sub>.json      (needs the datasets)
  r1_artefact_rules.py summary                    → results/paper2_r1/artrules_summary.json, with per-patient checks against the existing results
"""
import os, sys, json, glob
import numpy as np
import scipy.io as sio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1_analyses as R
from r1_analyses import A, S, T, logp, oos_rule, ci

OUT = os.path.join(R.OUT, 'artrules')
DISTAL = dict(acute=['FP1', 'FP2', 'F7', 'F8', 'T5', 'T6', 'Oz', 'O1', 'O2'], ll=T.FAR, sf=T.FAR)   # same sets as FAR of the main analysis
OCC = ['O1', 'O2', 'Oz']
RULES = ('c34', 'distal', 'occ_alpha')


def feats(U, src='raw'):
    D = U.win((8, 30), 'main', src); names = D['names']; lp = logp(D['X']); lmu = logp(U.win((8, 13), 'main', src)['X'])
    ds = U.ds; far = ci(names, *DISTAL[ds]); occ = ci(names, *OCC); c34 = ci(names, 'C3', 'C4')
    return dict(c34=lp[:, c34], distal=lp[:, far].mean(1), occ_alpha=lmu[:, occ].mean(1)), D['y'], D['grp'], dict(distal=[names[i] for i in far], occ_alpha=[names[i] for i in occ])


def rules_auc(f, y, grp, sel=None):
    if sel is not None:
        y, grp = y[sel], grp[sel]
        if min((y == 1).sum(), (y == 0).sum()) < 10 or len(np.unique(grp)) < 5: return None      # minimum for a subset: ≥10 windows per class and ≥5 trials (first check of r1_analyses.rule_riem)
    return {k: oos_rule(f[k] if sel is None else f[k][sel], y, grp) for k in RULES}


def analyse(U, ds, extra=None):
    U.ds = ds; f, y, grp, chans = feats(U); r = dict(unit=U.uid, channels=chans, main=rules_auc(f, y, grp))
    ptp = np.ptp(U.win((1, 45), 'main')['X'], axis=-1).max(1); r['trim20'] = rules_auc(f, y, grp, ptp <= np.percentile(ptp, 80))
    if isinstance(U, R.ContUnit):                                    # Tianjin: 0.5–40 Hz stage on the continuous run, then per-run regression on the four EOG channels (r1_analyses.ContUnit._sig)
        for src in ('filt', 'eogreg'):
            fs_, ys, gs, _ = feats(U, src); r['src_' + src] = rules_auc(fs_, ys, gs)
    if extra is not None:                                            # acute: 0.5–40 Hz stage with 3-s padding, then per-trial regression on the two EOG channels (as paper2_strengthen.acute_eogreg with EOG_PAD=3)
        for tag, x in extra.items():
            U2 = R.TrialUnit(x, U.fs, U.names, U.specs, uid=U.uid); U2.ds = ds; f2, y2, g2, _ = feats(U2); r['src_' + tag] = rules_auc(f2, y2, g2)
    return r


def acute_sources(sub, pad=3.0):
    f = glob.glob(os.path.join(A.DATA, sub, '*.mat'))[0]; raw_all = sio.loadmat(f)['eeg'][0, 0]['rawdata'].astype(float)
    eog, eeg = raw_all[:, [30, 31], :], raw_all[:, A.EEG_IDX, :]
    e_b = S.filt_pad(eog, 0.5, 40, pad); x_b = S.filt_pad(eeg, 0.5, 40, pad); clean = np.empty_like(x_b)
    for t in range(x_b.shape[0]):
        E = np.c_[e_b[t].T, np.ones(e_b.shape[-1])]; beta = np.linalg.lstsq(E, x_b[t].T, rcond=None)[0]; clean[t] = (x_b[t].T - E @ beta).T
    return dict(filt=x_b, eogreg=clean)


def run_unit(ds, sub):
    os.makedirs(os.path.join(OUT, ds), exist_ok=True); res = []
    for U in R.UNITS[ds](sub):
        res.append(analyse(U, ds, acute_sources(sub) if ds == 'acute' else None))
        print(ds, sub, {k: round(v, 3) for k, v in res[-1]['main'].items()}, flush=True)
    if res: json.dump(dict(sub=sub, dataset=ds, units=res), open(os.path.join(OUT, ds, sub + '.json'), 'w'), indent=1)


def summary():
    import r1_aggregate as G
    ROOT = R.ROOT; out = {}; ok = True
    old = dict(
        ll={s: d['pre']['task_vs_idle'] for s, d in json.load(open(os.path.join(ROOT, 'results', 'tianjin', 'll_raw_full.json'))).items() if 'pre' in d},
        sf={s: d['pre']['AH'] for s, d in json.load(open(os.path.join(ROOT, 'results', 'tianjin', 'sf_restlate_full.json'))).items() if 'pre' in d and 'AH' in d['pre']},
        acute={r['sub']: r for r in json.load(open(os.path.join(ROOT, 'results', 'paper2_strengthen', 'acute_cue.json')))['rows']})
    old_far_acute = {r['sub']: r['rule_far'] for r in json.load(open(os.path.join(ROOT, 'results', 'paper2_followups', 'farref.json')))['cue']['rows']} if os.path.exists(os.path.join(ROOT, 'results', 'paper2_followups', 'farref.json')) else None
    old_eog_acute = {r['sub']: r for r in json.load(open(os.path.join(ROOT, 'results', 'paper2_strengthen', 'acute_eogreg_cue_pad3.json')))['rows']}
    for ds in ('acute', 'll', 'sf'):
        P = {}
        for fn in sorted(glob.glob(os.path.join(OUT, ds, 'sub-*.json'))):
            d = json.load(open(fn))
            if d['sub'] not in G.EXCL[ds]: P[d['sub']] = d['units'][0]
        r1 = {s: json.load(open(os.path.join(R.OUT, ds, s + '.json')))['units'][0] for s in P}
        # ---- checks: per-patient comparison with the existing results
        chk = {}
        chk['subject list vs R1 (missing + extra)'] = float(len(set(P) ^ {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(R.OUT, ds, 'sub-*.json'))} - G.EXCL[ds]))
        chk['main c34 vs R1'] = max(abs(P[s]['main']['c34'] - r1[s]['main']['rule']) for s in P)
        chk['trim20 c34 vs R1'] = max(abs(P[s]['trim20']['c34'] - r1[s]['trim20']['rule']) for s in P if P[s]['trim20'] and r1[s]['trim20'])
        chk['main occ_alpha vs submitted'] = max(abs(P[s]['main']['occ_alpha'] - old[ds][s]['rule_occ_mu']) for s in P)
        if ds == 'acute':
            if old_far_acute: chk['main distal vs submitted'] = max(abs(P[s]['main']['distal'] - old_far_acute[s]) for s in P)
            for tag in ('filt', 'eogreg'): chk[f'{tag} c34 vs submitted (3-s pad)'] = max(abs(P[s]['src_' + tag]['c34'] - old_eog_acute[s][f'rule_c34_{tag}']) for s in P)
        else:
            chk['main distal vs submitted'] = max(abs(P[s]['main']['distal'] - old[ds][s]['rule_far']) for s in P)
            for tag in ('filt', 'eogreg'): chk[f'{tag} c34 vs R1'] = max(abs(P[s]['src_' + tag]['c34'] - r1[s]['src_' + tag]['rule']) for s in P)
        for k, v in chk.items(): print(f'CHECK {ds:5s} n={len(P)} {k:38s} max|diff| = {v:.2e}', 'ok' if v < 1e-9 else 'MISMATCH'); ok &= v < 1e-9
        # ---- summary
        o = dict(n=len(P), channels=next(iter(P.values()))['channels'], mean={}, paired={})
        def col(cond, k): return {s: P[s][cond][k] for s in P if P[s].get(cond)}
        for cond in ('main', 'trim20', 'src_filt', 'src_eogreg'):
            o['mean'][cond] = {k: G.desc(col(cond, k)) for k in ('distal', 'occ_alpha')}
        rows = []
        for k in ('distal', 'occ_alpha'):
            for name, a, b in (('trim20_minus_main', 'trim20', 'main'), ('filt_minus_raw', 'src_filt', 'main'), ('eogreg_minus_filt', 'src_eogreg', 'src_filt')):
                o['paired'][f'{k}:{name}'] = G.paired(col(a, k), col(b, k)); rows.append(f'{k}:{name}')
        for key, ph in zip(rows, G.holm([o['paired'][k]['p'] for k in rows])): o['paired'][key]['p_holm'] = ph
        out[ds] = o
        for k in ('distal', 'occ_alpha'):
            print(f"  {ds} {k:9s} main {o['mean']['main'][k]['mean']:.3f} | trimmed {o['mean']['trim20'][k]['mean']:.3f} | filter only {o['mean']['src_filt'][k]['mean']:.3f} → EOG regression {o['mean']['src_eogreg'][k]['mean']:.3f}"
                  f" (Δ {o['paired'][k + ':eogreg_minus_filt']['mean']:+.3f} [{o['paired'][k + ':eogreg_minus_filt']['ci'][0]:+.3f}, {o['paired'][k + ':eogreg_minus_filt']['ci'][1]:+.3f}], Holm p {o['paired'][k + ':eogreg_minus_filt']['p_holm']:.3g})")
    out['checks_pass'] = bool(ok); json.dump(out, open(os.path.join(R.OUT, 'artrules_summary.json'), 'w'), indent=1)
    print('ARTRULES CHECKS', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    if sys.argv[1] == 'unit': run_unit(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'summary': summary()
