#!/usr/bin/env python3
"""Analyses added in revision (v1.1.0): equal tuning budget, late MI windows, alternative reference window, window-position contrast, label permutation, operating points, artefact controls, central-beta profile. See README, section "Analyses added in revision".
用法:
  r1_analyses.py list <acute|chronic|ll|sf>            列出患者
  r1_analyses.py unit <dataset> <sub>                  逐患者跑全部单元内分析 → results/paper2_r1/<dataset>/<sub>.json + .npz
原有脚本一律不改;本脚本只读数据、只写 results/paper2_r1/。
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
os.environ['LL_SRC'] = 'raw'
import glob, json, sys, warnings
import numpy as np
import scipy.io as sio
from scipy.signal import butter, iirnotch, lfilter
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stroke_mi_vs_rest as A
import stroke_chronic_mi_vs_rest as C
import paper2_strengthen as S
import tianjin_analysis as T
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'paper2_r1')
ACUTE_NAMES = 'FP1 FP2 Fz F3 F4 F7 F8 FCz FC3 FC4 FT7 FT8 Cz C3 C4 T3 T4 CP3 CP4 TP7 TP8 Pz P3 P4 T5 T6 Oz O1 O2'.split()
CHRONIC_NAMES = 'FC3 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP4'.split()
BANDS5 = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
RIEM_C = [0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
NPERM = 20


def logp(X): return np.log(X.var(-1) + 1e-30)
def rule(f, ref): return -(f - ref).min(1)
def auc(y, s): return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float('nan')
def folds_of(grp, n=5, seed=0): return list(A.trial_folds(grp, n_splits=n, seed=seed))
def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s); return float(thr[np.argmax(tpr - fpr)])


# ====================================================================== 数据单元
class TrialUnit:
    """按试次存储的数据(急性、慢性):x (试次, 导联, 采样点);滤波=陷波+2 阶带通,因果,前补 1 s 镜像(与原稿相同)。"""
    def __init__(self, x, fs, names, specs, hand=None, uid='', uv=True):
        self.x, self.fs, self.names, self.specs, self.hand, self.uid, self.uv = x, fs, list(names), specs, hand, uid, uv
        self.win_n = int(1.5 * fs); self._c = {}; self.n_trials = x.shape[0]

    def filt(self, lo, hi, src='raw'):
        k = (lo, hi, src)
        if k not in self._c:
            x = self.x if src == 'raw' else self._src(src)
            bn, an = iirnotch(50, 30, self.fs); b, a = butter(2, [lo / (self.fs / 2), hi / (self.fs / 2)], btype='band'); pad = self.fs
            xp = np.concatenate([x[:, :, pad:0:-1], x], axis=-1)
            self._c = {k: lfilter(b, a, lfilter(bn, an, xp, axis=-1), axis=-1)[:, :, pad:]}      # 只缓存最近一个,省内存
        return self._c[k]

    def _src(self, src):
        if src == 'pre_pad1': return S.filt_pad(self.x, 0.5, 40, 1.0)
        if src == 'pre_pad3': return S.filt_pad(self.x, 0.5, 40, 3.0)
        raise KeyError(src)

    def win(self, band, spec, src='raw'):
        xf = self.filt(band[0], band[1], src); n = xf.shape[0]; Xs, ys, gs, ps, tw = [], [], [], [], []
        for pi, (cls, start) in enumerate(self.specs[spec] if isinstance(spec, str) else spec):
            s0 = int(round(start * self.fs)); Xs.append(xf[:, :, s0:s0 + self.win_n]); ys.append(np.full(n, cls)); gs.append(np.arange(n)); ps.append(np.full(n, pi)); tw.append(np.full(n, float(start)))
        D = dict(X=np.concatenate(Xs), y=np.concatenate(ys).astype(int), grp=np.concatenate(gs), pos=np.concatenate(ps), tw=np.concatenate(tw), names=self.names)
        if self.hand is not None: D['hand'] = self.hand[D['grp']]
        return D


class ContUnit:
    """连续记录的数据(天津两套,首次评估):runs = [dict(eeg (导联, T) µV, eog (4, T), trials=[(t_a, t_b, tag)])];滤波=整段因果陷波+带通(与原稿相同)。"""
    def __init__(self, runs, names, specs, anchors, tfilters, uid=''):
        self.runs, self.names0, self.specs, self.anchors, self.tf, self.uid = runs, list(names), specs, anchors, tfilters, uid
        self.fs = T.FS; self.uv = True; self._c = {}; self.hand = None
        self.n_trials = sum(len(r['trials']) for r in runs)
        X = self._win((8, 30), 'main', 'raw')['X']; self.keep = np.where(X.std(-1).mean(0) > 0)[0]      # 剔除断线(零方差)导联,同原稿 drop_flat
        self.names = [self.names0[i] for i in self.keep]

    def _sig(self, ri, band, src):
        k = (ri, band, src)
        if k not in self._c:
            if len(self._c) > 2 * len(self.runs): self._c = {}
            r = self.runs[ri]
            if src == 'raw': base = r['eeg']
            else:
                if ('pre', ri) not in r:
                    eb = T.filt(r['eeg'], 0.5, 40); ob = T.filt(r['eog'], 0.5, 40); ok = np.isfinite(eb).all(0) & np.isfinite(ob).all(0)
                    E = np.c_[ob.T, np.ones(ob.shape[1])]; beta = np.linalg.lstsq(E[ok], eb.T[ok], rcond=None)[0]
                    r[('pre', ri)] = (eb, (eb.T - E @ beta).T)
                base = r[('pre', ri)][0 if src == 'filt' else 1]
            self._c[k] = T.filt(base, band[0], band[1])
        return self._c[k]

    def _win(self, band, spec, src):
        Xs, ys, gs, ps, tw = [], [], [], [], []; goff = 0; pi = 0
        entries = self.specs[spec] if isinstance(spec, str) else spec
        for ri, r in enumerate(self.runs):
            sig = self._sig(ri, tuple(band), src); tr = r['trials']
            for ei, (cls, anchor, offs, tfl) in enumerate(entries):
                sel = [i for i, t in enumerate(tr) if self.tf[tfl](t)]
                if not sel: continue
                on = np.array([tr[i][self.anchors[anchor]] for i in sel])
                W, G, Tt = [], [], []
                for j, t in enumerate(on):
                    for o in offs:
                        s0 = int(round((t + o) * self.fs))
                        if s0 + T.WIN > sig.shape[1]: continue
                        w = sig[:, s0:s0 + T.WIN]
                        if not np.isfinite(w).all(): continue
                        W.append(w); G.append(sel[j] + goff); Tt.append(o); ps.append(ei * 10 + offs.index(o))
                if W: Xs.append(np.stack(W)); ys.append(np.full(len(W), cls)); gs.append(np.array(G)); tw.append(np.array(Tt))
            goff += len(tr)
        return dict(X=np.concatenate(Xs), y=np.concatenate(ys).astype(int), grp=np.concatenate(gs), pos=np.array(ps), tw=np.concatenate(tw))

    def win(self, band, spec, src='raw'):
        D = self._win(band, spec, src); D['X'] = D['X'][:, self.keep]; D['names'] = self.names; return D


def units_acute(sub):
    f = glob.glob(os.path.join(A.DATA, sub, '*.mat'))[0]; m = sio.loadmat(f)['eeg'][0, 0]
    raw = m['rawdata'].astype(float)[:, A.EEG_IDX, :]; lab = m['label'].ravel().astype(int)
    specs = dict(main=[(1, 2.5), (1, 4.0), (0, 0.25)], late=[(1, 4.0), (0, 0.25)], predef=[(1, 2.5), (1, 4.0), (0, 0.5)], pseudo=[(1, 4.0), (0, 2.5)])
    yield TrialUnit(raw, 500, ACUTE_NAMES, specs, hand=lab, uid=sub)


def units_chronic(sub):
    specs = dict(main=[(1, 10.0), (1, 11.5), (0, 0.5)], late=[(1, 11.5), (0, 0.5)], predef=[(1, 10.0), (1, 11.5), (0, 7.5)], pseudo=[(1, 3.0), (0, 0.5)])
    for sdir in sorted(glob.glob(os.path.join(C.DATA, sub, 'ses-*'))):
        x, lb = S.load_session_lab(sdir)
        if x is None or x.shape[0] < 10: continue
        yield TrialUnit(x, 256, CHRONIC_NAMES, specs, hand=lb, uid=os.path.basename(sdir), uv=False)


def _load_runs(files, trial_fn):
    import mne
    runs, names = [], None
    for f in files:
        raw = mne.io.read_raw_eeglab(f, preload=True, uint16_codec='latin1')
        if raw.info['sfreq'] != T.FS: raw.resample(T.FS)
        na = raw.ch_names; data = raw.get_data() * 1e6
        ei = [i for i, n in enumerate(na) if n not in ('ECG', 'HEOR', 'HEOL', 'VEOU', 'VEOL')]; oi = [na.index(n) for n in ('HEOR', 'HEOL', 'VEOU', 'VEOL') if n in na]
        tr = trial_fn(raw.annotations.onset, raw.annotations.description)
        if not tr: continue
        names = [na[i] for i in ei]; runs.append(dict(eeg=data[ei], eog=data[oi], trials=tr))
    return runs, names


def units_sf(sub):
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'stroke_tj_sixthfinger', 'sourcedata', sub, 'pre', '*_original.set')))
    if not files: return
    runs, names = _load_runs(files, T.sf_trials)
    specs = dict(main=[(0, 'rest', [4.0, 5.5], 'all'), (1, 'mi', [1.0, 2.5], 'AH')], late=[(0, 'rest', [4.0, 5.5], 'all'), (1, 'mi', [2.5, 4.0], 'AH')],
                 predef=[(0, 'rest', [5.5], 'all'), (1, 'mi', [1.0, 2.5], 'AH')], pseudo=[(0, 'rest', [4.0], 'all'), (1, 'rest', [5.5], 'all')],
                 limb2=[(0, 'rest', [4.0, 5.5], 'all'), (1, 'mi', [1.0, 2.5], 'SF')])
    yield ContUnit(runs, names, specs, dict(rest=0, mi=1), dict(all=lambda t: True, AH=lambda t: t[2] == 2, SF=lambda t: t[2] == 3), uid='pre')


def units_ll(sub):
    files = T.ll_sessions(sub).get(('pre', 'MI'))
    if not files: return
    runs, names = _load_runs(files, T.ll_trials)
    specs = dict(main=[(1, 'task', [0.5, 2.0], 'mi'), (0, 'task', [0.5, 2.0], 'idle')], late=[(1, 'task', [2.0, 3.5], 'mi'), (0, 'task', [2.0, 3.5], 'idle')],
                 predef=[(1, 'task', [0.5, 2.0], 'mi'), (0, 'fix', [1.5], 'mi')], pseudo=[(1, 'task', [2.0], 'idle'), (0, 'task', [0.5], 'idle')])
    yield ContUnit(runs, names, specs, dict(fix=0, task=1), dict(all=lambda t: True, mi=lambda t: bool(t[2]), idle=lambda t: not t[2]), uid='pre')


UNITS = dict(acute=units_acute, chronic=units_chronic, sf=units_sf, ll=units_ll)
HF_CH = dict(acute=['FT7', 'FT8', 'T3', 'T4', 'TP7', 'TP8'], sf=['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8'], ll=['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8'], chronic=CHRONIC_NAMES)


def list_subs(ds):
    if ds == 'acute': return sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(A.DATA, 'sub-*', '*.mat')))
    if ds == 'chronic': return sorted(os.path.basename(d) for d in glob.glob(os.path.join(C.DATA, 'sub-*')))
    base = os.path.join(ROOT, 'data', 'stroke_tj_sixthfinger' if ds == 'sf' else 'stroke_tj_lowerlimb', 'sourcedata')
    return sorted(x for x in os.listdir(base) if x.startswith('sub-'))


# ====================================================================== 检测器
def ci(names, *want): return [names.index(n) for n in want if n in names]


def riem_Z(cov, tr, te):
    ts = TangentSpace(metric='riemann').fit(cov[tr]); sc = StandardScaler().fit(ts.transform(cov[tr]))
    return sc.transform(ts.transform(cov[tr])), sc.transform(ts.transform(cov[te]))


def csp_full(e, y):
    c = np.einsum('ict,idt->icd', e, e); c = c / np.trace(c, axis1=1, axis2=2)[:, None, None]
    c1, c2 = c[y == 1].mean(0), c[y == 0].mean(0)
    c1 = c1 + 1e-6 * np.trace(c1) / c1.shape[0] * np.eye(c1.shape[0]); c2 = c2 + 1e-6 * np.trace(c2) / c2.shape[0] * np.eye(c2.shape[0])
    d, u = np.linalg.eigh(c1 + c2); p = (u / np.sqrt(d)).T; d1, u1 = np.linalg.eigh(p @ c1 @ p.T)
    return (u1[:, np.argsort(d1)[::-1]]).T @ p
def csp_sel(w, m): return np.vstack([w[:m], w[-m:]])
def mk_lda(shrink): return LDA(solver='lsqr', shrinkage='auto') if shrink else LDA()


def thr_metrics(y, score, thr_by_fold, folds, grp, tw):
    """既定阈值(只由训练折给出)下的灵敏度/特异度/平衡准确率;窗级延迟:想象试次中首个想象窗即检出 / 任一想象窗检出的比例。"""
    pred = np.zeros(len(y), int)
    for (tr, te), th in zip(folds, thr_by_fold): pred[te] = score[te] >= th
    se = float(pred[y == 1].mean()); sp = float(1 - pred[y == 0].mean()); r = dict(sens=se, spec=sp, bacc=(se + sp) / 2)
    mi = y == 1; first, anyw = [], []
    for g in np.unique(grp[mi]):
        k = np.where(mi & (grp == g))[0]
        if len(k) < 2: continue
        k = k[np.argsort(tw[k])]; first.append(pred[k[0]]); anyw.append(pred[k].max())
    if first: r['mi_trials_first_window'] = float(np.mean(first)); r['mi_trials_any_window'] = float(np.mean(anyw))
    return r


def det4(D, with_thr=False, fl=None):
    """四种检测器在给定窗集合上的样本外 AUC(同一试次分折);with_thr 时另给既定阈值指标。"""
    X, y, grp, names = D['X'], D['y'], D['grp'], D['names']; fl = fl or folds_of(grp); lp = logp(X); f = lp[:, ci(names, 'C3', 'C4')]; cov = Covariances(estimator='oas').transform(X.astype(float))
    sc = {k: np.zeros(len(y)) for k in ('rule', 'lda', 'csp', 'riem')}; th = {k: [] for k in ('rule', 'rule_restq')}
    for tr, te in fl:
        ref = np.median(f[tr][y[tr] == 0], 0); sc['rule'][te] = rule(f[te], ref); s_tr = rule(f[tr], ref)
        th['rule'].append(youden(y[tr], s_tr)); th['rule_restq'].append(float(np.percentile(s_tr[y[tr] == 0], 80)))
        sc['lda'][te] = LDA().fit(f[tr], y[tr]).decision_function(f[te])
        w = csp_sel(csp_full(X[tr], y[tr]), 2); sc['csp'][te] = LDA().fit(C.csp_feat(X[tr], w), y[tr]).decision_function(C.csp_feat(X[te], w))
        Ztr, Zte = riem_Z(cov, tr, te); sc['riem'][te] = LogisticRegression(max_iter=1000).fit(Ztr, y[tr]).decision_function(Zte)
    r = {k: auc(y, v) for k, v in sc.items()}
    r['n_mi'] = int((y == 1).sum()); r['n_ref'] = int((y == 0).sum())
    if with_thr:
        for k in th: r['thr_' + k] = thr_metrics(y, sc['rule' if k.startswith('rule') else k], th[k], fl, grp, D['tw'])
    return r, cov, fl, sc


def tuned(D, cov, fl, bandf):
    """A1 同等调参预算:三种训练法各 6 个候选配置,训练折内按试次 3 折选(嵌套)。bandf: {频带名: (窗, 2) C3/C4 对数功率}。"""
    X, y, grp = D['X'], D['y'], D['grp']; sc = {k: np.zeros(len(y)) for k in ('lda', 'csp', 'riem')}; chosen = {k: [] for k in sc}
    thr_def = {k: [] for k in sc}                                              # 默认配置在训练折内层样本外分数上的约登阈值(供 A5)
    cfg_lda = [(b, s) for b in ('8-30', 'mu', 'beta') for s in (0, 1)]; cfg_csp = [(m, s) for m in (1, 2, 3) for s in (0, 1)]
    for tr, te in fl:
        inner = folds_of(grp[tr], n=3, seed=1); yt = y[tr]
        p = {('lda', c): np.zeros(len(tr)) for c in cfg_lda}; p.update({('csp', c): np.zeros(len(tr)) for c in cfg_csp}); p.update({('riem', c): np.zeros(len(tr)) for c in RIEM_C})
        for a, b in inner:
            ia, ib = tr[a], tr[b]
            for c in cfg_lda: p[('lda', c)][b] = mk_lda(c[1]).fit(bandf[c[0]][ia], y[ia]).decision_function(bandf[c[0]][ib])
            wf = csp_full(X[ia], y[ia])
            for m in (1, 2, 3):
                w = csp_sel(wf, m); fa, fb = C.csp_feat(X[ia], w), C.csp_feat(X[ib], w)
                for s in (0, 1): p[('csp', (m, s))][b] = mk_lda(s).fit(fa, y[ia]).decision_function(fb)
            Za, Zb = riem_Z(cov, ia, ib)
            for c in RIEM_C: p[('riem', c)][b] = LogisticRegression(C=c, max_iter=1000).fit(Za, y[ia]).decision_function(Zb)
        for kind, c in (('lda', ('8-30', 0)), ('csp', (2, 0)), ('riem', 1.0)): thr_def[kind].append(youden(yt, p[(kind, c)]))
        best = {}
        for kind, cfgs in (('lda', cfg_lda), ('csp', cfg_csp), ('riem', RIEM_C)):
            best[kind] = cfgs[int(np.argmax([auc(yt, p[(kind, c)]) for c in cfgs]))]; chosen[kind].append(str(best[kind]))
        b_, s_ = best['lda']; sc['lda'][te] = mk_lda(s_).fit(bandf[b_][tr], yt).decision_function(bandf[b_][te])
        m_, s_ = best['csp']; w = csp_sel(csp_full(X[tr], yt), m_); sc['csp'][te] = mk_lda(s_).fit(C.csp_feat(X[tr], w), yt).decision_function(C.csp_feat(X[te], w))
        Ztr, Zte = riem_Z(cov, tr, te); sc['riem'][te] = LogisticRegression(C=best['riem'], max_iter=1000).fit(Ztr, yt).decision_function(Zte)
    r = {k + '_tuned': auc(y, v) for k, v in sc.items()}; r['chosen'] = chosen; return r, thr_def


def rule_riem(D, sel=None):
    X, y, grp = D['X'], D['y'], D['grp']
    if sel is not None: X, y, grp = X[sel], y[sel], grp[sel]
    if min((y == 1).sum(), (y == 0).sum()) < 10 or len(np.unique(grp)) < 5: return None
    f = logp(X)[:, ci(D['names'], 'C3', 'C4')]; cov = Covariances(estimator='oas').transform(X.astype(float)); s1, s2 = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in folds_of(grp):
        if len(set(y[tr])) < 2: return None
        s1[te] = rule(f[te], np.median(f[tr][y[tr] == 0], 0)); Ztr, Zte = riem_Z(cov, tr, te); s2[te] = LogisticRegression(max_iter=1000).fit(Ztr, y[tr]).decision_function(Zte)
    return dict(rule=auc(y, s1), riem=auc(y, s2), n=int(len(y)))


def evoked_removed(D, fl):
    """减去训练折内各窗位的平均波形(锁相成分),再算规则与黎曼。"""
    X, y, pos = D['X'], D['y'], D['pos']; s1, s2 = np.zeros(len(y)), np.zeros(len(y)); c = ci(D['names'], 'C3', 'C4')
    for tr, te in fl:
        Xa, Xb = X[tr].copy(), X[te].copy()
        for p in np.unique(pos):
            m = X[tr][pos[tr] == p].mean(0) if (pos[tr] == p).any() else 0; Xa[pos[tr] == p] -= m; Xb[pos[te] == p] -= m
        fa, fb = logp(Xa)[:, c], logp(Xb)[:, c]; s1[te] = rule(fb, np.median(fa[y[tr] == 0], 0))
        cv = Covariances(estimator='oas'); ca, cb = cv.transform(Xa), cv.transform(Xb); ts = TangentSpace(metric='riemann').fit(ca); scl = StandardScaler().fit(ts.transform(ca))
        s2[te] = LogisticRegression(max_iter=1000).fit(scl.transform(ts.transform(ca)), y[tr]).decision_function(scl.transform(ts.transform(cb)))
    return dict(rule=auc(y, s1), riem=auc(y, s2))


def permutation(D, cov, fl, f, seed):
    y = D['y']; rng = np.random.default_rng(seed); Z = [riem_Z(cov, tr, te) for tr, te in fl]; a1, a2 = [], []
    for _ in range(NPERM):
        yp = rng.permutation(y); s1, s2 = np.zeros(len(y)), np.zeros(len(y)); ok = True
        for (tr, te), (Ztr, Zte) in zip(fl, Z):
            if len(set(yp[tr])) < 2: ok = False; break
            s1[te] = rule(f[te], np.median(f[tr][yp[tr] == 0], 0)); s2[te] = LogisticRegression(max_iter=1000).fit(Ztr, yp[tr]).decision_function(Zte)
        if ok: a1.append(auc(yp, s1)); a2.append(auc(yp, s2))
    return dict(rule_perm_mean=float(np.mean(a1)), riem_perm_mean=float(np.mean(a2)), n_perm=len(a1))


def oos_rule(f, y, grp):
    if f.ndim == 1: f = f[:, None]
    s = np.zeros(len(y))
    for tr, te in folds_of(grp): s[te] = rule(f[te], np.median(f[tr][y[tr] == 0], 0))
    return auc(y, s)
def cv_lda(f, y, grp):
    s = np.zeros(len(y))
    for tr, te in folds_of(grp): s[te] = LDA().fit(f[tr], y[tr]).decision_function(f[te])
    return auc(y, s)


def increment(mu, be, y, grp, names, sel=None):
    """中央 beta 在枕区 alpha 之上的 LDA 增量(及各自的规则 AUC)。"""
    occ = ci(names, 'O1', 'O2', 'Oz'); c = ci(names, 'C3', 'C4')
    if sel is not None: mu, be, y, grp = mu[sel], be[sel], y[sel], grp[sel]
    if min((y == 1).sum(), (y == 0).sum()) < 10: return None
    r = dict(rule_c34_beta=oos_rule(be[:, c], y, grp), rule_c34_mu=oos_rule(mu[:, c], y, grp), n_mi=int((y == 1).sum()), n_ref=int((y == 0).sum()))
    if occ:
        oa = mu[:, occ].mean(1, keepdims=True); r['lda_occ_mu'] = cv_lda(oa, y, grp); r['lda_occ_mu_c34_beta'] = cv_lda(np.c_[oa, be[:, c]], y, grp); r['increment'] = r['lda_occ_mu_c34_beta'] - r['lda_occ_mu']
    return r


# ====================================================================== 单元内全部分析
def analyse_unit(U, ds, seed):
    r = dict(unit=U.uid, n_trials=int(U.n_trials)); names = U.names; c34 = ci(names, 'C3', 'C4')
    D = U.win((8, 30), 'main'); y, grp = D['y'], D['grp']
    r['main'], cov, fl, sc = det4(D, with_thr=True); lp = logp(D['X']); f = lp[:, c34]
    mu = logp(U.win((8, 13), 'main')['X']); be = logp(U.win((13, 30), 'main')['X'])
    r['tuned'], thr_def = tuned(D, cov, fl, {'8-30': f, 'mu': mu[:, c34], 'beta': be[:, c34]})           # A1
    for k in thr_def: r['main']['thr_' + k] = thr_metrics(y, sc[k], thr_def[k], fl, grp, D['tw'])          # A5:训练法阈值=训练折内层样本外约登
    r['false_triggers_per_min_rough'] = {k[4:]: (1 - v['spec']) * 40.0 for k, v in r['main'].items() if k.startswith('thr_')}
    # The "subtract the class-position mean waveform" variant of A3 was withdrawn (subtracting means by window position is subtracting by class and itself creates separability); it is no longer computed (v1.1.1), and the key evoked_removed in the stored per-patient JSON files is not used by any summary
    r['perm'] = permutation(D, cov, fl, f, seed)                                                         # A6a
    for spec in ('late', 'predef', 'pseudo'): r[spec] = det4(U.win((8, 30), spec))[0]                   # A3 / A4 / A6b
    # A7 伪迹对照
    hf = logp(U.win((55, 95), 'main')['X'])[:, ci(names, *HF_CH[ds])].mean(1); r['hf_rule'] = oos_rule(hf, y, grp); r['hf_mi_minus_ref'] = float(np.median(hf[y == 1]) - np.median(hf[y == 0]))
    ptp = np.ptp(U.win((1, 45), 'main')['X'], axis=-1).max(1); r['ptp_median'] = float(np.median(ptp))
    r['trim20'] = rule_riem(D, ptp <= np.percentile(ptp, 80))
    if U.uv: r['ptp150'] = rule_riem(D, ptp <= 150.0); r['ptp150_kept'] = float((ptp <= 150.0).mean())
    if isinstance(U, ContUnit):
        for src in ('filt', 'eogreg'): r['src_' + src] = rule_riem(U.win((8, 30), 'main', src))
    # A8 画像
    r['increment_all'] = increment(mu, be, y, grp, names)
    if U.hand is not None:
        for h, nm in ((1, 'left'), (2, 'right')): r['increment_' + nm] = increment(mu, be, y, grp, names, D['hand'] == h)
    if 'limb2' in U.specs:
        y2 = U.win((8, 13), 'limb2'); mu2 = logp(y2['X']); be2 = logp(U.win((13, 30), 'limb2')['X']); r['increment_limb2'] = increment(mu2, be2, y2['y'], y2['grp'], names)
    r['beta_by_channel'] = {n: oos_rule(be[:, i], y, grp) for i, n in enumerate(names)}
    occ = ci(names, 'O1', 'O2', 'Oz'); r['band_profile'] = {}
    for lo, hi in BANDS5:
        b = be if (lo, hi) == (13, 30) else logp(U.win((lo, hi), 'main')['X'])
        r['band_profile'][f'{lo}-{hi}'] = dict(c34=oos_rule(b[:, c34], y, grp), occ=oos_rule(b[:, occ].mean(1), y, grp) if occ else None)
    # 急性:瞬态条件下参考窗后移 + 瞬态特征描述
    if ds == 'acute':
        tr_ = {}
        for src in ('raw', 'pre_pad1', 'pre_pad3'):
            for spec in ('main', 'predef'): tr_[f'{src}_{spec}'] = rule_riem(U.win((8, 30), spec, src))
        x1, x3 = S.filt_pad(U.x, 0.5, 40, 1.0), S.filt_pad(U.x, 0.5, 40, 3.0); fs = U.fs
        def lr(t0): s0 = int(t0 * fs); return float(np.median(np.log(x1[:, :, s0:s0 + U.win_n].var(-1)) - np.log(x3[:, :, s0:s0 + U.win_n].var(-1))))
        tr_['logvar_pad1_minus_pad3'] = {'ref_0.25': lr(0.25), 'ref_0.5': lr(0.5), 'mi_2.5': lr(2.5), 'mi_4.0': lr(4.0)}
        r['transient'] = tr_
    save = dict(cov=cov.astype(np.float32), y=y, grp=grp, f=f, lp_c3=lp[:, c34[0]], lp_c4=lp[:, c34[1]], names=np.array(names))
    if U.hand is not None: save['hand'] = D['hand']
    return r, save


def run_unit(ds, sub):
    out_d = os.path.join(OUT, ds); os.makedirs(out_d, exist_ok=True); res, saves = [], {}
    for ui, U in enumerate(UNITS[ds](sub)):
        r, sv = analyse_unit(U, ds, seed=abs(hash((ds, sub, ui))) % (2 ** 31) if False else ui + 1000 * int(sub.split('-')[1]))
        res.append(r); saves.update({f'u{ui}_{k}': v for k, v in sv.items()})
        print(ds, sub, U.uid, 'rule', round(r['main']['rule'], 3), 'riem', round(r['main']['riem'], 3), 'tuned', round(r['tuned']['riem_tuned'], 3), flush=True)
    if not res: print(ds, sub, 'no data'); return
    json.dump(dict(sub=sub, dataset=ds, units=res), open(os.path.join(out_d, sub + '.json'), 'w'), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(out_d, sub + '.npz'), n_units=len(res), **saves)


if __name__ == '__main__':
    if sys.argv[1] == 'list': print('\n'.join(list_subs(sys.argv[2])))
    elif sys.argv[1] == 'unit': run_unit(sys.argv[2], sys.argv[3])
