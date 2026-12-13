#!/usr/bin/env python3
"""Analyses added in revision (v1.1.0, extended in v1.1.1): aggregate results/paper2_r1/<dataset>/*.json → summary.json + docs/r1_stats.md.
子命令:
  regress   A0 载入回归(新结果 vs 原稿结果文件,逐患者)
  summary   逐数据集患者级均值、自助法 95% 区间、配对差、Wilcoxon(患者为单位)
  loso      A2 留一患者(读 .npz;较慢)
  power     A9 偏侧化功效(解析 + 注入)
患者为统计单位;慢性每位患者先对会话取均值。主口径剔除同原稿(results/exclusions.json)。
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import glob, json, sys, warnings
import numpy as np
from scipy import stats
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R1 = os.path.join(ROOT, 'results', 'paper2_r1')
EXCL = dict(ll={'sub-23', 'sub-24'}, sf={'sub-21', 'sub-22'}, acute=set(), chronic=set())
DS = ['acute', 'chronic', 'll', 'sf']; DSN = dict(acute='Acute', chronic='Chronic', ll='Lower-limb', sf='Paretic-hand')


def load(ds):
    out = {}
    for f in sorted(glob.glob(os.path.join(R1, ds, 'sub-*.json'))):
        d = json.load(open(f))
        if d['sub'] not in EXCL[ds]: out[d['sub']] = d['units']
    return out


def get(u, path):
    for k in path.split('.'):
        if u is None or k not in u: return None
        u = u[k]
    return u


def pv(P, path, weights=False):
    """逐患者值:单元(会话)均值;缺失单元跳过。"""
    v = {}
    for s, U in P.items():
        x = [(get(u, path), u['n_trials']) for u in U]; x = [(a, w) for a, w in x if a is not None and np.isfinite(a)]
        if x: v[s] = float(np.average([a for a, _ in x], weights=[w for _, w in x] if weights else None))
    return v


def boot(x, B=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def signed_rank_exact(d):
    """符号秩检验的精确双侧 p(零差已剔除):绝对差取平均秩,对全部符号翻转的分布做动态规划(秩×2 取整),有并列时也精确。
    p = min(1, 2·min(P(W+ ≤ w), P(W+ ≥ w)));无并列时与 SciPy 的 exact 相同。"""
    d = np.asarray(d, float); r2 = np.rint(2 * stats.rankdata(np.abs(d))).astype(int); w = int(r2[d > 0].sum()); cnt = np.zeros(int(r2.sum()) + 1); cnt[0] = 1.0
    for k in r2:
        new = cnt.copy(); new[k:] += cnt[:len(cnt) - k]; cnt = new
    cnt /= cnt.sum(); return float(min(1.0, 2 * min(cnt[:w + 1].sum(), cnt[w:].sum())))


def wil(d):
    """Wilcoxon 符号秩:差值先舍入到 12 位小数再判零(浮点 ±1e-16 不算涨跌);非零差 ≤25 用并列秩下也精确的分布,更多用正态近似。"""
    d = np.round(np.asarray(d, float), 12); d = d[d != 0]
    if len(d) < 6: return None
    return signed_rank_exact(d) if len(d) <= 25 else float(stats.wilcoxon(d, method='approx').pvalue)


def desc(v):
    x = np.array(list(v.values()), float)
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)), ci=boot(x), n_gt_07=int((x > 0.7).sum()))


def paired(a, b):
    k = sorted(set(a) & set(b)); d = np.round(np.array([a[s] - b[s] for s in k]), 12)
    return dict(n=int(len(k)), mean=float(d.mean()), ci=boot(d), up=int((d > 0).sum()), down=int((d < 0).sum()), p=wil(d), sd=float(d.std(ddof=1)))


def vs_half(v):
    x = np.array(list(v.values()), float) - 0.5; return dict(n=int(len(x)), mean=float(x.mean() + 0.5), ci=[c + 0.5 for c in boot(x)], p=wil(x))


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]; o = sorted(idx, key=lambda i: ps[i]); adj = [None] * len(ps); run = 0
    for r, i in enumerate(o): run = max(run, min(1.0, ps[i] * (len(o) - r))); adj[i] = run
    return adj


# ---------------------------------------------------------------------- A0
def regress():
    old = {}
    o = json.load(open(os.path.join(ROOT, 'results', 'paper2_strengthen', 'acute_cue.json')))['rows']; old['acute'] = {r['sub']: (r['rule_c34'], r['riem_ts_lr']) for r in o}
    o = json.load(open(os.path.join(ROOT, 'results', 'paper2_strengthen', 'chronic.json')))['rows']; old['chronic'] = {r['sub']: (r['rule_c34'], r['riem_ts_lr']) for r in o}
    o = json.load(open(os.path.join(ROOT, 'results', 'tianjin', 'll_raw_full.json'))); old['ll'] = {s: (d['pre']['task_vs_idle']['rule_c34'], d['pre']['task_vs_idle']['riem_ts_lr']) for s, d in o.items() if 'pre' in d}
    o = json.load(open(os.path.join(ROOT, 'results', 'tianjin', 'sf_restlate_full.json'))); old['sf'] = {s: (d['pre']['AH']['rule_c34'], d['pre']['AH']['riem_ts_lr']) for s, d in o.items() if 'pre' in d and 'AH' in d['pre']}
    ok = True
    for ds in DS:
        EX = EXCL[ds]; EXCL[ds] = set(); P = load(ds); EXCL[ds] = EX
        a, b = pv(P, 'main.rule'), pv(P, 'main.riem'); miss = sorted(set(old[ds]) - set(a)); extra = sorted(set(a) - set(old[ds]))
        dmax = max(max(abs(a[s] - old[ds][s][0]), abs(b[s] - old[ds][s][1])) for s in a if s in old[ds])
        print(f'{ds}: n_new={len(a)} n_old={len(old[ds])} missing={miss} extra={extra} max|diff|={dmax:.2e}'); ok &= (dmax < 1e-9 and not miss and not extra)
    print('A0 REGRESSION', 'PASS' if ok else 'FAIL'); return bool(ok)


# ---------------------------------------------------------------------- summary
def summary():
    S = {}; L = ['# R1 新增分析汇总(患者为单位;均值 [自助法 95% 区间];由 code/r1_aggregate.py 生成)\n']
    def f3(d): return f"{d['mean']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"
    def fd(d): return f"{d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] ({d['up']}/{d['down']}, p={d['p']:.2g})" if d['p'] is not None else f"{d['mean']:+.3f} (n={d['n']})"
    for ds in DS:
        P = load(ds); s = S[ds] = {}; L.append(f'\n## {DSN[ds]} (n = {len(P)})\n')
        m = {k: pv(P, 'main.' + k) for k in ('rule', 'lda', 'csp', 'riem')}
        s['main'] = {k: desc(v) for k, v in m.items()}; s['n_windows'] = dict(mi=desc(pv(P, 'main.n_mi'))['mean'], ref=desc(pv(P, 'main.n_ref'))['mean'])
        L.append('**A11 四检测器(主口径)** ' + ' | '.join(f"{k} {f3(s['main'][k])} SD {s['main'][k]['sd']:.3f} >0.7:{s['main'][k]['n_gt_07']}" for k in m) + f" | 每人窗数 MI {s['n_windows']['mi']:.0f} / 参考 {s['n_windows']['ref']:.0f}")
        # A1
        t = {k: pv(P, f'tuned.{k}_tuned') for k in ('lda', 'csp', 'riem')}; s['tuned'] = {k: desc(v) for k, v in t.items()}
        s['tuned_minus_untuned'] = {k: paired(t[k], m[k]) for k in t}; s['tuned_riem_minus_rule'] = paired(t['riem'], m['rule']); s['tuned_riem_minus_csp'] = paired(t['riem'], t['csp']); s['tuned_csp_minus_rule'] = paired(t['csp'], m['rule']); s['tuned_lda_minus_rule'] = paired(t['lda'], m['rule'])
        ch = {}
        for U in P.values():
            for u in U:
                for k, v in u['tuned']['chosen'].items():
                    for c in v: ch.setdefault(k, {}); ch[k][c] = ch[k].get(c, 0) + 1
        s['tuned_chosen'] = ch
        L.append('**A1 嵌套调参** ' + ' | '.join(f"{k} {f3(s['tuned'][k])};调参−未调 {fd(s['tuned_minus_untuned'][k])}" for k in t)); L.append(f"  调参黎曼−规则 {fd(s['tuned_riem_minus_rule'])};调参黎曼−调参CSP {fd(s['tuned_riem_minus_csp'])};调参CSP−规则 {fd(s['tuned_csp_minus_rule'])};调参LDA−规则 {fd(s['tuned_lda_minus_rule'])}"); L.append('  选中配置计数 ' + json.dumps(ch, ensure_ascii=False))
        # A3 / A4 / A6b
        for spec, tag in (('late', 'A3 只用晚想象窗'), ('predef', 'A4 修回期指定的替代参考窗'), ('pseudo', 'A6b 窗位对照')):
            v = {k: pv(P, f'{spec}.{k}') for k in m}; s[spec] = {k: desc(x) for k, x in v.items()}; s[spec + '_minus_main'] = {k: paired(v[k], m[k]) for k in m}; s[spec + '_vs_half'] = {k: vs_half(v[k]) for k in m}
            s[spec + '_riem_minus_rule'] = paired(v['riem'], v['rule'])
            L.append(f'**{tag}** ' + ' | '.join(f"{k} {f3(s[spec][k])}" + (f";−主口径 {fd(s[spec + '_minus_main'][k])}" if spec != 'pseudo' else f";对 0.5 p={s[spec + '_vs_half'][k]['p']:.2g}") for k in m) + f" | 黎曼−规则 {fd(s[spec + '_riem_minus_rule'])}")
        s['evoked_removed_INVALID'] = 'not used: class-wise mean-waveform subtraction creates separability by itself (see README)'
        # A6a
        s['perm'] = {k: desc(pv(P, f'perm.{k}_perm_mean')) for k in ('rule', 'riem')}; L.append('**A6a 标签置换** ' + ' | '.join(f"{k} {f3(s['perm'][k])}" for k in s['perm']))
        # A5
        s['thr'] = {}
        for k in ('rule', 'rule_restq', 'lda', 'csp', 'riem'):
            s['thr'][k] = {q: desc(pv(P, f'main.thr_{k}.{q}')) for q in ('sens', 'spec', 'bacc', 'mi_trials_first_window', 'mi_trials_any_window') if pv(P, f'main.thr_{k}.{q}')}
            s['thr'][k]['false_per_min'] = desc(pv(P, f'false_triggers_per_min_rough.{k}'))
        L.append('**A5 既定阈值** ' + ' | '.join(f"{k}: 灵敏 {s['thr'][k]['sens']['mean']:.3f} 特异 {s['thr'][k]['spec']['mean']:.3f} 平衡 {f3(s['thr'][k]['bacc'])} 首窗 {s['thr'][k].get('mi_trials_first_window', {}).get('mean', float('nan')):.3f} 任一窗 {s['thr'][k].get('mi_trials_any_window', {}).get('mean', float('nan')):.3f} 参考窗假阳性数换算(非连续运行误触发率) {s['thr'][k]['false_per_min']['mean']:.1f}/min" for k in s['thr']))
        # A7
        hf = pv(P, 'hf_rule'); s['hf_rule'] = vs_half(hf); s['hf_mi_minus_ref'] = desc(pv(P, 'hf_mi_minus_ref'))
        s['trim20'] = {k: desc(pv(P, 'trim20.' + k)) for k in ('rule', 'riem')}; s['trim20_minus_main'] = {k: paired(pv(P, 'trim20.' + k), m[k]) for k in ('rule', 'riem')}
        L.append(f"**A7 伪迹** 高频(55–95 Hz)规则 {f3(s['hf_rule'])} 对 0.5 p={s['hf_rule']['p']:.2g};想象−参考 对数功率 {s['hf_mi_minus_ref']['mean']:+.3f} | 剔除幅值最大 20% 窗:" + ' '.join(f"{k} {f3(s['trim20'][k])} −主口径 {fd(s['trim20_minus_main'][k])}" for k in ('rule', 'riem')))
        if pv(P, 'ptp150.rule'):
            s['ptp150'] = {k: desc(pv(P, 'ptp150.' + k)) for k in ('rule', 'riem')}; s['ptp150_minus_main'] = {k: paired(pv(P, 'ptp150.' + k), m[k]) for k in ('rule', 'riem')}; s['ptp150_kept'] = desc(pv(P, 'ptp150_kept'))
            L.append(f"  峰峰值 ≤150 µV:保留 {s['ptp150_kept']['mean']:.2f},可算 {s['ptp150']['rule']['n']} 人;" + ' '.join(f"{k} {f3(s['ptp150'][k])} −主口径 {fd(s['ptp150_minus_main'][k])}" for k in ('rule', 'riem')))
        if pv(P, 'src_eogreg.riem'):
            fl, er = {k: pv(P, 'src_filt.' + k) for k in ('rule', 'riem')}, {k: pv(P, 'src_eogreg.' + k) for k in ('rule', 'riem')}
            s['src_filt'] = {k: desc(v) for k, v in fl.items()}; s['src_eogreg'] = {k: desc(v) for k, v in er.items()}; s['eogreg_minus_filt'] = {k: paired(er[k], fl[k]) for k in er}; s['filt_minus_raw'] = {k: paired(fl[k], m[k]) for k in fl}
            L.append('  眼电回归(逐 run):' + ' '.join(f"{k} 原始 {s['main'][k]['mean']:.3f} → 仅滤波 {s['src_filt'][k]['mean']:.3f} → 回归 {s['src_eogreg'][k]['mean']:.3f};回归−仅滤波 {fd(s['eogreg_minus_filt'][k])}" for k in er))
        # A8
        s['increment'] = {}
        for tag in ('all', 'left', 'right', 'limb2'):
            inc = pv(P, f'increment_{tag}.increment');
            if not inc:
                b = pv(P, f'increment_{tag}.rule_c34_beta')
                if b: s['increment'][tag] = dict(rule_c34_beta=desc(b))
                continue
            s['increment'][tag] = dict(increment=paired(pv(P, f'increment_{tag}.lda_occ_mu_c34_beta'), pv(P, f'increment_{tag}.lda_occ_mu')), rule_c34_beta=desc(pv(P, f'increment_{tag}.rule_c34_beta')), lda_occ_mu=desc(pv(P, f'increment_{tag}.lda_occ_mu')))
        if 'left' in s['increment'] and 'increment' in s['increment']['left']: s['increment']['left_minus_right'] = paired(pv(P, 'increment_left.increment'), pv(P, 'increment_right.increment'))
        if 'left' in s['increment']: s['increment']['beta_rule_left_minus_right'] = paired(pv(P, 'increment_left.rule_c34_beta'), pv(P, 'increment_right.rule_c34_beta'))
        if 'limb2' in s['increment']: s['increment']['main_minus_limb2'] = paired(pv(P, 'increment_all.increment'), pv(P, 'increment_limb2.increment'))
        L.append('**A8 中央 beta 增量** ' + ' | '.join(f"{k}: " + (fd(v['increment']) if 'increment' in v else (f"C3/C4 beta 规则 {f3(v['rule_c34_beta'])}" if 'rule_c34_beta' in v else fd(v))) for k, v in s['increment'].items()))
        names = list(next(iter(P.values()))[0]['beta_by_channel'])
        s['beta_by_channel'] = {n: float(np.mean(list(pv(P, 'beta_by_channel.' + n).values()))) for n in names if pv(P, 'beta_by_channel.' + n)}
        top = sorted(s['beta_by_channel'].items(), key=lambda kv: -kv[1]); L.append('  逐导联 beta 规则 AUC 前 8:' + ', '.join(f'{n} {v:.3f}' for n, v in top[:8]) + ';后 4:' + ', '.join(f'{n} {v:.3f}' for n, v in top[-4:]))
        s['band_profile'] = {}
        for b in ('4-8', '8-13', '13-20', '20-30', '30-45'):
            s['band_profile'][b] = dict(c34=desc(pv(P, f'band_profile.{b}.c34')), occ=desc(pv(P, f'band_profile.{b}.occ')) if pv(P, f'band_profile.{b}.occ') else None)
        L.append('  分频带规则 AUC(C3/C4 | 枕区):' + '; '.join(f"{b} {v['c34']['mean']:.3f}" + (f" | {v['occ']['mean']:.3f}" if v['occ'] else '') for b, v in s['band_profile'].items()))
        if ds == 'acute':
            s['transient'] = {}
            for k in ('raw_main', 'raw_predef', 'pre_pad1_main', 'pre_pad1_predef', 'pre_pad3_main', 'pre_pad3_predef'): s['transient'][k] = {q: desc(pv(P, f'transient.{k}.{q}')) for q in ('rule', 'riem')}
            s['transient']['logvar'] = {k: desc({sub: U[0]['transient']['logvar_pad1_minus_pad3'][k] for sub, U in P.items()}) for k in ('ref_0.25', 'ref_0.5', 'mi_2.5', 'mi_4.0')}
            s['transient']['pad1_predef_minus_raw_predef'] = paired(pv(P, 'transient.pre_pad1_predef.riem'), pv(P, 'transient.raw_predef.riem'))
            L.append('**A3 瞬态×参考窗** ' + ' | '.join(f"{k}: 规则 {v['rule']['mean']:.3f} 黎曼 {v['riem']['mean']:.3f}" for k, v in s['transient'].items() if 'rule' in v)); L.append('  1 s 补段 − 3 s 补段的宽带对数方差(中位):' + ', '.join(f"{k} {v['mean']:+.3f}" for k, v in s['transient']['logvar'].items()))
        if ds == 'chronic':
            s['session_weighting'] = {k: dict(equal=desc(pv(P, 'main.' + k)), by_trials=desc(pv(P, 'main.' + k, weights=True)), diff=paired(pv(P, 'main.' + k, weights=True), pv(P, 'main.' + k))) for k in m}
            s['n_sessions'] = int(sum(len(U) for U in P.values())); s['sessions_per_patient'] = [int(min(len(U) for U in P.values())), int(max(len(U) for U in P.values()))]
            L.append('**A10 会话加权** ' + ' | '.join(f"{k}: 等权 {v['equal']['mean']:.3f} 按试次加权 {v['by_trials']['mean']:.3f}(差 {v['diff']['mean']:+.4f})" for k, v in s['session_weighting'].items()))
    json.dump(S, open(os.path.join(R1, 'summary.json'), 'w'), indent=1, ensure_ascii=False); open(os.path.join(ROOT, 'docs', 'r1_stats.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


# ---------------------------------------------------------------------- A2 留一患者
def _load_npz(ds):
    out = {}
    for f in sorted(glob.glob(os.path.join(R1, ds, 'sub-*.npz'))):
        sub = os.path.basename(f)[:-4]
        if sub in EXCL[ds]: continue
        z = np.load(f, allow_pickle=False); out[sub] = [dict(cov=z[f'u{i}_cov'].astype(float), y=z[f'u{i}_y'], f=z[f'u{i}_f'], names=[str(n) for n in z[f'u{i}_names']], lp3=z[f'u{i}_lp_c3'], lp4=z[f'u{i}_lp_c4'], grp=z[f'u{i}_grp'], hand=z[f'u{i}_hand'] if f'u{i}_hand' in z else None) for i in range(int(z['n_units']))]
    return out


def loso():
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.tangentspace import tangent_space
    from pyriemann.utils.base import invsqrtm
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.metrics import roc_auc_score
    res = {}
    def csp_from_cov(cov, y):
        c = cov / np.trace(cov, axis1=1, axis2=2)[:, None, None]; c1, c2 = c[y == 1].mean(0), c[y == 0].mean(0)
        d, u = np.linalg.eigh(c1 + c2); p = (u / np.sqrt(d)).T; d1, u1 = np.linalg.eigh(p @ c1 @ p.T); w = (u1[:, np.argsort(d1)[::-1]]).T @ p; return np.vstack([w[:2], w[-2:]])
    def csp_feat(cov, w):
        v = np.einsum('fc,icd,fd->if', w, cov, w); return np.log(v / v.sum(1, keepdims=True))
    for ds in sys.argv[2:] or DS:
        P = _load_npz(ds); subs = sorted(P); common = [n for n in P[subs[0]][0]['names'] if all(n in u['names'] for U in P.values() for u in U)]
        for U in P.values():
            for u in U:
                ix = [u['names'].index(n) for n in common]; u['cov'] = u['cov'][:, ix][:, :, ix]; u['M'] = mean_riemann(u['cov']); W = invsqrtm(u['M']); u['covw'] = W @ u['cov'] @ W
                u['Za'] = tangent_space(u['covw'], np.eye(len(common))); u['fa'] = u['f'] - np.median(u['f'][u['y'] == 0], 0)
        print(ds, 'patients', len(subs), 'common channels', len(common), flush=True); rows = {}
        for s in subs:
            tr = [u for t in subs if t != s for u in P[t]]; G = mean_riemann(np.stack([u['M'] for u in tr])); ytr = np.concatenate([u['y'] for u in tr]); r = {}
            def ev(fit_tr, feats):
                return float(np.mean([roc_auc_score(u['y'], fit_tr(feats(u))) for u in P[s]]))
            sc = StandardScaler().fit(np.concatenate([u['Za'] for u in tr])); lr = LogisticRegression(max_iter=1000).fit(sc.transform(np.concatenate([u['Za'] for u in tr])), ytr); r['riem_aligned'] = ev(lambda Z: lr.decision_function(sc.transform(Z)), lambda u: u['Za'])
            Zt = np.concatenate([tangent_space(u['cov'], G) for u in tr]); sc2 = StandardScaler().fit(Zt); lr2 = LogisticRegression(max_iter=1000).fit(sc2.transform(Zt), ytr); r['riem_unaligned'] = ev(lambda Z: lr2.decision_function(sc2.transform(Z)), lambda u: tangent_space(u['cov'], G))
            for tag, key in (('csp_aligned', 'covw'), ('csp_unaligned', 'cov')):
                ctr = np.concatenate([u[key] for u in tr]); w = csp_from_cov(ctr, ytr); l = LDA().fit(csp_feat(ctr, w), ytr); r[tag] = ev(lambda F: l.decision_function(F), lambda u: csp_feat(u[key], w))
            for tag, key in (('lda_refnorm', 'fa'), ('lda_unaligned', 'f')):
                l = LDA().fit(np.concatenate([u[key] for u in tr]), ytr); r[tag] = ev(lambda F: l.decision_function(F), lambda u: u[key])
            rows[s] = r; print(ds, s, {k: round(v, 3) for k, v in r.items()}, flush=True)
        res[ds] = dict(rows=rows, n_common_channels=len(common), summary={k: desc({s: rows[s][k] for s in rows}) for k in next(iter(rows.values()))})
        json.dump(res[ds], open(os.path.join(R1, f'loso_{ds}.json'), 'w'), indent=1, ensure_ascii=False)
        print(ds, {k: round(v['mean'], 3) for k, v in res[ds]['summary'].items()}, flush=True)


# ---------------------------------------------------------------------- A9 偏侧化功效
def power():
    sys.path.insert(0, os.path.join(ROOT, 'code')); import stroke_mi_vs_rest as A
    from sklearn.metrics import roc_auc_score
    def oos(f, y, grp):
        s = np.zeros(len(y))
        for tr, te in A.trial_folds(grp): s[te] = -(f[te] - np.median(f[tr][y[tr] == 0]))
        return roc_auc_score(y, s)
    out = {}; deltas = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    for ds in ('acute', 'chronic'):
        P = _load_npz(ds); D = {d: {} for d in deltas}; LR = {d: {} for d in deltas}
        for s, U in P.items():
            for d in deltas:
                dv, lv = [], []
                for u in U:
                    y, hand, grp = u['y'], u['hand'], u['grp']; c3, c4 = u['lp3'].copy(), u['lp4'].copy(); mi = y == 1
                    c4[mi & (hand == 1)] += np.log(1 - d); c3[mi & (hand == 2)] += np.log(1 - d)          # 注入:想象窗对侧导联功率额外降低比例 d
                    contra = np.where(hand == 1, c4, c3); ipsi = np.where(hand == 1, c3, c4); dv.append(oos(contra, y, grp) - oos(ipsi, y, grp))
                    if len(set(hand[mi])) == 2: lv.append(roc_auc_score((hand[mi] == 2).astype(int), -(c3[mi] - c4[mi])))
                D[d][s] = float(np.mean(dv)); LR[d][s] = float(np.mean(lv)) if lv else np.nan
        subs = sorted(P); n = len(subs); rng = np.random.default_rng(0); o = dict(n=n, by_delta={})
        # 该检验所在的检验族大小(S8:急性 G1 = 14 项,慢性 G3 = 8 项);p < 0.05/族大小 是 Holm 校正下拒绝的充分条件(保守)
        ST = json.load(open(os.path.join(ROOT, 'results', 'paper2_strengthen', 'stats.json'))); m_fam = len(next(v for k, v in ST.items() if k.startswith('G1 ' if ds == 'acute' else 'G3 '))); o['family_size'] = m_fam
        d0 = np.array([D[0.0][s] for s in subs]); sd = d0.std(ddof=1); tcrit = stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)
        l0 = np.array([LR[0.0][s] for s in subs]); o['observed'] = dict(contra_minus_ipsi_mean=float(d0.mean()), sd=float(sd), ci=boot(d0), mde80_auc=float(tcrit * sd / np.sqrt(n)), lr_auc_mean=float(np.nanmean(l0)), lr_auc_sd=float(np.nanstd(l0, ddof=1)), lr_mde80=float(tcrit * np.nanstd(l0, ddof=1) / np.sqrt(n)))
        for d in deltas:
            x = np.array([D[d][s] for s in subs]); l = np.array([LR[d][s] for s in subs]) - 0.5; idx = rng.integers(0, n, (1000, n))
            px = [wil(x[i]) for i in idx]; plr = [wil(l[i]) for i in idx]; rej = lambda ps, a: float(np.mean([p is not None and p < a for p in ps]))
            pw, pl = rej(px, 0.05), rej(plr, 0.05)
            o['by_delta'][f'{d:.2f}'] = dict(contra_minus_ipsi=float(x.mean()), p=wil(x), power_boot=pw, power_boot_bonf=rej(px, 0.05 / m_fam), lr_auc=float(l.mean() + 0.5), lr_p=wil(l), lr_power_boot=pl, lr_power_boot_bonf=rej(plr, 0.05 / m_fam))
            print(ds, f'delta={d:.2f} contra−ipsi {x.mean():+.4f} p={wil(x):.3g} power={pw:.2f} | LR AUC {l.mean() + 0.5:.3f} power={pl:.2f}', flush=True)
        print(ds, json.dumps(o['observed'])); out[ds] = o
    json.dump(out, open(os.path.join(R1, 'power.json'), 'w'), indent=1, ensure_ascii=False)


# ---------------------------------------------------------------------- 患手替代参考窗的实测时序
def timing():
    """患手数据:替代参考窗终点(静息标记后 7.0 s)到随后想象标记的实测间隔(主口径 22 人、首次评估全部 run 的原始事件)。"""
    sys.path.insert(0, os.path.join(ROOT, 'code')); os.environ.setdefault('LL_SRC', 'raw'); import mne, tianjin_analysis as T
    mne.set_log_level('ERROR'); base = os.path.join(ROOT, 'data', 'stroke_tj_sixthfinger', 'sourcedata'); d = []; nrun = 0
    for sub in sorted(x for x in os.listdir(base) if x.startswith('sub-') and x not in EXCL['sf']):
        for f in sorted(glob.glob(os.path.join(base, sub, 'pre', '*_original.set'))):
            raw = mne.io.read_raw_eeglab(f, preload=False, uint16_codec='latin1'); nrun += 1; d += [t[1] - t[0] for t in T.sf_trials(raw.annotations.onset, raw.annotations.description)]
    d = np.array(d); o = dict(n_runs=nrun, n_trials=int(len(d)), rest_to_mi_median=float(np.median(d)), rest_to_mi_min=float(d.min()), rest_to_mi_max=float(d.max()), altref_end_to_mi_median=float(np.median(d - 7.0)), altref_end_to_mi_min=float((d - 7.0).min()), altref_end_to_mi_max=float((d - 7.0).max()))
    json.dump(o, open(os.path.join(R1, 'sf_event_timing.json'), 'w'), indent=1); print(o)


# ---------------------------------------------------------------------- A6a 补充:置换下拼接 AUC 与逐折 AUC
def permfold():
    """同一批标签置换(种子与 r1_analyses.permutation 相同)下,拼接(pooled)AUC 与五折各自 AUC 的均值;读 .npz。
    用来回答"置换后的黎曼 AUC 为什么略低于 0.5":拼接 AUC 应重现 summary.json 里的置换均值,逐折均值应在 0.5 附近。"""
    sys.path.insert(0, os.path.join(ROOT, 'code')); import stroke_mi_vs_rest as A
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    KEYS = ('rule_pooled', 'rule_fold', 'riem_pooled', 'riem_fold')
    for ds in sys.argv[2:] or DS:
        P = _load_npz(ds); rows = {}
        for s, U in P.items():
            acc = {k: [] for k in KEYS}
            for ui, u in enumerate(U):
                y, grp, f, cov = u['y'], u['grp'], u['f'], u['cov']; fl = list(A.trial_folds(grp)); rng = np.random.default_rng(ui + 1000 * int(s.split('-')[1])); Z = []
                for tr, te in fl:
                    ts = TangentSpace(metric='riemann').fit(cov[tr]); sc = StandardScaler().fit(ts.transform(cov[tr])); Z.append((sc.transform(ts.transform(cov[tr])), sc.transform(ts.transform(cov[te]))))
                a = {k: [] for k in KEYS}
                for _ in range(20):
                    yp = rng.permutation(y); s1, s2 = np.zeros(len(y)), np.zeros(len(y)); f1, f2 = [], []; ok = True
                    for (tr, te), (Ztr, Zte) in zip(fl, Z):
                        if len(set(yp[tr])) < 2: ok = False; break
                        s1[te] = -(f[te] - np.median(f[tr][yp[tr] == 0], 0)).min(1); s2[te] = LogisticRegression(max_iter=1000).fit(Ztr, yp[tr]).decision_function(Zte)
                        if len(set(yp[te])) == 2: f1.append(roc_auc_score(yp[te], s1[te])); f2.append(roc_auc_score(yp[te], s2[te]))
                    if ok and f1:
                        a['rule_pooled'].append(roc_auc_score(yp, s1)); a['riem_pooled'].append(roc_auc_score(yp, s2)); a['rule_fold'].append(np.mean(f1)); a['riem_fold'].append(np.mean(f2))
                for k in KEYS: acc[k].append(float(np.mean(a[k])))
            rows[s] = {k: float(np.mean(v)) for k, v in acc.items()}; print(ds, s, {k: round(v, 3) for k, v in rows[s].items()}, flush=True)
        res = dict(rows=rows, summary={k: desc({s: rows[s][k] for s in rows}) for k in KEYS})
        json.dump(res, open(os.path.join(R1, f'permfold_{ds}.json'), 'w'), indent=1, ensure_ascii=False)
        print(ds, {k: round(v['mean'], 4) for k, v in res['summary'].items()}, flush=True)


if __name__ == '__main__':
    sys.exit(1 if globals()[sys.argv[1]]() is False else 0)             # regress 未通过时返回非零
