#!/usr/bin/env python3
"""Fig. 8 (added in revision):防泄漏协议示意(物理试次分折 / 样本外参考估计 / 时间前缀评价)。按通栏 7.16 in 出图,字号 ≥8。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8})
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'figs_paper2')
C_MI, C_REF, C_TEST, C_CAL = '#1f77b4', '#555555', '#d95f02', '#1b9e77'


def box(ax, x, y, w, h, fc, ec='k', lw=0.6, **kw): ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, **kw))


def main():
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 6.3), gridspec_kw=dict(height_ratios=[1.1, 1.45, 1.0], hspace=0.42))
    # ---- A 物理试次分折
    ax = axes[0]; rng = np.random.default_rng(0); fold = rng.permutation(np.arange(15) % 5)
    for t in range(15):
        test = fold[t] == 0; ec = C_TEST if test else 'k'; lw = 1.6 if test else 0.6
        box(ax, t, 0.0, 0.86, 2.6, '#fbe9dc' if test else '#f4f4f4', ec=ec, lw=lw)
        box(ax, t + 0.08, 1.75, 0.7, 0.6, C_REF); box(ax, t + 0.08, 1.0, 0.7, 0.6, C_MI); box(ax, t + 0.08, 0.25, 0.7, 0.6, C_MI)
        ax.text(t + 0.43, -0.28, f'{fold[t] + 1}', ha='center', va='top', fontsize=8, color=C_TEST if test else 'k')
    ax.text(-0.25, 2.05, 'reference', ha='right', va='center'); ax.text(-0.25, 1.3, 'MI window 1', ha='right', va='center'); ax.text(-0.25, 0.55, 'MI window 2', ha='right', va='center'); ax.text(-0.25, -0.5, 'fold', ha='right', va='center')
    ax.text(7.5, 3.0, 'physical trials (15 of one recording shown); every window of a trial shares the trial\'s fold', ha='center', va='bottom')
    ax.text(15.25, 1.3, 'test fold 1:\ntrain on folds 2–5\n(no trial in both)', ha='left', va='center', color=C_TEST)
    ax.set_xlim(-2.6, 18.6); ax.set_ylim(-0.9, 3.5); ax.axis('off'); ax.set_title('A  Folds are assigned to physical trials, shared by all four detectors', loc='left', fontsize=9, fontweight='bold')
    # ---- B 样本外参考与各步骤的拟合范围
    ax = axes[1]
    box(ax, -0.35, 0.7, 7.5, 2.1, '#f4f4f4'); ax.text(3.45, 2.55, 'training folds (labels used)', ha='center', va='center')
    ax.text(3.45, 1.45, 'rule: reference median $m_c$\n(reference windows only);\nLDA, CSP, tangent-space\nreference, scaler, weights,\ntuning, threshold', ha='center', va='center', fontsize=8)
    box(ax, 7.75, 0.7, 3.6, 2.1, '#fbe9dc', ec=C_TEST, lw=1.6); ax.text(9.55, 2.55, 'test fold', ha='center', va='center', color=C_TEST); ax.text(9.55, 1.45, 'scored with the\nfrozen quantities;\nlabels used only\nfor the metric', ha='center', va='center', fontsize=8)
    ax.add_patch(FancyArrowPatch((7.17, 1.65), (7.72, 1.65), arrowstyle='-|>', mutation_scale=12, lw=1.0, color='k'))
    box(ax, 11.85, 0.7, 7.5, 2.1, 'white'); ax.text(15.5, 2.55, 'label-free, same for all windows', ha='center', va='center')
    ax.text(15.5, 1.45, 'notch and band-pass filters\n(fixed coefficients),\nwindow cutting, log-power,\nper-window OAS covariance\n(no pooling across windows)', ha='center', va='center', fontsize=8)
    ax.text(9.5, 0.3, 'out-of-fold scores of the five test folds are pooled per patient (pooled AUC) or averaged (fold-wise AUC, S1.4)', ha='center', va='center')
    ax.set_xlim(-0.5, 19.5); ax.set_ylim(0.05, 2.9); ax.axis('off'); ax.set_title('B  What is estimated where: nothing fitted with labels sees the test fold', loc='left', fontsize=9, fontweight='bold')
    # ---- C 时间前缀
    ax = axes[2]
    box(ax, 0.0, 0.85, 4.6, 1.2, '#f4f4f4'); ax.text(2.3, 1.45, 'first session or\nfirst assessment:\n$m_c$ and threshold fixed', ha='center', va='center', fontsize=8)
    ax.text(5.1, 1.45, '···', ha='center', va='center', fontsize=12)
    x0 = 5.7; n = 22; w = 0.5
    for i in range(n):
        is_ref = i % 2 == 0; cal = i < 8; fc = (C_CAL if is_ref else '#d9efe7') if cal else (C_REF if is_ref else C_MI)
        box(ax, x0 + i * w, 1.0, w * 0.86, 0.9, fc)
    xe = x0 + 8 * w - 0.035; ax.plot([xe, xe], [0.8, 2.1], color=C_TEST, lw=1.4); ax.text(xe, 2.13, 'calibration end', ha='center', va='bottom', color=C_TEST)
    ax.text(xe - 0.15, 0.72, 'prefix: reference windows\nof the first k reference\ntrials give a new $m_c$', ha='right', va='top', color=C_CAL, fontsize=8)
    ax.text(xe + 0.15, 0.72, 'evaluation set: all windows of both classes\nstarting at or after the calibration end\n(fixed, prefix and offline on the same set)', ha='left', va='top', fontsize=8)
    ax.annotate('', xy=(x0 + n * w + 0.3, 1.45), xytext=(x0 - 0.1, 1.45), arrowprops=dict(arrowstyle='-|>', lw=0.6, color='k'), zorder=0); ax.text(x0 + n * w + 0.35, 1.45, 'time', ha='left', va='center')
    ax.text(x0 + n * w / 2, 2.55, 'later session / time point (windows in recording order; grey = reference, blue = MI)', ha='center', va='bottom')
    ax.set_xlim(-0.3, 18.2); ax.set_ylim(-0.45, 2.9); ax.axis('off'); ax.set_title('C  Time-prefix evaluation of cross-session deployment', loc='left', fontsize=9, fontweight='bold')
    fig.savefig(os.path.join(OUT, 'fig8_leakage_protocol.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(OUT, 'fig8_leakage_protocol.png'), dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
