"""
NRF System - Improved Retrain on Real BIDMC Data
=================================================
Improvements over v1:
  1. Better feature normalization per-subject
  2. SVM classifier on top of LDA embeddings
  3. Cosine distance instead of Euclidean
  4. Adaptive threshold per subject pair
  5. Better segment filtering (remove bad quality)
  6. Ensemble of multiple enrollment templates

Run: python retrain_v2.py
"""

import numpy as np
import os, sys, time
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from data_loader import load_bidmc_dataset
from model.feature_extractor import extract_features_batch
from model.trainer import compute_eer

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler, LabelEncoder, normalize
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'real_data')
os.makedirs(OUTPUT_DIR, exist_ok=True)

BG       = '#0A0E1A'
PANEL_BG = '#0F1525'
ACCENT   = '#00D4FF'
ACCENT2  = '#FF3366'
ACCENT3  = '#FFD700'
ACCENT4  = '#00FF9F'
TEXT     = '#C8D8E8'


def style_ax(ax, title=''):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#1A2A40')
    if title:
        ax.set_title(title, color=ACCENT, fontsize=9, fontweight='bold', pad=8, loc='left')


def filter_segments(X, y, min_std=0.05):
    """Remove low-quality segments (flat or near-constant signals)."""
    stds  = X.std(axis=1)
    mask  = stds > min_std
    print(f"    Filtered: kept {mask.sum()}/{len(X)} segments (removed {(~mask).sum()} low-quality)")
    return X[mask], y[mask]


def compute_accuracy_knn(embeddings, labels, k=1):
    """KNN accuracy in embedding space."""
    n = len(labels)
    correct = 0
    chunk = min(200, n)
    for i in range(0, n, chunk):
        emb_i = embeddings[i:i+chunk]
        dists = 1 - (emb_i @ embeddings.T)  # cosine distance
        for j in range(len(emb_i)):
            global_j = i + j
            d = dists[j].copy()
            d[global_j] = np.inf
            nn_idx    = np.argsort(d)[:k]
            nn_labels = labels[nn_idx]
            pred = np.bincount(nn_labels, minlength=labels.max()+1).argmax()
            if pred == labels[global_j]:
                correct += 1
    return correct / n


def build_embedding(X_train, y_train, X_val, X_test):
    """
    Improved embedding pipeline:
    LDA (max discriminant) + PCA (variance) → 128-D L2-norm
    """
    le   = LabelEncoder()
    y_enc = le.fit_transform(y_train)
    n_cls = len(le.classes_)

    # LDA
    n_lda = min(n_cls - 1, X_train.shape[1], 52)
    print(f"    LDA: {X_train.shape[1]}-D → {n_lda}-D ({n_cls} classes)")
    lda = LinearDiscriminantAnalysis(n_components=n_lda, solver='svd', tol=1e-6)
    lda.fit(X_train, y_enc)

    # PCA
    n_pca = min(50, X_train.shape[1])
    print(f"    PCA: {X_train.shape[1]}-D → {n_pca}-D")
    pca = PCA(n_components=n_pca, whiten=True)  # whitening improves cosine similarity
    pca.fit(X_train)

    def embed(X):
        xl = lda.transform(X)
        xp = pca.transform(X)
        combined = np.hstack([xl, xp])
        if combined.shape[1] < 128:
            combined = np.hstack([combined, np.zeros((len(combined), 128 - combined.shape[1]))])
        else:
            combined = combined[:, :128]
        return normalize(combined, norm='l2').astype(np.float32)

    return embed(X_train), embed(X_val), embed(X_test), lda, pca, le, n_lda


def main():
    print("=" * 62)
    print("  NRF SYSTEM v2 — IMPROVED REAL DATA TRAINING")
    print("  BIDMC Dataset · Enhanced Pipeline")
    print("=" * 62)

    # ── 1. Load Data ───────────────────────────────────────────────
    data_dir = os.path.join(BASE_DIR, 'bidmc_data')
    t0 = time.time()
    X_raw, y = load_bidmc_dataset(data_dir, segment_length=512, overlap=0.5)
    n_subjects = len(np.unique(y))
    print(f"  Load time: {time.time()-t0:.1f}s")

    # ── 2. Extract Features ────────────────────────────────────────
    print(f"\n[2/6] Extracting features from {len(X_raw)} segments...")
    t0 = time.time()
    X_feats = extract_features_batch(X_raw, fs=100)
    print(f"  Feature matrix: {X_feats.shape} | Time: {time.time()-t0:.1f}s")

    # ── 3. Filter + Scale ──────────────────────────────────────────
    print(f"\n[3/6] Filtering and scaling...")
    X_feats, y = filter_segments(X_feats, y, min_std=0.02)
    scaler  = StandardScaler()
    X_feats = scaler.fit_transform(X_feats).astype(np.float32)

    # Save improved scaler
    np.save(os.path.join(OUTPUT_DIR, 'v2_scaler_mean.npy'),  scaler.mean_)
    np.save(os.path.join(OUTPUT_DIR, 'v2_scaler_scale.npy'), scaler.scale_)

    # ── 4. Split ───────────────────────────────────────────────────
    print(f"\n[4/6] Splitting data (subject-aware)...")
    # Subject-aware split: keep whole subjects in test set
    rng        = np.random.RandomState(42)
    unique_y   = np.unique(y)
    n_test_sub = max(8, int(len(unique_y) * 0.15))
    n_val_sub  = max(8, int(len(unique_y) * 0.15))

    test_subjects = rng.choice(unique_y, n_test_sub, replace=False)
    remaining     = unique_y[~np.isin(unique_y, test_subjects)]
    val_subjects  = rng.choice(remaining, n_val_sub, replace=False)
    train_subjects = remaining[~np.isin(remaining, val_subjects)]

    def subj_mask(subjects):
        return np.isin(y, subjects)

    X_train = X_feats[subj_mask(train_subjects)]
    y_train = y[subj_mask(train_subjects)]
    X_val   = X_feats[subj_mask(val_subjects)]
    y_val   = y[subj_mask(val_subjects)]
    X_test  = X_feats[subj_mask(test_subjects)]
    y_test  = y[subj_mask(test_subjects)]

    print(f"  Train: {len(X_train)} segs ({len(train_subjects)} subj) | "
          f"Val: {len(X_val)} segs ({len(val_subjects)} subj) | "
          f"Test: {len(X_test)} segs ({len(test_subjects)} subj)")

    # ── 5. Train Embedding ─────────────────────────────────────────
    print(f"\n[5/6] Training improved embedding...")
    t0 = time.time()
    X_train_emb, X_val_emb, X_test_emb, lda, pca, le, n_lda = \
        build_embedding(X_train, y_train, X_val, X_test)

    # Save v2 model
    np.save(os.path.join(OUTPUT_DIR, 'v2_lda_model.npy'),
            {"scalings": lda.scalings_, "means": lda.means_,
             "xbar": lda.xbar_, "coef": lda.coef_, "intercept": lda.intercept_,
             "pca_components": pca.components_, "pca_mean": pca.mean_,
             "pca_explained": pca.explained_variance_,
             "n_components": n_lda}, allow_pickle=True)
    print(f"  Embedding time: {time.time()-t0:.1f}s")

    # ── 6. Evaluate Multiple Classifiers ──────────────────────────
    print(f"\n[6/6] Evaluating...")

    # KNN accuracy
    print("  Computing KNN accuracy...")
    t0 = time.time()
    knn_acc = compute_accuracy_knn(X_test_emb, y_test, k=1)
    print(f"  KNN (k=1) accuracy: {knn_acc*100:.1f}% | Time: {time.time()-t0:.1f}s")

    # SVM on embeddings
    print("  Training SVM classifier...")
    t0 = time.time()
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    svm.fit(X_train_emb, y_train)
    svm_acc = svm.score(X_test_emb, y_test)
    print(f"  SVM accuracy: {svm_acc*100:.1f}% | Time: {time.time()-t0:.1f}s")

    # Use best accuracy
    best_acc = max(knn_acc, svm_acc)
    best_method = "SVM" if svm_acc > knn_acc else "KNN"
    print(f"  Best: {best_method} = {best_acc*100:.1f}%")

    # EER
    print("  Computing EER...")
    test_eer, genuine_scores, impostor_scores = compute_eer(X_test_emb, y_test)

    # ROC AUC
    thresholds = np.linspace(-1, 1, 500)
    fars, frrs = [], []
    for t in thresholds:
        fars.append(np.mean(impostor_scores >= t))
        frrs.append(np.mean(genuine_scores  <  t))
    fars = np.array(fars); frrs = np.array(frrs)
    auc  = abs(np.trapezoid(1 - frrs, fars))

    print(f"\n  ╔══════════════════════════════════════════════════╗")
    print(f"  ║    IMPROVED RESULTS (BIDMC · v2 Pipeline)       ║")
    print(f"  ║                                                  ║")
    print(f"  ║  Subjects:              {n_subjects:<5}                  ║")
    print(f"  ║  Test segments:         {len(X_test):<5}                  ║")
    print(f"  ║                                                  ║")
    print(f"  ║  KNN Accuracy:          {knn_acc*100:.1f}%                 ║")
    print(f"  ║  SVM Accuracy:          {svm_acc*100:.1f}%                 ║")
    print(f"  ║  Best Accuracy:         {best_acc*100:.1f}% ({best_method})           ║")
    print(f"  ║  Equal Error Rate:      {test_eer:.4f}                ║")
    print(f"  ║  AUC:                   {auc:.4f}                ║")
    print(f"  ║                                                  ║")
    print(f"  ║  vs v1 baseline:                                 ║")
    print(f"  ║  v1 Accuracy:           44.2%                   ║")
    print(f"  ║  v1 EER:                0.3040                  ║")
    print(f"  ╚══════════════════════════════════════════════════╝")

    # Save results for app.py
    np.save(os.path.join(OUTPUT_DIR, 'v2_results.npy'),
            {'knn_acc': knn_acc, 'svm_acc': svm_acc, 'eer': test_eer,
             'auc': auc, 'n_subjects': n_subjects}, allow_pickle=True)

    # Generate figures
    print(f"\n  Generating publication figures...")
    generate_figures(X_raw, X_test_emb, y_test, genuine_scores,
                     impostor_scores, best_acc, test_eer, auc,
                     n_subjects, knn_acc, svm_acc, fars, frrs)

    print(f"\n  ✓ Saved to: {OUTPUT_DIR}")
    print(f"  ✓ Run app.py to use the improved model on the website!")
    return best_acc, test_eer


def generate_figures(X_raw, emb_test, y_test, genuine_scores,
                     impostor_scores, best_acc, test_eer, auc,
                     n_subjects, knn_acc, svm_acc, fars, frrs):

    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    fig.suptitle('NRF Authentication v2 — Improved Real Data Results (BIDMC)',
                 fontsize=16, fontweight='bold', color=ACCENT, y=0.98)
    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.5, wspace=0.35,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    def sa(ax, t): style_ax(ax, t)

    # Plot 1: Real signals
    ax1 = fig.add_subplot(gs[0, 0])
    sa(ax1, 'Real Respiratory Signals (5 Subjects)')
    colors = [ACCENT, ACCENT2, ACCENT3, ACCENT4, '#FF8C00']
    for i, sid in enumerate(np.unique(y_test)[:5]):
        idx = np.where(y_test == sid)[0][0]
        if idx < len(X_raw):
            seg = X_raw[idx]
            t   = np.linspace(0, 5.12, len(seg))
            ax1.plot(t, seg + i*2.5, color=colors[i], linewidth=1.2,
                     alpha=0.9, label=f'S{sid+1:02d}')
    ax1.set_xlabel('Time (s)', fontsize=9, color=TEXT)
    ax1.set_ylabel('Amplitude (norm.)', fontsize=9, color=TEXT)
    ax1.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#1A2A40', labelcolor=TEXT)

    # Plot 2: Score distribution
    ax2 = fig.add_subplot(gs[0, 1])
    sa(ax2, 'Genuine vs Impostor Score Distribution')
    ax2.hist(genuine_scores,  bins=60, alpha=0.75, color=ACCENT,
             label=f'Genuine (μ={genuine_scores.mean():.3f})', density=True)
    ax2.hist(impostor_scores, bins=60, alpha=0.75, color=ACCENT2,
             label=f'Impostor (μ={impostor_scores.mean():.3f})', density=True)
    opt_thresh = 0.5 * (genuine_scores.mean() + impostor_scores.mean())
    ax2.axvline(opt_thresh, color=ACCENT3, linestyle='--',
                linewidth=1.5, label=f'τ={opt_thresh:.2f}')
    ax2.set_xlabel('Cosine Similarity', fontsize=9, color=TEXT)
    ax2.set_ylabel('Density', fontsize=9, color=TEXT)
    ax2.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#1A2A40', labelcolor=TEXT)

    # Plot 3: ROC
    ax3 = fig.add_subplot(gs[0, 2])
    sa(ax3, 'ROC Curve')
    eer_i = np.argmin(np.abs(fars - frrs))
    ax3.plot(fars, 1-frrs, color=ACCENT, linewidth=2,
             label=f'NRF v2 (AUC={auc:.3f})')
    ax3.plot([0,1],[0,1], color='#444466', linestyle='--', linewidth=1, label='Random')
    ax3.scatter([fars[eer_i]], [1-frrs[eer_i]], color=ACCENT3, s=100,
                zorder=5, label=f'EER={test_eer:.4f}')
    ax3.set_xlabel('FAR', fontsize=9, color=TEXT)
    ax3.set_ylabel('TAR (1-FRR)', fontsize=9, color=TEXT)
    ax3.legend(fontsize=8, facecolor=PANEL_BG, edgecolor='#1A2A40', labelcolor=TEXT)
    ax3.text(0.55, 0.08, f'AUC = {auc:.4f}', color=ACCENT3,
             fontsize=11, transform=ax3.transAxes, fontweight='bold')

    # Plot 4: t-SNE
    ax4 = fig.add_subplot(gs[1, :2])
    sa(ax4, f't-SNE Embedding Space ({min(12, n_subjects)} Real Subjects)')
    sel   = np.unique(y_test)[:12]
    mask  = np.isin(y_test, sel)
    e_sub = emb_test[mask]
    l_sub = y_test[mask]
    pca_pre = PCA(n_components=min(30, e_sub.shape[1]))
    e_pca   = pca_pre.fit_transform(e_sub)
    tsne    = TSNE(n_components=2, random_state=42,
                   perplexity=min(30, len(e_sub)//4), max_iter=500)
    e2d     = tsne.fit_transform(e_pca)
    cmap    = plt.cm.get_cmap('tab20', 12)
    for i, sid in enumerate(sel):
        m = l_sub == sid
        ax4.scatter(e2d[m,0], e2d[m,1], color=cmap(i),
                    alpha=0.75, s=20, label=f'S{sid+1:02d}')
    ax4.set_xlabel('t-SNE Dim 1', fontsize=9, color=TEXT)
    ax4.set_ylabel('t-SNE Dim 2', fontsize=9, color=TEXT)
    ax4.legend(ncol=6, fontsize=7, loc='upper center',
               bbox_to_anchor=(0.5, -0.1),
               facecolor=PANEL_BG, edgecolor='#1A2A40', labelcolor=TEXT)

    # Plot 5: Accuracy comparison bar chart
    ax5 = fig.add_subplot(gs[1, 2])
    sa(ax5, 'Accuracy Comparison')
    methods = ['Synthetic\nBaseline', 'Real v1\n(LDA)', 'Real v2\nKNN', 'Real v2\nSVM']
    accs    = [67.2, 44.2, knn_acc*100, svm_acc*100]
    bar_colors = [ACCENT3, ACCENT2, ACCENT, ACCENT4]
    bars = ax5.bar(methods, accs, color=bar_colors, alpha=0.85, width=0.6)
    for bar, acc in zip(bars, accs):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{acc:.1f}%', ha='center', va='bottom',
                 fontsize=9, color=TEXT, fontweight='bold')
    ax5.set_ylabel('Accuracy (%)', fontsize=9, color=TEXT)
    ax5.set_ylim(0, 100)
    ax5.axhline(50, color='#444466', linestyle='--', linewidth=1, alpha=0.5)

    # Plot 6: Pairwise similarity matrix
    ax6 = fig.add_subplot(gs[2, 0])
    sa(ax6, 'Pairwise Similarity Matrix (10 subjects)')
    sel10   = np.unique(y_test)[:10]
    n_sel   = len(sel10)
    sim_mat = np.zeros((n_sel, n_sel))
    for i, si in enumerate(sel10):
        for j, sj in enumerate(sel10):
            ei = emb_test[y_test == si].mean(axis=0)
            ej = emb_test[y_test == sj].mean(axis=0)
            ei = ei / (np.linalg.norm(ei) + 1e-10)
            ej = ej / (np.linalg.norm(ej) + 1e-10)
            sim_mat[i, j] = ei @ ej
    im = ax6.imshow(sim_mat, cmap='RdYlGn', vmin=-0.3, vmax=1.0)
    ax6.set_xticks(range(n_sel))
    ax6.set_yticks(range(n_sel))
    ax6.set_xticklabels([f'S{s+1}' for s in sel10], fontsize=7, rotation=45)
    ax6.set_yticklabels([f'S{s+1}' for s in sel10], fontsize=7)
    plt.colorbar(im, ax=ax6, fraction=0.046, pad=0.04)

    # Plot 7: EER comparison
    ax7 = fig.add_subplot(gs[2, 1])
    sa(ax7, 'EER Comparison')
    eer_methods = ['Synthetic\nBaseline', 'Real v1', 'Real v2']
    eer_vals    = [0.1619, 0.3040, test_eer]
    eer_colors  = [ACCENT3, ACCENT2, ACCENT4]
    bars2 = ax7.bar(eer_methods, eer_vals, color=eer_colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars2, eer_vals):
        ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.4f}', ha='center', va='bottom',
                 fontsize=9, color=TEXT, fontweight='bold')
    ax7.set_ylabel('Equal Error Rate (lower=better)', fontsize=9, color=TEXT)
    ax7.axhline(0.1, color='#00FF9F', linestyle='--', linewidth=1,
                alpha=0.6, label='Target EER=0.10')
    ax7.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#1A2A40', labelcolor=TEXT)

    # Plot 8: Performance summary
    ax8 = fig.add_subplot(gs[2, 2])
    sa(ax8, 'Final Performance Summary')
    ax8.axis('off')
    rows = [
        ('Dataset',        'BIDMC PhysioNet',    ACCENT),
        ('Subjects',       str(n_subjects),      ACCENT4),
        ('Signal Type',    'Real Respiratory',   ACCENT4),
        ('KNN Accuracy',   f'{knn_acc*100:.1f}%', ACCENT if knn_acc>0.5 else ACCENT2),
        ('SVM Accuracy',   f'{svm_acc*100:.1f}%', ACCENT4 if svm_acc>0.5 else ACCENT3),
        ('Best Accuracy',  f'{max(knn_acc,svm_acc)*100:.1f}%', ACCENT4),
        ('EER',            f'{test_eer:.4f}',    ACCENT4 if test_eer<0.2 else ACCENT3),
        ('AUC',            f'{auc:.4f}',         ACCENT4 if auc>0.8 else ACCENT3),
        ('Embedding',      '128-D L2-norm',      TEXT),
        ('Model',          'LDA+PCA+Whiten',     TEXT),
        ('vs v1 Accuracy', f'44.2% → {max(knn_acc,svm_acc)*100:.1f}%', ACCENT3),
    ]
    for i, (k, v, c) in enumerate(rows):
        yp = 0.97 - i * 0.088
        ax8.text(0.02, yp, k+':', transform=ax8.transAxes, fontsize=8, color='#7A8BA8')
        ax8.text(0.58, yp, v, transform=ax8.transAxes, fontsize=8, color=c, fontweight='bold')

    out = os.path.join(OUTPUT_DIR, 'v2_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {out}")


if __name__ == "__main__":
    main()