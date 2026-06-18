#!/usr/bin/env python3
"""
Heart Cell Atlas - Potentia Analysis Script (Multiple n_neighbors, with Harmony + UMAP/t-SNE)
- Uses all genes for PCA
- Harmony integration on 'cell_source' and 'donor' (once)
- Loops over n_neighbors = [5, 10, 15, 20, 25, 30]
- For each n_neighbors, computes UMAP, t-SNE, Potentia (t=1,10,100,1000)
- Saves results in subdirectories: n_neighbors_5/, n_neighbors_10/, ...
"""

import scanpy as sc
import numpy as np
import pandas as pd
import potentia
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
import warnings
import os
import time

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================================
# Configuration
# ============================================================================
DATA_PATH = 'hca_subsampled_20k.h5ad'
BASE_OUTPUT_DIR = 'heart_potentia_results'
N_NEIGHBORS_LIST = [5, 10, 15, 20, 25, 30]
T_VALUES = [1, 10, 100, 1000]
N_SLOW_FEATURES = 10
N_SPECTRAL_EIGS = 21
N_PERM = 199
PCA_N = 50

# Harmony settings
USE_HARMONY = True
HARMONY_KEYS = ['cell_source', 'donor']

os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

# ============================================================================
# Helper functions
# ============================================================================
def compute_permanova(dist_matrix, groups, n_perm, method_name="", group_name=""):
    n = len(groups)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    
    SS_total = np.sum(dist_matrix**2) / n
    
    SS_within = 0.0
    for g in unique_groups:
        idx = np.where(groups == g)[0]
        if len(idx) <= 1:
            continue
        d_sub = dist_matrix[np.ix_(idx, idx)]
        SS_within += np.sum(d_sub**2) / len(idx)
    
    SS_between = SS_total - SS_within
    df_between = n_groups - 1
    df_within = n - n_groups
    F_obs = (SS_between / df_between) / (SS_within / df_within) if SS_within > 0 else np.inf
    
    perm_F = []
    print(f"  PERMANOVA {method_name} ({group_name}): {n_perm} permutations...")
    start_time = time.time()
    for i in range(n_perm):
        if n_perm >= 10 and (i+1) % max(1, n_perm//10) == 0:
            elapsed = time.time() - start_time
            remaining = (elapsed / (i+1)) * (n_perm - (i+1))
            print(f"    Progress: {(i+1)/n_perm*100:.0f}% | Remaining: {remaining:.1f}s")
        
        perm_groups = np.random.permutation(groups)
        SS_within_perm = 0.0
        for g in unique_groups:
            idx = np.where(perm_groups == g)[0]
            if len(idx) <= 1:
                continue
            d_sub = dist_matrix[np.ix_(idx, idx)]
            SS_within_perm += np.sum(d_sub**2) / len(idx)
        SS_between_perm = SS_total - SS_within_perm
        F_perm = (SS_between_perm / df_between) / (SS_within_perm / df_within) if SS_within_perm > 0 else np.inf
        perm_F.append(F_perm)
    
    p_value = (np.sum(np.array(perm_F) >= F_obs) + 1) / (n_perm + 1)
    R2 = SS_between / SS_total
    print(f"    R2 = {R2:.4f}, p = {p_value:.6f}\n")
    return R2, p_value


# ============================================================================
# 1. Load and preprocess data (once)
# ============================================================================
print("="*70)
print("Heart Cell Atlas - Potentia Analysis (Multiple n_neighbors)")
print(f"n_neighbors list: {N_NEIGHBORS_LIST}")
if USE_HARMONY:
    print(f"Harmony integration ON: {HARMONY_KEYS}")
else:
    print("Harmony integration OFF")
print("="*70)

print("\n1. Loading data...")
adata_raw = sc.read_h5ad(DATA_PATH)
print(f"   Raw data: {adata_raw.n_obs} cells, {adata_raw.n_vars} genes")

# Filter out NotAssigned and doublets
print("\n2. Filtering cells...")
keep_mask = ~adata_raw.obs['cell_type'].isin(['NotAssigned', 'doublets'])
adata_raw = adata_raw[keep_mask].copy()
print(f"   After filtering: {adata_raw.n_obs} cells")

# Normalize and log (all genes)
sc.pp.normalize_total(adata_raw, target_sum=1e4)
sc.pp.log1p(adata_raw)

# Compute PCA on all genes (once)
print(f"\n3. Computing PCA on all {adata_raw.n_vars} genes...")
sc.tl.pca(adata_raw, n_comps=PCA_N, use_highly_variable=False, svd_solver='randomized')
print(f"   PCA: {PCA_N} components, variance ratio sum: {adata_raw.uns['pca']['variance_ratio'].sum():.3f}")

# Ensure categorical columns
categorical_cols = ['cell_type', 'cell_states', 'age_group', 'cell_source', 'donor', 'gender']
for col in categorical_cols:
    if col in adata_raw.obs.columns:
        adata_raw.obs[col] = adata_raw.obs[col].astype('category')

# ----------------------------------------------------------------------------
# 4. Optional: Harmony batch correction (once)
# ----------------------------------------------------------------------------
if USE_HARMONY:
    print(f"\n4. Applying Harmony correction on {HARMONY_KEYS}...")
    try:
        import harmonypy
    except ImportError:
        raise ImportError("Please install harmonypy: pip install harmonypy")
    
    # Prepare data for Harmony: matrix (cells x pcs), metadata DataFrame
    data_mat = adata_raw.obsm['X_pca'].copy()
    meta_data = adata_raw.obs[HARMONY_KEYS].copy()
    
    ho = harmonypy.run_harmony(data_mat, meta_data, HARMONY_KEYS,
                               max_iter_harmony=20, verbose=True)
    # Z_corr has shape (n_cells, n_pcs)
    adata_raw.obsm['X_pca_harmony'] = ho.Z_corr
    adata_raw.obsm['X_pca'] = ho.Z_corr  # replace original PCA with corrected
    print("   Harmony completed. PCA replaced with integrated coordinates.")

# Base data with PCA (and Harmony) ready
adata_base = adata_raw.copy()

# ============================================================================
# 5. Loop over n_neighbors values
# ============================================================================
grouping_vars = ['cell_type', 'donor', 'gender', 'age_group', 'cell_source']

for n_neighbors in N_NEIGHBORS_LIST:
    print("\n" + "="*70)
    print(f"PROCESSING n_neighbors = {n_neighbors}")
    print("="*70)
    
    out_dir = os.path.join(BASE_OUTPUT_DIR, f"n_neighbors_{n_neighbors}")
    os.makedirs(out_dir, exist_ok=True)
    
    adata = adata_base.copy()
    
    # ------------------------------------------------------------------------
    # Compute neighbor graph, UMAP and t-SNE
    # ------------------------------------------------------------------------
    print(f"\n   Computing neighbor graph (k={n_neighbors})...")
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep='X_pca')
    print("   Computing UMAP...")
    sc.tl.umap(adata, n_components=2)
    print("   Computing t-SNE...")
    sc.tl.tsne(adata, n_pcs=PCA_N)
    
    # Save UMAP and t-SNE coordinates
    umap_coords = adata.obsm['X_umap']
    tsne_coords = adata.obsm['X_tsne']
    
    umap_df = pd.DataFrame({
        'cell_id': np.arange(len(umap_coords)),
        'umap1': umap_coords[:, 0],
        'umap2': umap_coords[:, 1],
        'cell_type': adata.obs['cell_type'].values,
        'cell_source': adata.obs['cell_source'].values,
        'donor': adata.obs['donor'].values,
        'gender': adata.obs['gender'].values,
        'age_group': adata.obs['age_group'].values
    })
    tsne_df = pd.DataFrame({
        'cell_id': np.arange(len(tsne_coords)),
        'tsne1': tsne_coords[:, 0],
        'tsne2': tsne_coords[:, 1],
        'cell_type': adata.obs['cell_type'].values,
        'cell_source': adata.obs['cell_source'].values,
        'donor': adata.obs['donor'].values,
        'gender': adata.obs['gender'].values,
        'age_group': adata.obs['age_group'].values
    })
    umap_df.to_csv(os.path.join(out_dir, 'umap_coords.csv'), index=False)
    tsne_df.to_csv(os.path.join(out_dir, 'tsne_coords.csv'), index=False)
    print(f"   Saved UMAP and t-SNE coordinates to {out_dir}")
    
    # PERMANOVA for UMAP and t-SNE
    print("\n   Computing PERMANOVA for UMAP and t-SNE...")
    dist_umap = squareform(pdist(umap_coords, metric='euclidean')).astype(np.float32)
    dist_tsne = squareform(pdist(tsne_coords, metric='euclidean')).astype(np.float32)
    
    umap_tsne_results = []
    for gvar in grouping_vars:
        if gvar not in adata.obs.columns:
            continue
        groups = adata.obs[gvar].astype(str).values
        
        R2_umap, p_umap = compute_permanova(dist_umap, groups, N_PERM,
                                            method_name="UMAP", group_name=gvar)
        umap_tsne_results.append({'method': 'UMAP', 'grouping': gvar, 'R2': R2_umap, 'p_value': p_umap})
        
        R2_tsne, p_tsne = compute_permanova(dist_tsne, groups, N_PERM,
                                            method_name="t-SNE", group_name=gvar)
        umap_tsne_results.append({'method': 't-SNE', 'grouping': gvar, 'R2': R2_tsne, 'p_value': p_tsne})
    
    umap_tsne_df = pd.DataFrame(umap_tsne_results)
    umap_tsne_df.to_csv(os.path.join(out_dir, 'umap_tsne_permanova.csv'), index=False)
    
    # ------------------------------------------------------------------------
    # Run Potentia for each diffusion time (t)
    # ------------------------------------------------------------------------
    all_permanova = []
    all_radial_results = []
    u_pca_all = []
    
    for t in T_VALUES:
        print(f"\n   Potentia: n_neighbors={n_neighbors}, t={t}")
        adata_t = adata.copy()
        
        potentia.potentia(
            adata_t,
            n_neighbors=n_neighbors,
            n_slow_features=N_SLOW_FEATURES,
            n_spectral_decomposition_features=N_SPECTRAL_EIGS,
            diffusion_time=t,
            n_landmarks=10000,
            embedding_method='proj_kernel',
            kernel_mode='angular',
            kernel_sigma=0.5,
            radial_mode='log',
            radial_scale=1.0,
            use_gpu=False,
            copy=False
        )
        
        stage2 = adata_t.uns['potentia']['stage2']
        eigvals = np.array(stage2['eigvals'])
        psi = adata_t.obsm['X_psi']
        
        M = N_SLOW_FEATURES
        if psi.shape[1] <= M:
            M = psi.shape[1] - 1
            print(f"   Warning: Only {M+1} eigenvectors, adjusting M to {M}")
        
        eta = psi[:, 1:M+1] * np.sqrt(eigvals[1:M+1]**t).reshape(1, -1)
        r = np.linalg.norm(eta, axis=1)
        log_r = np.log(r + 1e-8)
        u = eta / r[:, np.newaxis]
        
        adata_t.obs['log_radial'] = log_r
        adata_t.obsm['u'] = u
        
        h5ad_path = os.path.join(out_dir, f'heart_potentia_t{t}.h5ad')
        adata_t.write_h5ad(h5ad_path, compression='gzip')
        np.save(os.path.join(out_dir, f'u_vectors_t{t}.npy'), u)
        
        # Radial comparisons
        radial_comparisons = []
        for ct in adata_t.obs['cell_type'].cat.categories:
            ct_mask = adata_t.obs['cell_type'] == ct
            ct_states = adata_t[ct_mask].obs['cell_states'].dropna().unique()
            if len(ct_states) < 2:
                continue
            for i, state1 in enumerate(ct_states):
                for state2 in ct_states[i+1:]:
                    vals1 = adata_t[(adata_t.obs['cell_type'] == ct) & 
                                   (adata_t.obs['cell_states'] == state1)].obs['log_radial'].values
                    vals2 = adata_t[(adata_t.obs['cell_type'] == ct) & 
                                   (adata_t.obs['cell_states'] == state2)].obs['log_radial'].values
                    if len(vals1) > 0 and len(vals2) > 0:
                        try:
                            stat, p = mannwhitneyu(vals1, vals2, alternative='two-sided')
                        except ValueError:
                            p = np.nan
                        effect = np.mean(vals1) - np.mean(vals2)
                        radial_comparisons.append({
                            'diffusion_time': t, 'cell_type': ct, 'state1': state1, 'state2': state2,
                            'p_value': p, 'effect_size': effect, 'mean1': np.mean(vals1),
                            'mean2': np.mean(vals2), 'n1': len(vals1), 'n2': len(vals2)
                        })
        radial_df = pd.DataFrame(radial_comparisons)
        all_radial_results.append(radial_df)
        radial_df.to_csv(os.path.join(out_dir, f'radial_comparisons_t{t}.csv'), index=False)
        
        # PCA of u to 2D
        pca_u = PCA(n_components=2, random_state=42)
        u_2d = pca_u.fit_transform(u)
        u_pca_df = pd.DataFrame({
            'cell_id': np.arange(len(u_2d)), 'diffusion_time': t,
            'u_pca1': u_2d[:, 0], 'u_pca2': u_2d[:, 1],
            'cell_type': adata_t.obs['cell_type'].values,
            'cell_states': adata_t.obs['cell_states'].values,
            'age_group': adata_t.obs['age_group'].values,
            'cell_source': adata_t.obs['cell_source'].values,
            'donor': adata_t.obs['donor'].values,
            'gender': adata_t.obs['gender'].values
        })
        u_pca_all.append(u_pca_df)
        u_pca_df.to_csv(os.path.join(out_dir, f'u_pca_2d_t{t}.csv'), index=False)
        
        # PERMANOVA on u PCA 2D
        dist_pca = squareform(pdist(u_2d, metric='euclidean')).astype(np.float32)
        for gvar in grouping_vars:
            if gvar not in adata_t.obs.columns:
                continue
            groups = adata_t.obs[gvar].astype(str).values
            R2, p = compute_permanova(dist_pca, groups, N_PERM,
                                     method_name=f"Potentia_n{n_neighbors}_t{t}", group_name=gvar)
            all_permanova.append({
                'n_neighbors': n_neighbors, 'diffusion_time': t, 'method': 'Potentia',
                'distance': 'u_pca_2d_euclidean', 'grouping': gvar, 'R2': R2, 'p_value': p
            })
    
    # Save combined
    permanova_df = pd.DataFrame(all_permanova)
    permanova_df.to_csv(os.path.join(out_dir, 'potentia_permanova.csv'), index=False)
    
    full_permanova = permanova_df.to_dict('records')
    for _, row in umap_tsne_df.iterrows():
        full_permanova.append({
            'n_neighbors': n_neighbors, 'diffusion_time': 'NA', 'method': row['method'],
            'distance': 'euclidean_2d', 'grouping': row['grouping'], 'R2': row['R2'], 'p_value': row['p_value']
        })
    pd.DataFrame(full_permanova).to_csv(os.path.join(out_dir, 'permanova_all_results.csv'), index=False)
    
    radial_all = pd.concat(all_radial_results, ignore_index=True)
    radial_all.to_csv(os.path.join(out_dir, 'radial_all_comparisons.csv'), index=False)
    
    u_pca_combined = pd.concat(u_pca_all, ignore_index=True)
    u_pca_combined.to_csv(os.path.join(out_dir, 'u_pca_2d_all.csv'), index=False)
    
    summary_pivot = permanova_df.pivot_table(index='grouping', columns='diffusion_time', values='R2')
    summary_pivot.to_csv(os.path.join(out_dir, 'potentia_R2_summary.csv'))
    
    print(f"\nResults for n_neighbors={n_neighbors} saved in: {out_dir}")

print("\n" + "="*70)
print("All analyses completed successfully.")
print("="*70)
