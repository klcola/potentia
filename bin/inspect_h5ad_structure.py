#!/usr/bin/env python3
"""
检查h5ad文件结构，了解Potentia结果存储格式
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import scanpy as sc
import numpy as np

# 检查h5ad文件
h5ad_file = '/home/kongl/do_test_potentia/spleen/results.h5ad'

print(f"检查文件: {h5ad_file}")

# 读取h5ad文件
adata = sc.read_h5ad(h5ad_file)

print(f"AnnData对象结构:")
print(f"  细胞数量: {adata.n_obs}")
print(f"  基因数量: {adata.n_vars}")
print(f"  obs 列: {list(adata.obs.columns)}")
print(f"  var 列: {list(adata.var.columns)}")
print(f"  obsm 键: {list(adata.obsm.keys())}")
print(f"  uns 键: {list(adata.uns.keys())}")

# 检查potentia相关数据
if 'potentia' in adata.uns:
    print(f"\npotentia uns结构:")
    potentia_uns = adata.uns['potentia']
    print(f"  potentia uns中的键: {list(potentia_uns.keys())}")
    
    if 'spectral_results' in potentia_uns:
        spectral_results = potentia_uns['spectral_results']
        print(f"  spectral_results中的键: {list(spectral_results.keys())}")
        
        if 'eigenvalues' in spectral_results:
            eigenvalues = spectral_results['eigenvalues']
            print(f"  特征值形状: {eigenvalues.shape}")
            print(f"  前10个特征值: {eigenvalues[:10]}")

# 检查特征向量
print(f"\n特征向量检查:")
for key in adata.obsm.keys():
    if 'phi' in key.lower() or 'psi' in key.lower() or 'slow' in key.lower() or 'potentia' in key.lower():
        print(f"  {key}: 形状 {adata.obsm[key].shape}")

# 检查X_phi和X_psi
if 'X_phi' in adata.obsm:
    print(f"  X_phi (右特征向量) 形状: {adata.obsm['X_phi'].shape}")
    
if 'X_psi' in adata.obsm:
    print(f"  X_psi (左特征向量) 形状: {adata.obsm['X_psi'].shape}")

if 'X_slow' in adata.obsm:
    print(f"  X_slow 形状: {adata.obsm['X_slow'].shape}")

if 'X_potentia' in adata.obsm:
    print(f"  X_potentia 形状: {adata.obsm['X_potentia'].shape}")

print(f"\n完整的uns结构:")
for key, value in adata.uns.items():
    print(f"  {key}: {type(value)}")
    if isinstance(value, dict):
        print(f"    子键: {list(value.keys())}")