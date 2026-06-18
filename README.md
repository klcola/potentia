# Potentia

基于谱分解的单细胞转录组细胞状态动力学推断计算框架。

## 概述

Potentia 通过三个算法阶段从静态基因表达数据重建动态演化过程：

1. **阶段 1 - 图构建**：自适应带宽的多尺度拓扑图
2. **阶段 2 - 谱提取**：扩散算子的谱分解
3. **阶段 3 - 嵌入**：预测势距离嵌入

## 安装

```bash
# 基础安装（仅 CPU）
pip install -e .

# 安装开发依赖（测试、代码检查）
pip install -e ".[dev]"

# 安装 GPU 支持
pip install -e ".[gpu]"

# 安装所有依赖
pip install -e ".[all]"
```

## 快速开始

### Python API

```python
import scanpy as sc
import potentia as pt

# 加载和预处理数据
adata = sc.datasets.pbmc3k()
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata)

# 运行 Potentia
pt.tl.potentia(adata, n_neighbors=30, n_slow_features=10, diffusion_time=10)

# 结果存储位置：
# adata.obsm['X_potentia']      - 2D 嵌入
# adata.obsm['X_slow']          - 慢特征（细胞身份）
# adata.obsm['X_fast']          - 快特征（细胞状态）
```

### 命令行界面

Potentia 提供分阶段的命令行工具，支持灵活的工作流程：

```bash
# 查看帮助
potentia --help
potentia stage1 --help
potentia stage3-proj-kernel --help
```

#### 分阶段运行

```bash
# 阶段 1：图构建（支持预处理）
potentia stage1 input.h5ad --output stage1.h5ad --preprocess

# 阶段 2：谱分解
potentia stage2 stage1.h5ad --output stage2.h5ad --n-slow-features 10

# 阶段 3：嵌入（多种方法可选）
potentia stage3-spectral stage2.h5ad --output results.h5ad
potentia stage3-proj-mds stage2.h5ad --output results.h5ad
potentia stage3-proj-kernel stage2.h5ad --output results.h5ad
```

#### 阶段 3 嵌入方法

| 命令 | 方法 | 说明 |
|------|------|------|
| `stage3-spectral` | original | 原始谱势距离嵌入 |
| `stage3-proj-mds` | proj_mds | 射影 Landmark MDS 嵌入 |
| `stage3-proj-kernel` | proj_kernel | 射影核谱嵌入 |

#### stage3-proj-kernel 参数

```bash
potentia stage3-proj-kernel input.h5ad --output results.h5ad \
    --diffusion-time 10 \
    --n-landmarks 5000 \
    --kernel-mode projective \
    --kernel-sigma 0.5
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--diffusion-time` | 10 | 扩散时间（预测滤波的时间范围） |
| `--n-landmarks` | 5000 | 地标点数量（大规模数据集） |
| `--kernel-mode` | angular | 核模式：`angular`（仅方向）或 `projective`（包含径向） |
| `--kernel-sigma` | 0.5 | 核带宽参数 |

**核模式说明：**
- `angular`：仅基于方向余弦 `|u_i·u_j|`，忽略径向幅度
- `projective`：使用完整射影距离 `D² = r_i² + r_j² - 2r_i r_j|u_i·u_j|`

## 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_neighbors` | 30 | kNN 图邻居数 |
| `n_slow_features` | 10 | 慢特征数量（细胞身份） |
| `n_spectral_features` | 21 | 谱分解总特征数 |
| `diffusion_time` | 10 | 预测滤波的时间范围 |
| `n_landmarks` | 5000 | 大规模 MDS 的地标点数 |
| `embedding_method` | proj_mds | 嵌入方法：`original`、`proj_mds`、`proj_kernel` |
| `kernel_mode` | angular | 核模式（仅 proj_kernel） |
| `kernel_sigma` | 0.5 | 核带宽（仅 proj_kernel） |

## 数学基础

- **慢模式**（特征值接近 1）：表示稳定的细胞身份
- **快模式**（特征值远小于 1）：表示瞬态细胞状态
- **权重函数**：`w(λ) = λ^t / (1-λ)` 强调稳定身份特征

## 数据结构

结果存储在 AnnData 对象中：

| 位置 | 内容 |
|------|------|
| `adata.obsm['X_potentia']` | 2D 嵌入坐标 |
| `adata.obsm['X_phi']` | 右特征向量 |
| `adata.obsm['X_psi']` | 左特征向量 |
| `adata.obsm['X_slow']` | 慢特征（细胞身份） |
| `adata.obsm['X_fast']` | 快特征（细胞状态） |
| `adata.obs['potential']` | 势函数 U |
| `adata.obsm['vector_field']` | 向量场 b |
| `adata.uns['potentia']` | 谱结果和参数 |

## 插件系统

```bash
# 查看可用插件
potentia plugin --help

# 运行插件
potentia plugin embedding input.h5ad --color celltype --save plot.png
```

## 许可证

MIT License
