#!/usr/bin/env python3
"""
单细胞转录组标准处理流程（Scanpy）

输入：符合 AnnData 格式的 h5ad 文件
输出：指定目录，包含 PCA、tSNE、UMAP、Diffusion Map 及伪时间着色的降维图

用法示例：
    python scanpy_process.py input.h5ad output_dir --min_genes 200 --n_top_genes 2000 --n_pcs 50
"""

import argparse
import os
import sys
import scanpy as sc
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description="Scanpy 标准流程处理单细胞数据并生成降维图")
    parser.add_argument("input_file", type=str, help="输入的 h5ad 文件路径")
    parser.add_argument("output_dir", type=str, help="输出目录（图片将保存于此）")
    parser.add_argument("--min_genes", type=int, default=200, help="每个细胞最少表达的基因数（默认 200）")
    parser.add_argument("--min_cells", type=int, default=3, help="每个基因最少出现的细胞数（默认 3）")
    parser.add_argument("--n_top_genes", type=int, default=2000, help="高变基因数量（默认 2000）")
    parser.add_argument("--n_pcs", type=int, default=50, help="PCA 主成分数量（默认 50）")
    parser.add_argument("--resolution", type=float, default=1.0, help="Leiden 聚类分辨率（默认 1.0）")
    parser.add_argument("--root_cell", type=str, default=None,
                        help="DPT 根细胞（可以是细胞索引号或条形码，若不指定则使用默认根）")
    parser.add_argument("--fig_format", type=str, default="png", choices=["png", "pdf", "svg"], help="图片格式（默认 png）")
    parser.add_argument("--dpi", type=int, default=150, help="图片分辨率（默认 150）")
    return parser.parse_args()

def main():
    args = parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 配置 Scanpy 图像输出目录和格式
    sc.settings.figdir = args.output_dir
    sc.settings.autoshow = False          # 不自动显示图像，直接保存
    sc.settings.dpi = args.dpi

    # 读取数据
    print("读取数据...")
    adata = sc.read_h5ad(args.input_file)

    # ---------- 预处理 ----------
    print("基本过滤...")
    sc.pp.filter_cells(adata, min_genes=args.min_genes)
    sc.pp.filter_genes(adata, min_cells=args.min_cells)

    # 计算线粒体基因百分比（可选，但不影响主要流程，仅用于可能的质量控制）
    adata.var["mt"] = adata.var_names.str.startswith(("MT-", "mt-"))  # 常见线粒体基因前缀
    if adata.var["mt"].any():
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        print("线粒体基因比例已计算，可在后续图中使用 'pct_counts_mt' 着色")

    print("归一化与对数变换...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    print("鉴定高变基因...")
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_top_genes, flavor="seurat_v3")
    # 保留高变基因用于后续分析（可选，但推荐）
    adata.raw = adata  # 保存原始对数化数据以备后用
    adata = adata[:, adata.var.highly_variable]

    print("数据缩放...")
    sc.pp.scale(adata, max_value=10)

    # ---------- 降维与聚类 ----------
    print("运行 PCA...")
    sc.tl.pca(adata, svd_solver="arpack", n_comps=args.n_pcs)

    print("构建邻域图...")
    sc.pp.neighbors(adata, n_pcs=args.n_pcs)

    print("运行 UMAP...")
    sc.tl.umap(adata)

    print("运行 t-SNE...")
    sc.tl.tsne(adata, use_rep="X_pca")  # 基于 PCA 结果运行 tSNE 加速

    print("Leiden 聚类...")
    sc.tl.leiden(adata, resolution=args.resolution, key_added="leiden")

    # ---------- 扩散图与伪时间 ----------
    #print("运行 Diffusion Map...")
    #sc.tl.diffmap(adata)

    #print("计算 DPT 伪时间...")
    #if args.root_cell is not None:
    #    # 尝试将 root_cell 转换为索引（若输入为数字字符串）
    #    try:
    #        root_idx = int(args.root_cell)
    #    except ValueError:
    #        # 否则视为细胞条形码，查找其位置
    #        if args.root_cell in adata.obs_names:
    #            root_idx = list(adata.obs_names).index(args.root_cell)
    #        else:
    #            print(f"错误：未找到根细胞条形码 '{args.root_cell}'", file=sys.stderr)
    #            sys.exit(1)
    #    sc.tl.dpt(adata, root_cell=root_idx)
    #else:
    #    sc.tl.dpt(adata)  # 使用默认根（第一个细胞）

    # ---------- 绘图与保存 ----------
    # 定义公共着色变量：可使用聚类结果和伪时间
    #color_groups = ["leiden", "Celltype", "Timepoint"]
    color_groups = ["cell_type", "broad_cell_class"]

    # 1. PCA
    print("保存 PCA 图...")
    sc.pl.pca(adata, color=color_groups, wspace=0.4, ncols=2, save=f"_pca.{args.fig_format}", show=False)

    # 2. tSNE
    print("保存 tSNE 图...")
    sc.pl.tsne(adata, color=color_groups, wspace=0.4, ncols=2, save=f"_tsne.{args.fig_format}", show=False)

    # 3. UMAP
    print("保存 UMAP 图...")
    sc.pl.umap(adata, color=color_groups, wspace=0.4, ncols=2, save=f"_umap.{args.fig_format}", show=False)

    # 4. Diffusion Map（用伪时间着色）
    #print("保存 Diffusion Map 图...")
    #sc.pl.diffmap(adata, color="dpt_pseudotime", color_map="viridis", save=f"_diffmap.{args.fig_format}", show=False)

    # 额外可选：绘制伪时间分布（小提琴图）
    #print("保存伪时间分布图...")
    #sc.pl.violin(adata, keys="dpt_pseudotime", groupby="leiden", rotation=90, save=f"_dpt_violin.{args.fig_format}", show=False)

    print(f"所有图像已保存至: {args.output_dir}")

if __name__ == "__main__":
    main()
