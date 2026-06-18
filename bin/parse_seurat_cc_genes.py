#!/usr/bin/env python3
"""
解析 Seurat 的 cc.genes.updated.2019.rda 文件，提取细胞周期基因列表。

使用方法：
    python parse_seurat_cc_genes.py cc.genes.updated.2019.rda [--outdir OUTPUT_DIR]

依赖：
    - pyreadr (自动安装)
"""

import os
import sys
import argparse
import subprocess
import tempfile


def install_package(package):
    """尝试安装缺失的 Python 包"""
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def main():
    parser = argparse.ArgumentParser(description="解析 Seurat cc.genes.updated.2019.rda 文件")
    parser.add_argument("rda_file", help="输入 .rda 文件路径")
    parser.add_argument("--outdir", "-o", default=".", help="输出目录（默认为当前目录）")
    args = parser.parse_args()

    # 检查并安装 pyreadr
    try:
        import pyreadr
    except ImportError:
        print("未找到 pyreadr，正在安装...")
        install_package("pyreadr")
        import pyreadr

    # 读取 .rda 文件
    print(f"正在读取 {args.rda_file} ...")
    result = pyreadr.read_r(args.rda_file)

    # 查看文件中的对象名称
    print("文件中包含的对象：", list(result.keys()))

    # Seurat 的 cc.genes.updated.2019.rda 包含一个名为 'cc.genes.updated.2019' 的列表
    cc_genes = result.get("cc.genes.updated.2019")
    if cc_genes is None:
        # 有些版本可能直接解包为多个对象，尝试常见名称
        cc_genes = result.get("cc.genes")
    if cc_genes is None:
        raise KeyError("未在 .rda 文件中找到细胞周期基因数据，请检查文件内容。")

    # cc_genes 是一个 pandas DataFrame，实际上是一列列表
    # 通常结构：cc_genes['s.genes'] 和 cc_genes['g2m.genes'] 是 Series，每个 Series 包含基因名
    s_genes = []
    g2m_genes = []

    # 尝试直接访问
    if hasattr(cc_genes, "s.genes"):
        s_genes = cc_genes["s.genes"].tolist()
    elif "s.genes" in cc_genes:
        s_genes = cc_genes["s.genes"].tolist()

    if hasattr(cc_genes, "g2m.genes"):
        g2m_genes = cc_genes["g2m.genes"].tolist()
    elif "g2m.genes" in cc_genes:
        g2m_genes = cc_genes["g2m.genes"].tolist()

    # 如果上述方式失败，可能是 R 列表结构不同，尝试递归查找
    if not s_genes or not g2m_genes:
        print("尝试备用解析方法...")
        # 遍历 result 中的所有对象
        for key, df in result.items():
            if isinstance(df, pd.DataFrame):
                for col in df.columns:
                    if 's.genes' in col or 's_genes' in col:
                        s_genes = df[col].dropna().astype(str).tolist()
                    if 'g2m.genes' in col or 'g2m_genes' in col:
                        g2m_genes = df[col].dropna().astype(str).tolist()

    if not s_genes:
        raise ValueError("未能提取 S 期基因列表。")
    if not g2m_genes:
        raise ValueError("未能提取 G2/M 期基因列表。")

    # 去除可能的缺失值（NaN）并去重
    s_genes = [str(g) for g in s_genes if pd.notna(g)]
    g2m_genes = [str(g) for g in g2m_genes if pd.notna(g)]
    s_genes = list(set(s_genes))
    g2m_genes = list(set(g2m_genes))

    print(f"成功提取 S 期基因: {len(s_genes)} 个")
    print(f"成功提取 G2/M 期基因: {len(g2m_genes)} 个")

    # 输出到文件
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    s_file = os.path.join(outdir, "s_genes.txt")
    g2m_file = os.path.join(outdir, "g2m_genes.txt")

    with open(s_file, "w") as f:
        f.write("\n".join(sorted(s_genes)))
    with open(g2m_file, "w") as f:
        f.write("\n".join(sorted(g2m_genes)))

    print(f"S 期基因已保存至: {s_file}")
    print(f"G2/M 期基因已保存至: {g2m_file}")


if __name__ == "__main__":
    # 导入 pandas 用于备用解析
    try:
        import pandas as pd
    except ImportError:
        install_package("pandas")
        import pandas as pd
    main()
