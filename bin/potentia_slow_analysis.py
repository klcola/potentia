#!/usr/bin/env python3
"""
Potentia 慢变量分析命令行接口

该脚本允许用户独立运行慢变量分析功能，无需运行完整的 Potentia 流程。
支持从 pickle 文件或 h5ad 文件输入谱分解结果。
"""

import argparse
import pickle
import numpy as np
import os
import sys

# 添加 potentia 包路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from potentia.core.stage2_diagnostic import SlowVariableAnalyzer


def extract_spectral_results_from_h5ad(h5ad_file, verbose=False):
    """
    从h5ad文件中提取谱分解结果和obs数据
    
    Parameters:
    -----------
    h5ad_file : str
        h5ad文件路径
    verbose : bool
        是否显示详细输出
        
    Returns:
    --------
    spectral_results : dict
        谱分解结果字典
    adata : AnnData
        完整的AnnData对象（包含obs数据）
    """
    try:
        import scanpy as sc
    except ImportError:
        raise ImportError("scanpy 库未安装，无法读取 h5ad 文件")
    
    # 读取h5ad文件
    if verbose:
        print(f"读取 h5ad 文件: {h5ad_file}")
    
    adata = sc.read_h5ad(h5ad_file)
    
    if verbose:
        print(f"  细胞数量: {adata.n_obs}")
        print(f"  基因数量: {adata.n_vars}")
    
    # 检查是否包含 Potentia 结果
    if 'potentia' not in adata.uns:
        raise ValueError("h5ad 文件中未找到 Potentia 结果")
    
    # 检查谱分解结果
    potentia_uns = adata.uns['potentia']
    if 'spectral_results' not in potentia_uns:
        raise ValueError("h5ad 文件中未找到 spectral_results")
    
    spectral_results = potentia_uns['spectral_results']
    if 'eigenvalues' not in spectral_results:
        raise ValueError("h5ad 文件中未找到特征值")
    
    # 尝试从不同的位置提取特征向量
    eigenvalues = spectral_results['eigenvalues']
    
    # 优先从obsm中提取特征向量
    if 'X_phi' in adata.obsm and 'X_psi' in adata.obsm:
        eigvecs_right = adata.obsm['X_phi']  # 右特征向量
        eigvecs_left = adata.obsm['X_psi']   # 左特征向量
    elif 'X_potentia' in adata.obsm:
        # 使用X_potentia作为特征向量
        eigvecs_right = adata.obsm['X_potentia']
        eigvecs_left = adata.obsm['X_potentia']  # 假设左右特征向量相同
        if verbose:
            print(f"  从X_potentia提取特征向量，形状: {eigvecs_right.shape}")
    elif 'U' in spectral_results:
        # 如果obsm中没有，尝试从spectral_results的U中提取
        U = spectral_results['U']
        # 检查U的形状，如果是1D则不能使用
        if U.ndim == 1:
            raise ValueError("U矩阵是1维的，无法提取慢变量特征向量")
        # 假设U包含所有特征向量
        eigvecs_right = U
        eigvecs_left = U  # 对于对称矩阵，左右特征向量相同
        if verbose:
            print(f"  从U矩阵提取特征向量，形状: {U.shape}")
    else:
        raise ValueError("h5ad 文件中未找到特征向量 (检查X_phi/X_psi/X_potentia或spectral_results['U'])")
    
    # 获取慢变量数量
    n_slow_features = spectral_results.get('n_slow_features', 
                                          min(10, len(eigenvalues) - 1))
    
    # 构建标准格式的谱分解结果
    spectral_results_standard = {
        'eigvals': eigenvalues,
        'eigvecs_right': eigvecs_right,
        'eigvecs_left': eigvecs_left,
        'n_slow_features': n_slow_features,
        'n_spectral_decomposition_features': len(eigenvalues)
    }
    
    if verbose:
        print(f"  特征值数量: {len(eigenvalues)}")
        print(f"  右特征向量形状: {eigvecs_right.shape}")
        print(f"  左特征向量形状: {eigvecs_left.shape}")
        print(f"  慢变量数量: {n_slow_features}")
        
        # 显示obs列信息
        if hasattr(adata, 'obs') and adata.obs is not None:
            print(f"  obs列数量: {adata.obs.shape[1]}")
            print(f"  obs列名: {list(adata.obs.columns)}")
    
    return spectral_results_standard, adata


def main():
    parser = argparse.ArgumentParser(
        description='Potentia Slow Variable Analysis CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 从 pickle 文件分析
  python potentia_slow_analysis.py --spectral-results spectral_results.pkl
  
  # 从 h5ad 文件分析
  python potentia_slow_analysis.py --h5ad-file results.h5ad
  
  # 指定参数
  python potentia_slow_analysis.py --h5ad-file results.h5ad --eigenvector-type left --n-slow 15
  python potentia_slow_analysis.py --h5ad-file results.h5ad --labels cell_labels.npy --output-dir ./my_analysis
"""
    )
    
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--spectral-results', 
                           help='包含 spectral_results 字典的 pickle 文件路径')
    input_group.add_argument('--h5ad-file', 
                           help='包含 Potentia 结果的 h5ad 文件路径')
    parser.add_argument('--eigenvector-type', default='right', 
                        choices=['right', 'left'],
                        help='使用的特征向量类型 (默认: right)')
    parser.add_argument('--n-slow', type=int, default=None,
                        help='分析的慢变量数量 (默认: 使用谱分解结果中的设置)')
    parser.add_argument('--output-dir', default='./slow_analysis',
                        help='结果输出目录 (默认: ./slow_analysis)')
    parser.add_argument('--labels', 
                        help='包含细胞标签的 npy 文件路径 (可选)')
    parser.add_argument('--use-log', action='store_true',
                        help='对慢变量进行对数变换')
    parser.add_argument('--random-state', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--verbose', action='store_true',
                        help='显示详细输出')
    parser.add_argument('--color', 
                        help='根据h5ad文件中的obs列对细胞进行着色 (仅支持h5ad文件输入)')
    
    args = parser.parse_args()
    
    # 验证输入文件
    if args.spectral_results:
        if not os.path.exists(args.spectral_results):
            print(f"错误: 谱分解结果文件不存在: {args.spectral_results}")
            sys.exit(1)
    elif args.h5ad_file:
        if not os.path.exists(args.h5ad_file):
            print(f"错误: h5ad 文件不存在: {args.h5ad_file}")
            sys.exit(1)
    
    if args.labels and not os.path.exists(args.labels):
        print(f"错误: 标签文件不存在: {args.labels}")
        sys.exit(1)
    
    # 加载谱分解结果
    spectral_results = None
    try:
        if args.spectral_results:
            # 从 pickle 文件加载
            with open(args.spectral_results, 'rb') as f:
                spectral_results = pickle.load(f)
            
            if args.verbose:
                print(f"成功从 pickle 文件加载谱分解结果")
                print(f"  特征值数量: {len(spectral_results.get('eigvals', []))}")
                
                if 'eigvecs_right' in spectral_results:
                    print(f"  右特征向量形状: {spectral_results['eigvecs_right'].shape}")
                if 'eigvecs_left' in spectral_results:
                    print(f"  左特征向量形状: {spectral_results['eigvecs_left'].shape}")
                    
        elif args.h5ad_file:
            # 从 h5ad 文件加载
            spectral_results, adata = extract_spectral_results_from_h5ad(
                args.h5ad_file, 
                verbose=args.verbose
            )
            
            if args.verbose:
                print(f"成功从 h5ad 文件提取谱分解结果")
                
    except Exception as e:
        print(f"错误: 无法加载谱分解结果: {e}")
        sys.exit(1)
    
    # 加载细胞标签（可选）
    labels = None
    if args.labels:
        try:
            labels = np.load(args.labels)
            if args.verbose:
                print(f"成功加载细胞标签，形状: {labels.shape}")
        except Exception as e:
            print(f"警告: 无法加载标签文件: {e}")
    
    # 处理color选项（仅支持h5ad文件）
    color_by = None
    if args.color and args.h5ad_file:
        try:
            # 检查颜色列是否存在
            if args.color not in adata.obs.columns:
                available_cols = list(adata.obs.columns)
                print(f"错误: 颜色列 '{args.color}' 不存在")
                print(f"可用列: {available_cols}")
                sys.exit(1)
            
            color_by = adata.obs[args.color]
            
            if args.verbose:
                print(f"成功加载颜色列: {args.color}")
                if color_by.dtype == 'object' or color_by.dtype.name == 'category':
                    unique_values = color_by.unique()
                    print(f"  唯一值数量: {len(unique_values)}")
                    print(f"  前10个值: {list(unique_values[:10])}")
                else:
                    print(f"  数值范围: {color_by.min():.3f} - {color_by.max():.3f}")
                    
        except Exception as e:
            print(f"警告: 无法加载颜色列 '{args.color}': {e}")
    elif args.color and not args.h5ad_file:
        print(f"警告: --color 选项仅支持 h5ad 文件输入，当前使用 pickle 文件，忽略该选项")
    
    # 创建分析器
    try:
        analyzer = SlowVariableAnalyzer(
            eigenvector_type=args.eigenvector_type,
            n_slow=args.n_slow,
            use_log=args.use_log,
            random_state=args.random_state
        )
        
        if args.verbose:
            print(f"创建慢变量分析器")
            print(f"  特征向量类型: {args.eigenvector_type}")
            print(f"  对数变换: {args.use_log}")
            print(f"  随机种子: {args.random_state}")
        
    except Exception as e:
        print(f"错误: 创建分析器失败: {e}")
        sys.exit(1)
    
    # 运行完整分析
    try:
        print("开始慢变量分析...")
        pca_result = analyzer.run_all(
            spectral_results, 
            cell_labels=labels,
            color_by=color_by,
            output_dir=args.output_dir
        )
        
        print(f"\n慢变量分析完成!")
        print(f"结果保存在: {args.output_dir}")
        
        # 显示简要统计信息
        if 'explained_variance_ratio' in pca_result:
            evr = pca_result['explained_variance_ratio']
            cumsum = pca_result['cumulative_variance']
            
            print(f"\nPCA 结果摘要:")
            print(f"  慢变量数量: {pca_result.get('n_slow', 'N/A')}")
            print(f"  主成分数量: {len(evr)}")
            print(f"  PC1 解释方差: {evr[0]:.3f} ({cumsum[0]:.3f} 累积)")
            print(f"  PC2 解释方差: {evr[1]:.3f} ({cumsum[1]:.3f} 累积)")
            
            # 计算需要多少主成分解释90%的方差
            idx_90 = np.where(cumsum >= 0.9)[0]
            if len(idx_90) > 0:
                print(f"  解释90%方差所需主成分: {idx_90[0] + 1}")
            
        return 0
        
    except Exception as e:
        print(f"错误: 慢变量分析失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()