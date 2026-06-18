#!/usr/bin/env python3
"""
Potentia 慢变量分析演示脚本

此脚本演示如何使用 SlowVariableAnalyzer 类来分析 Potentia 算法输出的慢变量。
"""

import os
import sys
import numpy as np
import pickle

# 添加 potentia 包路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from potentia.core.stage2_diagnostic import SlowVariableAnalyzer


def generate_demo_spectral_results():
    """生成演示用的谱分解结果"""
    print("生成演示数据...")
    
    n_cells = 200
    n_slow = 15
    
    # 生成模拟的慢变量矩阵
    np.random.seed(42)
    X_slow = np.random.randn(n_cells, n_slow)
    
    # 引入相关性结构
    # 前3个慢变量高度相关（模拟生物过程）
    X_slow[:, 1] = 0.9 * X_slow[:, 0] + 0.1 * np.random.randn(n_cells)
    X_slow[:, 2] = 0.8 * X_slow[:, 0] + 0.2 * np.random.randn(n_cells)
    
    # 中间几个慢变量中等相关
    for i in range(3, 8):
        X_slow[:, i] = 0.5 * X_slow[:, i-1] + 0.5 * np.random.randn(n_cells)
    
    # 后面的慢变量几乎独立
    
    # 创建细胞标签（模拟细胞类型）
    cell_labels = np.array(['Type_A'] * 80 + ['Type_B'] * 70 + ['Type_C'] * 50)
    
    # 创建谱分解结果字典
    spectral_results = {
        'eigvals': np.concatenate([[1.0], np.linspace(0.98, 0.3, n_slow)]),
        'eigvecs_right': np.hstack([np.ones((n_cells, 1)), X_slow]),  # 添加平稳分布列
        'eigvecs_left': np.hstack([np.ones((n_cells, 1)), X_slow]),
        'n_slow_features': n_slow
    }
    
    print(f"生成数据完成:")
    print(f"  细胞数量: {n_cells}")
    print(f"  慢变量数量: {n_slow}")
    print(f"  细胞类型: {np.unique(cell_labels)}")
    
    return spectral_results, cell_labels


def demo_basic_analysis():
    """演示基本分析功能"""
    print("\n=== 演示1: 基本慢变量分析 ===")
    
    spectral_results, cell_labels = generate_demo_spectral_results()
    
    # 创建分析器
    analyzer = SlowVariableAnalyzer(
        eigenvector_type='right',
        n_slow=10,  # 只分析前10个慢变量
        use_log=False,
        random_state=42
    )
    
    # 运行完整分析
    output_dir = './demo_output/basic_analysis'
    pca_result = analyzer.run_all(
        spectral_results,
        cell_labels=cell_labels,
        output_dir=output_dir
    )
    
    print(f"\n分析完成! 结果保存在: {output_dir}")
    
    # 显示简要统计
    evr = pca_result['explained_variance_ratio']
    cumsum = pca_result['cumulative_variance']
    
    print(f"\nPCA 结果摘要:")
    print(f"  PC1 解释方差: {evr[0]:.3f} ({cumsum[0]:.3f} 累积)")
    print(f"  PC2 解释方差: {evr[1]:.3f} ({cumsum[1]:.3f} 累积)")
    print(f"  解释90%方差所需主成分: {np.where(cumsum >= 0.9)[0][0] + 1}")


def demo_comparison_analysis():
    """演示不同参数设置的比较分析"""
    print("\n=== 演示2: 比较分析（右 vs 左特征向量） ===")
    
    spectral_results, cell_labels = generate_demo_spectral_results()
    
    # 分析右特征向量
    analyzer_right = SlowVariableAnalyzer(
        eigenvector_type='right',
        n_slow=8,
        random_state=42
    )
    
    output_dir_right = './demo_output/right_eigenvectors'
    pca_result_right = analyzer_right.run_all(
        spectral_results,
        cell_labels=cell_labels,
        output_dir=output_dir_right
    )
    
    # 分析左特征向量
    analyzer_left = SlowVariableAnalyzer(
        eigenvector_type='left', 
        n_slow=8,
        random_state=42
    )
    
    output_dir_left = './demo_output/left_eigenvectors'
    pca_result_left = analyzer_left.run_all(
        spectral_results,
        cell_labels=cell_labels,
        output_dir=output_dir_left
    )
    
    print(f"右特征向量分析结果: {output_dir_right}")
    print(f"左特征向量分析结果: {output_dir_left}")
    
    # 比较解释方差
    evr_right = pca_result_right['explained_variance_ratio']
    evr_left = pca_result_left['explained_variance_ratio']
    
    print(f"\n解释方差比较:")
    print(f"  右特征向量 - PC1: {evr_right[0]:.3f}, PC2: {evr_right[1]:.3f}")
    print(f"  左特征向量 - PC1: {evr_left[0]:.3f}, PC2: {evr_left[1]:.3f}")


def demo_log_transform():
    """演示对数变换的效果"""
    print("\n=== 演示3: 对数变换效果 ===")
    
    spectral_results, cell_labels = generate_demo_spectral_results()
    
    # 不使用对数变换
    analyzer_raw = SlowVariableAnalyzer(
        n_slow=6,
        use_log=False,
        random_state=42
    )
    
    output_dir_raw = './demo_output/raw_variables'
    pca_result_raw = analyzer_raw.run_all(
        spectral_results,
        cell_labels=cell_labels,
        output_dir=output_dir_raw
    )
    
    # 使用对数变换
    analyzer_log = SlowVariableAnalyzer(
        n_slow=6,
        use_log=True,
        random_state=42
    )
    
    output_dir_log = './demo_output/log_transformed'
    pca_result_log = analyzer_log.run_all(
        spectral_results,
        cell_labels=cell_labels,
        output_dir=output_dir_log
    )
    
    print(f"原始变量分析结果: {output_dir_raw}")
    print(f"对数变换分析结果: {output_dir_log}")
    
    # 比较PCA结果
    evr_raw = pca_result_raw['explained_variance_ratio']
    evr_log = pca_result_log['explained_variance_ratio']
    
    print(f"\nPCA 结果比较:")
    print(f"  原始变量 - PC1: {evr_raw[0]:.3f}, PC2: {evr_raw[1]:.3f}")
    print(f"  对数变换 - PC1: {evr_log[0]:.3f}, PC2: {evr_log[1]:.3f}")


def demo_cli_usage():
    """演示命令行接口的使用"""
    print("\n=== 演示4: 命令行接口使用 ===")
    
    # 生成演示数据并保存
    spectral_results, cell_labels = generate_demo_spectral_results()
    
    # 保存谱分解结果
    spectral_file = './demo_output/spectral_results.pkl'
    with open(spectral_file, 'wb') as f:
        pickle.dump(spectral_results, f)
    
    # 保存细胞标签
    labels_file = './demo_output/cell_labels.npy'
    np.save(labels_file, cell_labels)
    
    print(f"已保存演示数据:")
    print(f"  谱分解结果: {spectral_file}")
    print(f"  细胞标签: {labels_file}")
    
    print(f"\n命令行使用示例:")
    print(f"  python bin/potentia_slow_analysis.py --spectral-results {spectral_file}")
    print(f"  python bin/potentia_slow_analysis.py --spectral-results {spectral_file} --labels {labels_file}")
    print(f"  python bin/potentia_slow_analysis.py --spectral-results {spectral_file} --eigenvector-type left --n-slow 8")
    print(f"  python bin/potentia_slow_analysis.py --spectral-results {spectral_file} --use-log --output-dir ./my_analysis")


def demo_integration_with_potentia():
    """演示与 Potentia 主流程的集成"""
    print("\n=== 演示5: 与 Potentia 主流程集成 ===")
    
    print("在 Potentia 的 HybridPotentia.run() 方法中，可以通过以下参数启用慢变量分析:")
    print("""
    results = potentia.run(X, 
                          analyze_slow_vars=True,  # 启用慢变量分析
                          slow_analysis_eigenvector_type='right',  # 使用右特征向量
                          slow_analysis_n_slow=10,  # 分析10个慢变量
                          slow_analysis_use_log=False,  # 不使用对数变换
                          slow_analysis_output='./slow_analysis'  # 输出目录
                          )
    """)
    
    print("分析结果将包含在返回的 results 字典中:")
    print("""
    if 'slow_analysis' in results:
        analyzer = results['slow_analysis']['analyzer']
        pca_result = results['slow_analysis']['pca_result']
        output_dir = results['slow_analysis']['output_dir']
        print(f"慢变量分析完成，结果保存在: {output_dir}")
    """)


def main():
    """主函数"""
    print("Potentia 慢变量分析演示")
    print("=" * 50)
    
    # 创建输出目录
    os.makedirs('./demo_output', exist_ok=True)
    
    # 运行各个演示
    demo_basic_analysis()
    demo_comparison_analysis() 
    demo_log_transform()
    demo_cli_usage()
    demo_integration_with_potentia()
    
    print("\n" + "=" * 50)
    print("演示完成!")
    print("请查看 ./demo_output/ 目录下的结果文件")
    print("\n生成的文件包括:")
    print("  - 相关性热图 (correlation_heatmap.png)")
    print("  - PCA 碎石图 (scree_plot.png)")
    print("  - PCA 投影图 (pca_projection.png)")
    print("  - 载荷条形图 (loadings.png)")
    print("  - 原始数据矩阵 (*.npy)")


if __name__ == '__main__':
    main()