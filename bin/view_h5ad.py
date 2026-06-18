import h5py
import pandas as pd
import numpy as np
import scanpy as sc
import json
import argparse
import sys
from pathlib import Path
import textwrap
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

class H5ADViewer:
    """H5AD 文件查看和分析工具"""
    
    def __init__(self, h5ad_file):
        """初始化，加载 h5ad 文件"""
        self.h5ad_file = Path(h5ad_file)
        if not self.h5ad_file.exists():
            raise FileNotFoundError(f"文件不存在: {h5ad_file}")
        
        print(f"正在加载文件: {self.h5ad_file}")
        self.adata = sc.read_h5ad(h5ad_file)
        print(f"✓ 文件加载成功")
    
    def print_summary(self):
        """打印文件基本信息"""
        print("=" * 80)
        print("H5AD 文件基本信息")
        print("=" * 80)
        print(f"文件路径: {self.h5ad_file}")
        print(f"文件大小: {self.h5ad_file.stat().st_size / 1024**2:.2f} MB")
        print(f"细胞数 (n_obs): {self.adata.n_obs:,}")
        print(f"基因数 (n_vars): {self.adata.n_vars:,}")
        print(f"矩阵形状: {self.adata.shape}")
        print(f"X 矩阵数据类型: {self.adata.X.dtype}")
        print(f"X 矩阵稀疏格式: {type(self.adata.X).__name__}")
        
        # 检查是否为稀疏矩阵
        if hasattr(self.adata.X, 'nnz'):
            print(f"非零元素数: {self.adata.X.nnz:,}")
            print(f"稀疏度: {self.adata.X.nnz / (self.adata.n_obs * self.adata.n_vars) * 100:.2f}%")
    
    def list_layers(self):
        """列出所有 layers 及其信息"""
        print("\n" + "=" * 80)
        print("LAYERS 信息")
        print("=" * 80)
        
        if len(self.adata.layers) == 0:
            print("没有 layers 数据")
        else:
            print(f"共 {len(self.adata.layers)} 个 layer:")
            for i, (layer_name, layer_data) in enumerate(self.adata.layers.items(), 1):
                print(f"\n  {i}. {layer_name}:")
                print(f"     形状: {layer_data.shape}")
                print(f"     数据类型: {layer_data.dtype}")
                print(f"     存储格式: {type(layer_data).__name__}")
                
                # 如果是稀疏矩阵，显示稀疏信息
                if hasattr(layer_data, 'nnz'):
                    print(f"     非零元素: {layer_data.nnz:,}")
                    print(f"     稀疏度: {layer_data.nnz / (self.adata.n_obs * self.adata.n_vars) * 100:.2f}%")
                
                # 显示统计信息
                if layer_data.size > 0:
                    try:
                        if hasattr(layer_data, 'data'):
                            data = layer_data.data
                        elif hasattr(layer_data, 'toarray'):
                            data = layer_data.toarray().flatten()
                        else:
                            data = layer_data.flatten()
                        
                        print(f"     最小值: {data.min():.4f}")
                        print(f"     最大值: {data.max():.4f}")
                        print(f"     平均值: {data.mean():.4f}")
                    except:
                        print(f"     无法计算统计信息")
    
    def list_obs_columns(self):
        """列出所有 obs 列及其取值信息"""
        print("\n" + "=" * 80)
        print("OBS (观测/细胞元数据) 信息")
        print("=" * 80)
        
        if self.adata.obs.empty:
            print("obs 数据为空")
            return
        
        print(f"共 {len(self.adata.obs.columns)} 列:")
        for i, col in enumerate(self.adata.obs.columns, 1):
            print(f"\n  {i}. {col}:")
            print(f"     数据类型: {self.adata.obs[col].dtype}")
            print(f"     缺失值: {self.adata.obs[col].isna().sum():,} / {len(self.adata.obs[col]):,}")
            
            # 根据数据类型显示不同信息
            if self.adata.obs[col].dtype == 'object' or self.adata.obs[col].dtype.name == 'category':
                unique_values = self.adata.obs[col].dropna().unique()
                value_counts = self.adata.obs[col].value_counts()
                
                print(f"     唯一值数量: {len(unique_values)}")
                
                # 如果唯一值数量较少，显示所有值及其计数
                if len(unique_values) <= 20:
                    print(f"     唯一值及计数:")
                    for val, count in value_counts.head(20).items():
                        percentage = count / len(self.adata.obs[col]) * 100
                        print(f"       - {val}: {count:,} ({percentage:.1f}%)")
                else:
                    print(f"     前10个最常见的值:")
                    for val, count in value_counts.head(10).items():
                        percentage = count / len(self.adata.obs[col]) * 100
                        print(f"       - {val}: {count:,} ({percentage:.1f}%)")
            else:
                # 数值型数据
                print(f"     最小值: {self.adata.obs[col].min():.4f}")
                print(f"     最大值: {self.adata.obs[col].max():.4f}")
                print(f"     平均值: {self.adata.obs[col].mean():.4f}")
                print(f"     中位数: {self.adata.obs[col].median():.4f}")
                
                # 如果是浮点数，显示更多统计信息
                if np.issubdtype(self.adata.obs[col].dtype, np.floating):
                    print(f"     标准差: {self.adata.obs[col].std():.4f}")
    
    def list_var_columns(self):
        """列出所有 var 列及其信息"""
        print("\n" + "=" * 80)
        print("VAR (特征/基因元数据) 信息")
        print("=" * 80)
        
        if self.adata.var.empty:
            print("var 数据为空")
            return
        
        print(f"共 {len(self.adata.var.columns)} 列:")
        for i, col in enumerate(self.adata.var.columns, 1):
            print(f"\n  {i}. {col}:")
            print(f"     数据类型: {self.adata.var[col].dtype}")
            print(f"     缺失值: {self.adata.var[col].isna().sum():,} / {len(self.adata.var[col]):,}")
            
            if not self.adata.var[col].dtype == 'object' and not self.adata.var[col].dtype.name == 'category':
                print(f"     最小值: {self.adata.var[col].min():.4f}")
                print(f"     最大值: {self.adata.var[col].max():.4f}")
                print(f"     平均值: {self.adata.var[col].mean():.4f}")
            elif len(self.adata.var[col].unique()) <= 10:
                unique_values = self.adata.var[col].unique()
                print(f"     唯一值 ({len(unique_values)}): {', '.join(map(str, unique_values[:20]))}")
    
    def list_uns_keys(self):
        """列出 uns 中的所有键"""
        print("\n" + "=" * 80)
        print("UNS (非结构化数据) 信息")
        print("=" * 80)
        
        if not self.adata.uns:
            print("uns 数据为空")
            return
        
        self._recursive_print_uns(self.adata.uns, indent=0)
    
    def _recursive_print_uns(self, data, indent=0, max_depth=3, current_depth=0):
        """递归打印 uns 数据结构"""
        if current_depth >= max_depth:
            print("  " * indent + "... (深度限制)")
            return
            
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, dict):
                    print("  " * indent + f"{key}: dict({len(value)} items)")
                    self._recursive_print_uns(value, indent + 1, max_depth, current_depth + 1)
                elif isinstance(value, list):
                    print("  " * indent + f"{key}: list[{len(value)}]")
                    if len(value) > 0 and current_depth < max_depth - 1:
                        if isinstance(value[0], (dict, list)):
                            self._recursive_print_uns(value[:3], indent + 1, max_depth, current_depth + 1)
                elif isinstance(value, np.ndarray):
                    print("  " * indent + f"{key}: ndarray{value.shape} ({value.dtype})")
                else:
                    value_str = str(value)
                    if len(value_str) > 100:
                        value_str = value_str[:100] + "..."
                    print("  " * indent + f"{key}: {value_str}")
    
    def list_obsm_keys(self):
        """列出 obsm 中的所有键"""
        print("\n" + "=" * 80)
        print("OBSM (细胞多维注释) 信息")
        print("=" * 80)
        
        if not self.adata.obsm:
            print("obsm 数据为空")
            return
        
        for key, value in self.adata.obsm.items():
            print(f"\n  {key}:")
            print(f"     形状: {value.shape}")
            # Handle both ndarray (dtype) and DataFrame (dtypes)
            if hasattr(value, 'dtype'):
                print(f"     数据类型: {value.dtype}")
            elif hasattr(value, 'dtypes'):
                print(f"     数据类型: DataFrame ({len(value.columns)} columns)")
            else:
                print(f"     数据类型: {type(value).__name__}")
    
    def list_varm_keys(self):
        """列出 varm 中的所有键"""
        print("\n" + "=" * 80)
        print("VARM (基因多维注释) 信息")
        print("=" * 80)
        
        if not self.adata.varm:
            print("varm 数据为空")
            return
        
        for key, value in self.adata.varm.items():
            print(f"\n  {key}:")
            print(f"     形状: {value.shape}")
            # Handle both ndarray (dtype) and DataFrame (dtypes)
            if hasattr(value, 'dtype'):
                print(f"     数据类型: {value.dtype}")
            elif hasattr(value, 'dtypes'):
                print(f"     数据类型: DataFrame ({len(value.columns)} columns)")
            else:
                print(f"     数据类型: {type(value).__name__}")
    
    def check_data_integrity(self):
        """检查数据完整性"""
        print("\n" + "=" * 80)
        print("数据完整性检查")
        print("=" * 80)
        
        issues = []
        
        # 检查 obs 索引唯一性
        if not self.adata.obs.index.is_unique:
            issues.append("❌ obs 索引不唯一")
        else:
            print("✓ obs 索引唯一")
        
        # 检查 var 索引唯一性
        if not self.adata.var.index.is_unique:
            issues.append("❌ var 索引不唯一")
        else:
            print("✓ var 索引唯一")
        
        # 检查 X 矩阵形状是否匹配 obs 和 var
        expected_shape = (len(self.adata.obs), len(self.adata.var))
        if self.adata.X.shape != expected_shape:
            issues.append(f"❌ X 矩阵形状不匹配: 期望 {expected_shape}, 实际 {self.adata.X.shape}")
        else:
            print(f"✓ X 矩阵形状正确: {self.adata.X.shape}")
        
        # 检查 layers 形状
        for layer_name, layer_data in self.adata.layers.items():
            if layer_data.shape != expected_shape:
                issues.append(f"❌ layer '{layer_name}' 形状不匹配: 期望 {expected_shape}, 实际 {layer_data.shape}")
            else:
                print(f"✓ layer '{layer_name}' 形状正确")
        
        # 检查 obsm 形状
        for key, value in self.adata.obsm.items():
            if value.shape[0] != len(self.adata.obs):
                issues.append(f"❌ obsm['{key}'] 形状不匹配: 期望行数 {len(self.adata.obs)}, 实际 {value.shape[0]}")
        
        # 如果有问题，打印出来
        if issues:
            print("\n发现以下问题:")
            for issue in issues:
                print(f"  {issue}")
        else:
            print("✓ 所有数据完整性检查通过")
    
    def export_sample_data(self, output_dir="h5ad_export", n_cells=10, n_genes=10):
        """导出样本数据用于检查"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n导出样本数据到目录: {output_dir}")
        
        # 导出 obs 样本
        obs_sample = self.adata.obs.head(n_cells)
        obs_sample.to_csv(f"{output_dir}/obs_sample.csv")
        print(f"✓ 导出 obs 样本: {output_dir}/obs_sample.csv ({n_cells} 个细胞)")
        
        # 导出 var 样本
        var_sample = self.adata.var.head(n_genes)
        var_sample.to_csv(f"{output_dir}/var_sample.csv")
        print(f"✓ 导出 var 样本: {output_dir}/var_sample.csv ({n_genes} 个基因)")
        
        # 导出 X 矩阵样本
        if hasattr(self.adata.X, 'toarray'):
            x_sample = pd.DataFrame(
                self.adata.X[:n_cells, :n_genes].toarray(),
                index=self.adata.obs.index[:n_cells],
                columns=self.adata.var.index[:n_genes]
            )
        else:
            x_sample = pd.DataFrame(
                self.adata.X[:n_cells, :n_genes],
                index=self.adata.obs.index[:n_cells],
                columns=self.adata.var.index[:n_genes]
            )
        x_sample.to_csv(f"{output_dir}/X_sample.csv")
        print(f"✓ 导出 X 矩阵样本: {output_dir}/X_sample.csv ({n_cells} × {n_genes})")
        
        # 导出 layers 样本
        for layer_name, layer_data in self.adata.layers.items():
            if hasattr(layer_data, 'toarray'):
                layer_sample = pd.DataFrame(
                    layer_data[:n_cells, :n_genes].toarray(),
                    index=self.adata.obs.index[:n_cells],
                    columns=self.adata.var.index[:n_genes]
                )
            else:
                layer_sample = pd.DataFrame(
                    layer_data[:n_cells, :n_genes],
                    index=self.adata.obs.index[:n_cells],
                    columns=self.adata.var.index[:n_genes]
                )
            layer_sample.to_csv(f"{output_dir}/layer_{layer_name}_sample.csv")
            print(f"✓ 导出 layer '{layer_name}' 样本: {output_dir}/layer_{layer_name}_sample.csv")
        
        print(f"✓ 所有样本数据已导出到 {output_dir} 目录")
    
    def generate_report(self, output_file="h5ad_report.txt"):
        """生成详细报告文件"""
        import sys
        from io import StringIO
        
        # 重定向输出到字符串
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        # 运行所有检查
        self.print_summary()
        self.list_layers()
        self.list_obs_columns()
        self.list_var_columns()
        self.list_uns_keys()
        self.list_obsm_keys()
        self.list_varm_keys()
        self.check_data_integrity()
        
        # 获取输出内容
        report_content = sys.stdout.getvalue()
        sys.stdout = old_stdout
        
        # 写入文件
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"✓ 详细报告已生成: {output_file}")
        return report_content
    
    def interactive_explore(self):
        """交互式探索数据"""
        print("\n" + "=" * 80)
        print("交互式数据探索")
        print("=" * 80)
        
        while True:
            print("\n选择要查看的内容:")
            print("  1. 查看特定 obs 列的详细统计")
            print("  2. 查看特定 var 列的详细统计")
            print("  3. 查看特定 layer 的统计")
            print("  4. 查看 obs 数据表")
            print("  5. 查看 var 数据表")
            print("  6. 查看 uns 中的特定键")
            print("  7. 返回主菜单")
            print("  0. 退出")
            
            choice = input("\n请输入选项 (0-7): ").strip()
            
            if choice == '0':
                print("退出交互式探索")
                break
            elif choice == '1':
                self._explore_obs_column()
            elif choice == '2':
                self._explore_var_column()
            elif choice == '3':
                self._explore_layer()
            elif choice == '4':
                self._explore_obs_table()
            elif choice == '5':
                self._explore_var_table()
            elif choice == '6':
                self._explore_uns_key()
            elif choice == '7':
                return
            else:
                print("无效选项，请重试")
    
    def _explore_obs_column(self):
        """探索特定 obs 列"""
        print(f"\n可用的 obs 列:")
        for i, col in enumerate(self.adata.obs.columns, 1):
            print(f"  {i}. {col}")
        
        try:
            choice = int(input(f"\n选择列号 (1-{len(self.adata.obs.columns)}): "))
            if 1 <= choice <= len(self.adata.obs.columns):
                col = self.adata.obs.columns[choice - 1]
                print(f"\n详细分析列: {col}")
                print(f"数据类型: {self.adata.obs[col].dtype}")
                print(f"缺失值: {self.adata.obs[col].isna().sum()} / {len(self.adata.obs[col])}")
                
                # 显示前几个值
                print(f"\n前10个值:")
                print(self.adata.obs[col].head(10).to_string())
                
                # 如果是分类或对象类型
                if self.adata.obs[col].dtype == 'object' or self.adata.obs[col].dtype.name == 'category':
                    value_counts = self.adata.obs[col].value_counts()
                    print(f"\n值分布 (前20):")
                    for val, count in value_counts.head(20).items():
                        percentage = count / len(self.adata.obs[col]) * 100
                        print(f"  {val}: {count} ({percentage:.1f}%)")
                else:
                    # 数值型数据
                    print(f"\n统计摘要:")
                    print(self.adata.obs[col].describe().to_string())
            else:
                print("无效的列号")
        except ValueError:
            print("请输入有效的数字")
    
    def _explore_var_column(self):
        """探索特定 var 列"""
        print(f"\n可用的 var 列:")
        for i, col in enumerate(self.adata.var.columns, 1):
            print(f"  {i}. {col}")
        
        try:
            choice = int(input(f"\n选择列号 (1-{len(self.adata.var.columns)}): "))
            if 1 <= choice <= len(self.adata.var.columns):
                col = self.adata.var.columns[choice - 1]
                print(f"\n详细分析列: {col}")
                print(f"数据类型: {self.adata.var[col].dtype}")
                print(f"缺失值: {self.adata.var[col].isna().sum()} / {len(self.adata.var[col])}")
                
                # 显示前几个值
                print(f"\n前10个值:")
                print(self.adata.var[col].head(10).to_string())
                
                if not self.adata.var[col].dtype == 'object':
                    # 数值型数据
                    print(f"\n统计摘要:")
                    print(self.adata.var[col].describe().to_string())
            else:
                print("无效的列号")
        except ValueError:
            print("请输入有效的数字")
    
    def _explore_layer(self):
        """探索特定 layer"""
        if len(self.adata.layers) == 0:
            print("没有可用的 layers")
            return
        
        print(f"\n可用的 layers:")
        for i, layer_name in enumerate(self.adata.layers.keys(), 1):
            print(f"  {i}. {layer_name}")
        
        try:
            choice = int(input(f"\n选择 layer 号 (1-{len(self.adata.layers)}): "))
            if 1 <= choice <= len(self.adata.layers):
                layer_name = list(self.adata.layers.keys())[choice - 1]
                layer_data = self.adata.layers[layer_name]
                
                print(f"\nlayer: {layer_name}")
                print(f"形状: {layer_data.shape}")
                print(f"数据类型: {layer_data.dtype}")
                print(f"存储格式: {type(layer_data).__name__}")
                
                # 显示一些统计信息
                if hasattr(layer_data, 'data'):
                    data = layer_data.data
                    print(f"\n统计信息:")
                    print(f"  最小值: {data.min():.4f}")
                    print(f"  最大值: {data.max():.4f}")
                    print(f"  平均值: {data.mean():.4f}")
                    print(f"  标准差: {data.std():.4f}")
                elif hasattr(layer_data, 'toarray'):
                    sample = layer_data[:5, :5].toarray()
                    print(f"\n前5x5矩阵样本:")
                    print(sample)
            else:
                print("无效的 layer 号")
        except ValueError:
            print("请输入有效的数字")
    
    def _explore_obs_table(self):
        """查看 obs 数据表"""
        print("\nobs 数据表:")
        print(self.adata.obs.head(20).to_string())
        print(f"\n... 共 {len(self.adata.obs)} 行")
    
    def _explore_var_table(self):
        """查看 var 数据表"""
        print("\nvar 数据表:")
        print(self.adata.var.head(20).to_string())
        print(f"\n... 共 {len(self.adata.var)} 行")
    
    def _explore_uns_key(self):
        """查看 uns 中的特定键"""
        if not self.adata.uns:
            print("uns 数据为空")
            return
        
        print(f"\n可用的 uns 键:")
        for i, key in enumerate(self.adata.uns.keys(), 1):
            print(f"  {i}. {key}")
        
        try:
            choice = int(input(f"\n选择键号 (1-{len(self.adata.uns)}): "))
            if 1 <= choice <= len(self.adata.uns):
                key = list(self.adata.uns.keys())[choice - 1]
                value = self.adata.uns[key]
                
                print(f"\nuns['{key}']:")
                print(f"类型: {type(value)}")
                
                if isinstance(value, dict):
                    print(f"字典，包含 {len(value)} 个键")
                    print(f"键: {list(value.keys())}")
                elif isinstance(value, list):
                    print(f"列表，包含 {len(value)} 个元素")
                    if len(value) > 0:
                        print(f"第一个元素类型: {type(value[0])}")
                elif isinstance(value, np.ndarray):
                    print(f"数组，形状: {value.shape}, 类型: {value.dtype}")
                else:
                    print(f"值: {value}")
            else:
                print("无效的键号")
        except ValueError:
            print("请输入有效的数字")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='H5AD 文件查看和分析工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent('''
        示例:
          %(prog)s data.h5ad                   # 查看文件基本信息
          %(prog)s data.h5ad --summary         # 只显示摘要信息
          %(prog)s data.h5ad --obs             # 只显示 obs 信息
          %(prog)s data.h5ad --full            # 显示完整信息
          %(prog)s data.h5ad --export          # 导出样本数据
          %(prog)s data.h5ad --interactive     # 交互式探索
          %(prog)s data.h5ad --report          # 生成详细报告
        ''')
    )
    
    parser.add_argument('h5ad_file', help='H5AD 文件路径')
    parser.add_argument('--summary', action='store_true', help='显示文件摘要')
    parser.add_argument('--layers', action='store_true', help='显示 layers 信息')
    parser.add_argument('--obs', action='store_true', help='显示 obs 信息')
    parser.add_argument('--var', action='store_true', help='显示 var 信息')
    parser.add_argument('--uns', action='store_true', help='显示 uns 信息')
    parser.add_argument('--obsm', action='store_true', help='显示 obsm 信息')
    parser.add_argument('--varm', action='store_true', help='显示 varm 信息')
    parser.add_argument('--check', action='store_true', help='检查数据完整性')
    parser.add_argument('--export', action='store_true', help='导出样本数据')
    parser.add_argument('--interactive', '-i', action='store_true', help='交互式探索')
    parser.add_argument('--report', '-r', action='store_true', help='生成详细报告')
    parser.add_argument('--full', '-f', action='store_true', help='显示所有信息')
    parser.add_argument('--export-dir', default='h5ad_export', help='导出目录 (默认: h5ad_export)')
    parser.add_argument('--report-file', default='h5ad_report.txt', help='报告文件名 (默认: h5ad_report.txt)')
    
    args = parser.parse_args()
    
    try:
        viewer = H5ADViewer(args.h5ad_file)
        
        # 根据参数执行相应的功能
        if args.full:
            # 显示所有信息
            viewer.print_summary()
            viewer.list_layers()
            viewer.list_obs_columns()
            viewer.list_var_columns()
            viewer.list_uns_keys()
            viewer.list_obsm_keys()
            viewer.list_varm_keys()
            viewer.check_data_integrity()
        elif args.summary:
            viewer.print_summary()
        elif args.layers:
            viewer.list_layers()
        elif args.obs:
            viewer.list_obs_columns()
        elif args.var:
            viewer.list_var_columns()
        elif args.uns:
            viewer.list_uns_keys()
        elif args.obsm:
            viewer.list_obsm_keys()
        elif args.varm:
            viewer.list_varm_keys()
        elif args.check:
            viewer.check_data_integrity()
        elif args.export:
            viewer.export_sample_data(output_dir=args.export_dir)
        elif args.interactive:
            viewer.interactive_explore()
        elif args.report:
            viewer.generate_report(output_file=args.report_file)
        else:
            # 默认显示基本信息
            viewer.print_summary()
            viewer.list_layers()
            viewer.list_obs_columns()
            viewer.list_var_columns()
            
    except Exception as e:
        print(f"错误: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
