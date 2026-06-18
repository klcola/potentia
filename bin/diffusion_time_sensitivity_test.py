"""
diffusion_time_sensitivity_test.py

一个完整的诊断工具，用于测试 Potentia 算法中 diffusion_time 参数的敏感性。
该脚本运行所有改进的权重计算方法，并生成详细的诊断报告。
"""

import numpy as np
import argparse
import json
from typing import Dict, List, Tuple, Any
import matplotlib
matplotlib.use('Agg')  # 无GUI环境使用
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix


class DiffusionTimeSensitivityTester:
    """
    测试 diffusion_time 参数敏感性的工具类。
    
    包含原始实现和所有改进的权重计算方法，
    用于诊断为什么 diffusion_time 变化对结果影响不大。
    """
    
    def __init__(self, eigvals: np.ndarray, verbose: bool = True):
        """
        初始化测试器。
        
        Parameters
        ----------
        eigvals : np.ndarray
            从第二阶段获取的特征值，应该已经排序（降序）
        verbose : bool, default=True
            是否输出详细调试信息
        """
        self.eigvals = eigvals.copy()
        self.n_features = len(eigvals)
        self.verbose = verbose
        
        # 跳过第一个特征值（λ₀=1，对应平稳分布）
        self.eigvals_slow = eigvals[1:]
        self.n_slow_features = len(self.eigvals_slow)
        
        # 预计算一些有用的统计量
        self._precompute_statistics()
    
    def _precompute_statistics(self):
        """预计算特征值的统计信息。"""
        # 特征值的分布
        self.eigval_stats = {
            'min': np.min(self.eigvals_slow),
            'max': np.max(self.eigvals_slow),
            'mean': np.mean(self.eigvals_slow),
            'median': np.median(self.eigvals_slow),
            'std': np.std(self.eigvals_slow),
            'range': np.max(self.eigvals_slow) - np.min(self.eigvals_slow)
        }
        
        # 特征时间尺度
        self.time_scales = -1.0 / np.log(np.maximum(self.eigvals_slow, 1e-10))
        self.time_scale_stats = {
            'min': np.min(self.time_scales),
            'max': np.max(self.time_scales),
            'mean': np.mean(self.time_scales),
            'median': np.median(self.time_scales)
        }
        
        if self.verbose:
            print("\n" + "="*80)
            print("特征值统计信息:")
            print(f"  特征值数量: {self.n_slow_features}")
            print(f"  特征值范围: {self.eigval_stats['min']:.6f} 到 {self.eigval_stats['max']:.6f}")
            print(f"  特征值中位数: {self.eigval_stats['median']:.6f}")
            print(f"  特征时间尺度范围: {self.time_scale_stats['min']:.2f} 到 {self.time_scale_stats['max']:.2f}")
            print(f"  特征时间尺度中位数: {self.time_scale_stats['median']:.2f}")
            
            # 显示前10个特征值
            print("\n前10个特征值:")
            for i in range(min(10, len(self.eigvals))):
                print(f"  λ_{i} = {self.eigvals[i]:.6f} (τ_{i} = {self.time_scales[i-1] if i>0 else np.inf:.2f})")
            print("="*80)
    
    def run_all_tests(self, diffusion_times: List[int]) -> Dict[str, Any]:
        """
        运行所有测试方法。
        
        Parameters
        ----------
        diffusion_times : List[int]
            要测试的 diffusion_time 参数值列表
            
        Returns
        -------
        results : Dict
            包含所有测试结果的字典
        """
        results = {
            'eigval_stats': self.eigval_stats,
            'time_scale_stats': self.time_scale_stats,
            'diffusion_times': diffusion_times,
            'methods': {},
            'comparisons': {}
        }
        
        print("\n" + "="*80)
        print(f"开始测试 diffusion_time 敏感性")
        print(f"测试参数: {diffusion_times}")
        print("="*80)
        
        # 测试每种方法
        test_methods = {
            'original': self.test_original_method,
            'scaled': self.test_scaled_method,
            'softmax': self.test_softmax_method,
            'exponential': self.test_exponential_method,
            'time_scaled': self.test_time_scaled_method,
            'improved': self.test_improved_method
        }
        
        for method_name, test_func in test_methods.items():
            print(f"\n测试方法: {method_name}")
            results['methods'][method_name] = test_func(diffusion_times)
        
        # 计算方法间的比较指标
        results['comparisons'] = self.compare_methods(results['methods'])
        
        # 生成诊断报告
        self.generate_diagnostic_report(results)
        
        return results
    
    def test_original_method(self, diffusion_times: List[int]) -> Dict[int, Dict]:
        """
        测试原始权重计算方法。
        
        原始公式: w(λ) = λ^t / (1 - λ)
        然后归一化: w = w / sum(w)
        """
        results = {}
        
        for t in diffusion_times:
            # 原始实现
            denominator = 1 - self.eigvals_slow
            denominator = np.maximum(denominator, 1e-8)
            
            raw_weights = (self.eigvals_slow ** t) / denominator
            weights = raw_weights / np.sum(raw_weights)
            
            # 计算统计信息
            stats = self._compute_weight_stats(weights, t, method_name='original')
            stats['raw_weights_before_normalization'] = raw_weights[:5].tolist()  # 保存归一化前的值
            
            results[t] = stats
            
            if self.verbose and t in [10, 100]:  # 重点关注这两个值
                print(f"  t={t}: 原始权重统计")
                print(f"    归一化前前5个值: {raw_weights[:5]}")
                print(f"    归一化后前5个值: {weights[:5]}")
                print(f"    有效维度: {stats['effective_dimensions']:.1f}")
        
        return results
    
    def test_scaled_method(self, diffusion_times: List[int]) -> Dict[int, Dict]:
        """
        测试缩放方法（避免过度归一化）。
        
        公式: w(λ) = λ^t / (1 - λ)
        然后缩放到 [0, 1] 范围: w = w / max(w)
        """
        results = {}
        
        for t in diffusion_times:
            denominator = 1 - self.eigvals_slow
            denominator = np.maximum(denominator, 1e-8)
            
            raw_weights = (self.eigvals_slow ** t) / denominator
            
            # 缩放而不是归一化
            max_weight = np.max(raw_weights)
            if max_weight > 0:
                weights = raw_weights / max_weight
            else:
                weights = raw_weights
            
            stats = self._compute_weight_stats(weights, t, method_name='scaled')
            results[t] = stats
        
        return results
    
    def test_softmax_method(self, diffusion_times: List[int]) -> Dict[int, Dict]:
        """
        测试 softmax 归一化方法。
        
        公式: w(λ) = λ^t / (1 - λ)
        然后使用 softmax: w = exp(w - max(w)) / sum(exp(w - max(w)))
        """
        results = {}
        
        for t in diffusion_times:
            denominator = 1 - self.eigvals_slow
            denominator = np.maximum(denominator, 1e-8)
            
            raw_weights = (self.eigvals_slow ** t) / denominator
            
            # Softmax 归一化
            max_weight = np.max(raw_weights)
            if max_weight > 0:
                exp_weights = np.exp(raw_weights - max_weight)  # 数值稳定
                weights = exp_weights / np.sum(exp_weights)
            else:
                weights = raw_weights / np.sum(raw_weights) if np.sum(raw_weights) > 0 else raw_weights
            
            stats = self._compute_weight_stats(weights, t, method_name='softmax')
            results[t] = stats
        
        return results
    
    def test_exponential_method(self, diffusion_times: List[int]) -> Dict[int, Dict]:
        """
        测试指数缩放方法。
        
        公式: w(λ) = exp(-t * (1-λ)) / (1 - λ)
        使用指数衰减而不是幂函数
        """
        results = {}
        
        for t in diffusion_times:
            denominator = 1 - self.eigvals_slow
            denominator = np.maximum(denominator, 1e-8)
            
            # 使用指数衰减
            exp_factor = np.exp(-t * (1 - self.eigvals_slow))
            raw_weights = exp_factor / denominator
            
            # Softmax 归一化
            max_weight = np.max(raw_weights)
            if max_weight > 0:
                exp_weights = np.exp(raw_weights - max_weight)
                weights = exp_weights / np.sum(exp_weights)
            else:
                weights = raw_weights / np.sum(raw_weights) if np.sum(raw_weights) > 0 else raw_weights
            
            stats = self._compute_weight_stats(weights, t, method_name='exponential')
            results[t] = stats
        
        return results
    
    def test_time_scaled_method(self, diffusion_times: List[int]) -> Dict[int, Dict]:
        """
        测试基于特征时间尺度调整的方法。
        
        公式: w(λ) = exp(-t/τ * (1-λ)) / (1 - λ)
        其中 τ 是特征时间尺度的中位数
        """
        results = {}
        
        # 计算特征时间尺度的中位数作为缩放因子
        median_time_scale = np.median(self.time_scales)
        scale_factor = max(1.0, median_time_scale / 10.0)
        
        if self.verbose:
            print(f"  时间尺度缩放因子: {scale_factor:.2f} (基于中位数时间尺度 {median_time_scale:.2f})")
        
        for t in diffusion_times:
            denominator = 1 - self.eigvals_slow
            denominator = np.maximum(denominator, 1e-8)
            
            # 调整 diffusion_time
            adjusted_time = t / scale_factor
            
            # 使用指数衰减
            exp_factor = np.exp(-adjusted_time * (1 - self.eigvals_slow))
            raw_weights = exp_factor / denominator
            
            # Softmax 归一化
            max_weight = np.max(raw_weights)
            if max_weight > 0:
                exp_weights = np.exp(raw_weights - max_weight)
                weights = exp_weights / np.sum(exp_weights)
            else:
                weights = raw_weights / np.sum(raw_weights) if np.sum(raw_weights) > 0 else raw_weights
            
            stats = self._compute_weight_stats(weights, t, method_name='time_scaled')
            stats['adjusted_time'] = adjusted_time
            results[t] = stats
        
        return results
    
    def test_improved_method(self, diffusion_times: List[int]) -> Dict[int, Dict]:
        """
        测试改进的权重计算方法（结合多种技术）。
        
        综合方法：
        1. 使用指数衰减而不是幂函数
        2. 基于特征时间尺度自动调整参数
        3. 使用 softmax 归一化
        4. 添加小偏移避免数值问题
        """
        results = {}
        
        # 计算特征时间尺度的统计量
        median_time_scale = np.median(self.time_scales)
        mean_time_scale = np.mean(self.time_scales)
        
        # 自动确定缩放因子
        if median_time_scale > 50:
            scale_factor = median_time_scale / 5.0
        elif median_time_scale > 10:
            scale_factor = median_time_scale / 3.0
        else:
            scale_factor = 1.0
        
        if self.verbose:
            print(f"  改进方法缩放因子: {scale_factor:.2f}")
        
        for t in diffusion_times:
            # 调整 diffusion_time
            adjusted_time = t / scale_factor
            
            # 计算基础权重（使用指数衰减）
            denominator = 1 - self.eigvals_slow + 1e-6  # 添加小偏移
            exp_factor = np.exp(-adjusted_time * (1 - self.eigvals_slow))
            raw_weights = exp_factor / denominator
            
            # 添加额外的权重调整：放大慢变量的贡献
            # 对于特征值接近1的慢变量，给予额外权重
            slow_mask = self.eigvals_slow > 0.8  # 判断哪些是慢变量
            if np.any(slow_mask):
                raw_weights[slow_mask] *= 2.0
            
            # 使用带温度参数的 softmax
            temperature = 0.5  # 温度参数，小于1会放大差异
            max_weight = np.max(raw_weights)
            if max_weight > 0:
                scaled_weights = raw_weights / temperature
                exp_weights = np.exp(scaled_weights - np.max(scaled_weights))
                weights = exp_weights / np.sum(exp_weights)
            else:
                weights = raw_weights / np.sum(raw_weights) if np.sum(raw_weights) > 0 else raw_weights
            
            stats = self._compute_weight_stats(weights, t, method_name='improved')
            stats['adjusted_time'] = adjusted_time
            stats['temperature'] = temperature
            stats['scale_factor'] = scale_factor
            results[t] = stats
        
        return results
    
    def _compute_weight_stats(self, weights: np.ndarray, t: int, method_name: str) -> Dict:
        """计算权重的统计信息。"""
        # 确保权重非负
        weights = np.maximum(weights, 0)
        
        # 计算统计量
        stats = {
            'weights_sum': np.sum(weights),
            'weights_mean': np.mean(weights),
            'weights_std': np.std(weights),
            'weights_min': np.min(weights),
            'weights_max': np.max(weights),
            'weights_median': np.median(weights),
            'weights_range': np.max(weights) - np.min(weights),
            'effective_dimensions': np.sum(weights > 1e-3),  # 有效维度数
            'top5_sum_ratio': np.sum(weights[:5]) / np.sum(weights) if np.sum(weights) > 0 else 0,
            'top10_sum_ratio': np.sum(weights[:10]) / np.sum(weights) if np.sum(weights) > 0 else 0,
            'top5_values': weights[:5].tolist(),
            'method': method_name,
            'diffusion_time': t
        }
        
        # 计算熵（衡量权重分布的集中程度）
        normalized_weights = weights / np.sum(weights) if np.sum(weights) > 0 else weights
        entropy = -np.sum(normalized_weights * np.log(normalized_weights + 1e-10))
        max_entropy = np.log(len(weights)) if len(weights) > 0 else 0
        stats['entropy'] = entropy
        stats['normalized_entropy'] = entropy / max_entropy if max_entropy > 0 else 0
        
        # 计算 diffusion_time 敏感度（与 t=1 时的比较）
        # 这里我们暂时不计算，会在外部比较
        
        return stats
    
    def compare_methods(self, method_results: Dict[str, Dict]) -> Dict[str, Any]:
        """比较不同方法的性能。"""
        comparisons = {
            'sensitivity_analysis': {},
            'method_comparison': {},
            'recommendations': []
        }
        
        # 分析每个方法的 sensitivity
        for method_name, results in method_results.items():
            sensitivity = self._compute_sensitivity(results)
            comparisons['sensitivity_analysis'][method_name] = sensitivity
            
            # 计算方法的总体质量指标
            quality = self._evaluate_method_quality(results)
            comparisons['method_comparison'][method_name] = quality
        
        # 生成推荐
        comparisons['recommendations'] = self._generate_recommendations(
            comparisons['sensitivity_analysis'],
            comparisons['method_comparison']
        )
        
        return comparisons
    
    def _compute_sensitivity(self, results: Dict[int, Dict]) -> Dict:
        """计算方法对 diffusion_time 的敏感性。"""
        times = sorted(results.keys())
        if len(times) < 2:
            return {'sensitivity_score': 0, 'details': '需要至少2个时间点'}
        
        # 提取关键指标
        top5_ratios = [results[t]['top5_sum_ratio'] for t in times]
        effective_dims = [results[t]['effective_dimensions'] for t in times]
        entropies = [results[t]['entropy'] for t in times]
        
        # 计算变化率
        def compute_change_rate(values):
            changes = []
            for i in range(1, len(values)):
                rel_change = abs(values[i] - values[i-1]) / max(abs(values[i-1]), 1e-8)
                changes.append(rel_change)
            return np.mean(changes) if changes else 0
        
        sensitivity_metrics = {
            'top5_ratio_change': compute_change_rate(top5_ratios),
            'effective_dim_change': compute_change_rate(effective_dims),
            'entropy_change': compute_change_rate(entropies),
            'max_min_ratio_top5': max(top5_ratios) / min(top5_ratios) if min(top5_ratios) > 0 else float('inf'),
            'max_min_ratio_entropy': max(entropies) / min(entropies) if min(entropies) > 0 else float('inf'),
        }
        
        # 综合敏感性分数（权重可调整）
        weights = {
            'top5_ratio_change': 0.4,
            'effective_dim_change': 0.3,
            'entropy_change': 0.3
        }
        
        sensitivity_score = (
            weights['top5_ratio_change'] * sensitivity_metrics['top5_ratio_change'] +
            weights['effective_dim_change'] * sensitivity_metrics['effective_dim_change'] +
            weights['entropy_change'] * sensitivity_metrics['entropy_change']
        )
        
        sensitivity_metrics['sensitivity_score'] = sensitivity_score
        
        return sensitivity_metrics
    
    def _evaluate_method_quality(self, results: Dict[int, Dict]) -> Dict:
        """评估方法的整体质量。"""
        times = sorted(results.keys())
        
        # 提取所有时间点的统计量
        all_top5_ratios = [results[t]['top5_sum_ratio'] for t in times]
        all_effective_dims = [results[t]['effective_dimensions'] for t in times]
        all_entropies = [results[t]['entropy'] for t in times]
        
        # 质量指标
        quality = {
            'avg_top5_ratio': np.mean(all_top5_ratios),
            'avg_effective_dim': np.mean(all_effective_dims),
            'avg_entropy': np.mean(all_entropies),
            'consistency': np.std(all_top5_ratios) / (np.mean(all_top5_ratios) + 1e-8),  # 越低越好
            'dynamic_range': max(all_effective_dims) - min(all_effective_dims),  # 有效维度的动态范围
        }
        
        # 综合质量分数
        # 理想情况：适中的top5比例，适中的有效维度，适中的熵，高一致性
        top5_score = 1 - abs(quality['avg_top5_ratio'] - 0.5)  # 越接近0.5越好
        effective_dim_score = 1 - abs(quality['avg_effective_dim'] / self.n_slow_features - 0.3)  # 理想为30%
        consistency_score = 1 - min(quality['consistency'], 1.0)
        
        quality_score = 0.3 * top5_score + 0.3 * effective_dim_score + 0.4 * consistency_score
        quality['quality_score'] = quality_score
        
        return quality
    
    def _generate_recommendations(self, sensitivity_analysis: Dict, method_comparison: Dict) -> List[str]:
        """基于分析结果生成推荐。"""
        recommendations = []
        
        # 检查特征值分布
        if self.eigval_stats['range'] < 0.1:
            recommendations.append(
                "⚠ 特征值分布较窄（范围<0.1），这可能导致 diffusion_time 不敏感。"
                "考虑使用更激进的特征值缩放。"
            )
        
        if self.eigval_stats['median'] > 0.95:
            recommendations.append(
                "⚠ 特征值中位数较高（>0.95），意味着大部分特征都是慢变量。"
                "可能需要减少特征值数量或增加时间尺度。"
            )
        
        # 找到敏感性最高的方法
        sensitivity_scores = {method: analysis.get('sensitivity_score', 0) 
                            for method, analysis in sensitivity_analysis.items()}
        
        if sensitivity_scores:
            best_method = max(sensitivity_scores, key=sensitivity_scores.get)
            best_score = sensitivity_scores[best_method]
            
            if best_score < 0.1:
                recommendations.append(
                    f"⚠ 所有方法的敏感性都较低（最佳方法 '{best_method}' 的分数={best_score:.3f}）。"
                    "可能需要手动设置权重或调整其他参数。"
                )
            else:
                recommendations.append(
                    f"✓ 推荐使用 '{best_method}' 方法，它具有最高的敏感性（分数={best_score:.3f}）。"
                )
        
        # 检查权重分布
        if self.verbose:
            # 运行一个简单测试查看权重分布
            test_weights = self._compute_test_weights()
            if np.sum(test_weights[:5]) > 0.9:
                recommendations.append(
                    "⚠ 权重过于集中在前面几个特征值（前5个权重和>90%）。"
                    "这可能导致降维结果对 diffusion_time 不敏感。"
                )
        
        # 通用建议
        recommendations.extend([
            "💡 如果 sensitivity 仍然太低，可以尝试:",
            "  1. 增加特征值数量（如果当前使用的太少）",
            "  2. 手动调整权重公式中的参数",
            "  3. 使用非线性变换增强特征值之间的差异",
            "  4. 考虑是否真的需要调整 diffusion_time，或者固定为某个值"
        ])
        
        return recommendations
    
    def _compute_test_weights(self) -> np.ndarray:
        """计算测试权重以评估分布。"""
        t = 10
        denominator = 1 - self.eigvals_slow
        denominator = np.maximum(denominator, 1e-8)
        raw_weights = (self.eigvals_slow ** t) / denominator
        return raw_weights / np.sum(raw_weights)
    
    def generate_diagnostic_report(self, results: Dict[str, Any]):
        """生成详细的诊断报告。"""
        print("\n" + "="*80)
        print("DIAGNOSTIC REPORT - diffusion_time 敏感性分析")
        print("="*80)
        
        # 1. 特征值分析
        print("\n1. 特征值分析:")
        print(f"   特征值总数: {self.n_features} (慢变量: {self.n_slow_features})")
        print(f"   特征值范围: {self.eigval_stats['min']:.6f} 到 {self.eigval_stats['max']:.6f}")
        print(f"   特征值中位数: {self.eigval_stats['median']:.6f}")
        
        # 判断特征值衰减速度
        eigval_ratio = self.eigvals_slow[0] / self.eigvals_slow[-1] if self.eigvals_slow[-1] > 0 else float('inf')
        if eigval_ratio > 100:
            print(f"   ⚠ 特征值衰减非常快（最大/最小={eigval_ratio:.0f}），这可能导致 diffusion_time 不敏感")
        elif eigval_ratio > 10:
            print(f"   ✓ 特征值衰减适中（最大/最小={eigval_ratio:.0f}）")
        else:
            print(f"   ⚠ 特征值衰减较慢（最大/最小={eigval_ratio:.0f}），可能需要调整算法")
        
        # 2. 敏感性分析
        print("\n2. 方法敏感性分析 (分数越高越好):")
        sensitivity_scores = results['comparisons']['sensitivity_analysis']
        
        for method_name, sensitivity in sensitivity_scores.items():
            score = sensitivity.get('sensitivity_score', 0)
            top5_change = sensitivity.get('top5_ratio_change', 0)
            print(f"   {method_name:15s}: 敏感性分数={score:.4f}, Top5比例变化={top5_change:.4f}")
        
        # 3. 方法质量比较
        print("\n3. 方法质量比较 (质量分数越高越好):")
        quality_scores = results['comparisons']['method_comparison']
        
        for method_name, quality in quality_scores.items():
            score = quality.get('quality_score', 0)
            avg_top5 = quality.get('avg_top5_ratio', 0)
            avg_dim = quality.get('avg_effective_dim', 0)
            print(f"   {method_name:15s}: 质量分数={score:.4f}, 平均Top5比例={avg_top5:.4f}, 平均有效维度={avg_dim:.1f}")
        
        # 4. 具体比较 diffusion_time=10 和 100
        print("\n4. diffusion_time=10 与 100 的详细比较 (原始方法):")
        if 10 in results['methods']['original'] and 100 in results['methods']['original']:
            w10 = results['methods']['original'][10]
            w100 = results['methods']['original'][100]
            
            print(f"   Top5比例: {w10['top5_sum_ratio']:.4f} (t=10) vs {w100['top5_sum_ratio']:.4f} (t=100)")
            print(f"   有效维度: {w10['effective_dimensions']:.1f} (t=10) vs {w100['effective_dimensions']:.1f} (t=100)")
            print(f"   权重熵: {w10['entropy']:.4f} (t=10) vs {w100['entropy']:.4f} (t=100)")
            
            # 计算差异
            diff_top5 = abs(w10['top5_sum_ratio'] - w100['top5_sum_ratio'])
            diff_entropy = abs(w10['entropy'] - w100['entropy'])
            
            if diff_top5 < 0.01 and diff_entropy < 0.1:
                print(f"   ⚠ 差异非常小！Top5比例差异={diff_top5:.6f}, 熵差异={diff_entropy:.6f}")
                print(f"   这解释了为什么降维结果相似。")
        
        # 5. 推荐
        print("\n5. 推荐:")
        for i, rec in enumerate(results['comparisons']['recommendations'], 1):
            print(f"   {i}. {rec}")
        
        print("\n" + "="*80)
    
    def plot_results(self, results: Dict[str, Any], save_path: str = None):
        """绘制分析结果图表。"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Diffusion Time Sensitivity Analysis (n_features={self.n_slow_features})', 
                    fontsize=16, fontweight='bold')
        
        # 1. 特征值分布
        ax = axes[0, 0]
        ax.plot(range(1, len(self.eigvals_slow)+1), self.eigvals_slow, 'b-o', markersize=3)
        ax.set_xlabel('Feature Index')
        ax.set_ylabel('Eigenvalue (λ)')
        ax.set_title('Eigenvalue Distribution')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        # 2. 特征时间尺度
        ax = axes[0, 1]
        ax.plot(range(1, len(self.time_scales)+1), self.time_scales, 'g-o', markersize=3)
        ax.set_xlabel('Feature Index')
        ax.set_ylabel('Time Scale (τ)')
        ax.set_title('Characteristic Time Scales')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        # 3. 不同方法的敏感性分数
        ax = axes[0, 2]
        methods = list(results['comparisons']['sensitivity_analysis'].keys())
        scores = [results['comparisons']['sensitivity_analysis'][m].get('sensitivity_score', 0) 
                 for m in methods]
        
        bars = ax.bar(range(len(methods)), scores)
        ax.set_xlabel('Method')
        ax.set_ylabel('Sensitivity Score')
        ax.set_title('Method Sensitivity Comparison')
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 为最高分添加标注
        if scores:
            max_idx = np.argmax(scores)
            bars[max_idx].set_color('red')
            ax.text(max_idx, scores[max_idx], f'{scores[max_idx]:.3f}', 
                   ha='center', va='bottom', fontweight='bold')
        
        # 4. Top5比例随 diffusion_time 的变化
        ax = axes[1, 0]
        diffusion_times = sorted(results['diffusion_times'])
        
        for method_name in results['methods'].keys():
            top5_ratios = [results['methods'][method_name][t]['top5_sum_ratio'] 
                          for t in diffusion_times]
            ax.plot(diffusion_times, top5_ratios, 'o-', label=method_name, alpha=0.7)
        
        ax.set_xlabel('Diffusion Time (t)')
        ax.set_ylabel('Top5 Weight Ratio')
        ax.set_title('Top5 Weight Ratio vs Diffusion Time')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        ax.set_xscale('log')
        
        # 5. 有效维度随 diffusion_time 的变化
        ax = axes[1, 1]
        for method_name in results['methods'].keys():
            effective_dims = [results['methods'][method_name][t]['effective_dimensions'] 
                            for t in diffusion_times]
            ax.plot(diffusion_times, effective_dims, 'o-', label=method_name, alpha=0.7)
        
        ax.set_xlabel('Diffusion Time (t)')
        ax.set_ylabel('Effective Dimensions')
        ax.set_title('Effective Dimensions vs Diffusion Time')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        ax.set_xscale('log')
        
        # 6. 权重熵随 diffusion_time 的变化
        ax = axes[1, 2]
        for method_name in results['methods'].keys():
            entropies = [results['methods'][method_name][t]['entropy'] 
                        for t in diffusion_times]
            ax.plot(diffusion_times, entropies, 'o-', label=method_name, alpha=0.7)
        
        ax.set_xlabel('Diffusion Time (t)')
        ax.set_ylabel('Weight Entropy')
        ax.set_title('Weight Entropy vs Diffusion Time')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        ax.set_xscale('log')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n图表已保存到: {save_path}")
        else:
            plt.show()


def load_eigvals_from_file(filepath: str) -> np.ndarray:
    """从文件加载特征值。"""
    try:
        if filepath.endswith('.npy'):
            eigvals = np.load(filepath)
        elif filepath.endswith('.txt') or filepath.endswith('.csv'):
            eigvals = np.loadtxt(filepath, delimiter=',')
        else:
            raise ValueError(f"不支持的文件格式: {filepath}")
        
        # 确保特征值是降序排列
        eigvals = np.sort(eigvals)[::-1]
        return eigvals
    
    except Exception as e:
        print(f"加载特征值时出错: {e}")
        raise


def main():
    """主函数：解析命令行参数并运行测试。"""
    parser = argparse.ArgumentParser(
        description='Potentia算法diffusion_time参数敏感性测试工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python diffusion_time_sensitivity_test.py --eigvals "0.99,0.95,0.9,0.8,0.7,0.6,0.5" --diffusion_times "1,5,10,20,50,100"
  python diffusion_time_sensitivity_test.py --eigvals_file eigenvalues.npy --diffusion_times "10,20,30,40,50,100"
        """
    )
    
    parser.add_argument('--eigvals', type=str,
                       help='逗号分隔的特征值列表（降序），例如 "0.99,0.95,0.9,0.8"')
    
    parser.add_argument('--eigvals_file', type=str,
                       help='包含特征值的文件路径（支持.npy, .txt, .csv格式）')
    
    parser.add_argument('--diffusion_times', type=str, default="1,5,10,20,50,100",
                       help='逗号分隔的diffusion_time值列表（默认: "1,5,10,20,50,100"）')
    
    parser.add_argument('--output', type=str, default='diffusion_time_analysis.json',
                       help='输出JSON文件路径（默认: diffusion_time_analysis.json）')
    
    parser.add_argument('--plot', type=str, default='diffusion_time_analysis.png',
                       help='输出图表文件路径（默认: diffusion_time_analysis.png）')
    
    parser.add_argument('--verbose', action='store_true', default=True,
                       help='输出详细调试信息')
    
    args = parser.parse_args()
    
    # 加载特征值
    if args.eigvals_file:
        eigvals = load_eigvals_from_file(args.eigvals_file)
    elif args.eigvals:
        eigvals = np.array([float(x.strip()) for x in args.eigvals.split(',')])
        # 确保降序排列
        eigvals = np.sort(eigvals)[::-1]
    else:
        # 如果没有提供特征值，使用示例数据
        print("警告：未提供特征值，使用示例数据...")
        n = 50
        eigvals = np.array([1.0] + [0.99 * (0.9 ** i) for i in range(n)])
    
    # 解析 diffusion_times
    diffusion_times = [int(x.strip()) for x in args.diffusion_times.split(',')]
    
    print(f"特征值数量: {len(eigvals)}")
    print(f"测试的 diffusion_times: {diffusion_times}")
    
    # 运行测试
    tester = DiffusionTimeSensitivityTester(eigvals, verbose=args.verbose)
    results = tester.run_all_tests(diffusion_times)
    
    # 保存结果
    with open(args.output, 'w') as f:
        # 将numpy数组转换为列表以便JSON序列化
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        # 递归转换
        import json
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                                    np.int16, np.int32, np.int64, np.uint8,
                                    np.uint16, np.uint32, np.uint64)):
                    return int(obj)
                elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                return super(NumpyEncoder, self).default(obj)
        
        json.dump(results, f, indent=2, cls=NumpyEncoder)
        print(f"\n详细结果已保存到: {args.output}")
    
    # 生成图表
    try:
        tester.plot_results(results, save_path=args.plot)
    except Exception as e:
        print(f"生成图表时出错: {e}")
        print("继续执行...")
    
    print("\n" + "="*80)
    print("测试完成！")
    print("="*80)


if __name__ == "__main__":
    main()
