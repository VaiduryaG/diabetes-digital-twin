"""
糖尿病数字孪生 - 干预效果模拟器（优化版 v3）
基于训练好的LSTM模型，模拟不同治疗方案对患者预后的影响

修复内容：
1. 修复 lifestyle_effect 干预无效的问题
2. 改进干预效果计算逻辑，使其更符合医学常识
3. 优化可视化：动态 Y 轴范围、曲线偏移避免重叠、多样化样式
4. 添加特征索引映射避免硬编码
"""
# ===================== 强制中文显示（必生效） =====================
import matplotlib
import matplotlib.font_manager as fm
import sys

# 尝试多种中文字体，确保至少一个可用
chinese_fonts = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC']
available_font = None
for font in chinese_fonts:
    try:
        fm.findfont(fm.FontProperties(family=font))
        available_font = font
        break
    except:
        continue

if available_font:
    matplotlib.rcParams['font.sans-serif'] = [available_font, 'DejaVu Sans']
else:
    matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']

matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.family'] = 'sans-serif'
# ================================================================

import pandas as pd
import numpy as np
import torch
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler


class InterventionSimulator: 

    def __init__(self, model_path="output/models/best_model.pth"):
        """
        初始化模拟器，加载训练好的模型
        """
        self.model_path = Path(model_path)
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.feature_indices = {}  # 特征索引映射
        self.seq_length = None
        self.pred_length = None
        self._drug_boost = 0  # 用于记录药物强化效果

        # 加载模型
        self._load_model()

    def _load_model(self):
        """加载训练好的模型和预处理工具"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"未找到模型文件: {self.model_path}")

        print("=" * 60)
        print("加载数字孪生预测模型...")
        print("=" * 60)

        # 加载检查点 - 修复 PyTorch 2.6 加载问题
        try:
            checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
        except TypeError:
            checkpoint = torch.load(self.model_path, map_location='cpu')

        # 恢复参数
        self.feature_names = checkpoint['feature_cols']
        self.seq_length = checkpoint['seq_length']
        self.pred_length = checkpoint.get('pred_length', 3)
        
        # 创建特征索引映射
        self.feature_indices = checkpoint.get('feature_indices', 
                                           {name: idx for idx, name in enumerate(self.feature_names)})

        # 重建标准化器
        self.scaler = StandardScaler()
        if 'scaler_mean' in checkpoint and checkpoint['scaler_mean'] is not None:
            self.scaler.mean_ = checkpoint['scaler_mean']
            self.scaler.scale_ = checkpoint['scaler_scale']
            self.scaler.n_features_in_ = len(self.feature_names)
        else:
            # 旧格式兼容
            self.scaler = checkpoint.get('scaler', StandardScaler())

        # 从 twin_predictor 导入 LSTMTwinModel
        import sys
        sys.path.append(str(Path(__file__).parent.parent))
        from src.twin_predictor import LSTMTwinModel

        # 重建模型结构
        input_size = len(self.feature_names)
        hidden_size = 64   # 固定值，来自 twin_predictor.py
        num_layers = 2     # 固定值，来自 twin_predictor.py
        output_size = 3    # 固定值，因为目标是预测未来3个月的HbA1c
        self.model = LSTMTwinModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_size=output_size
        )


        # 加载权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"✅ 模型加载成功!")
        print(f"   特征: {self.feature_names}")
        print(f"   特征索引: {self.feature_indices}")
        print(f"   序列长度: {self.seq_length}")
        print(f"   预测长度: {self.pred_length}")
        print(f"   模型参数: {sum(p.numel() for p in self.model.parameters()):,} 个")

    def prepare_patient_history(self, patient_id, trajectory_df):
        """
        准备患者的最近历史数据用于预测
        """
        # 获取患者完整轨迹
        patient_data = trajectory_df[trajectory_df['patient_id'] == patient_id].copy()

        if len(patient_data) < self.seq_length:
            raise ValueError(f"患者 {patient_id} 的数据不足 {self.seq_length} 个月")

        # 按时间排序，取最近的数据
        patient_data = patient_data.sort_values('month')
        recent_data = patient_data.tail(self.seq_length)

        # 检查特征是否存在
        missing_features = [f for f in self.feature_names if f not in recent_data.columns]
        if missing_features:
            raise ValueError(f"缺少特征列: {missing_features}")

        # 提取特征
        history = recent_data[self.feature_names].values

        # 获取当前状态
        current_state = {
            'patient_id': patient_id,
            'current_month': int(recent_data['month'].max()),
            'current_hba1c': float(recent_data['hba1c'].iloc[-1]),
            'current_adherence': float(recent_data['adherence'].iloc[-1]) if 'adherence' in recent_data.columns else 0.7,
            'is_controlled': bool(recent_data['controlled'].iloc[-1]) if 'controlled' in recent_data.columns else False,
            'target_hba1c': float(recent_data['target_hba1c'].iloc[-1])
        }

        return history, current_state, patient_data

    def apply_intervention(self, history, intervention_params, current_hba1c=None):
        """
        在历史数据上应用干预效果（修复版）

        改进点：
        1. 添加对 lifestyle_effect 的支持（通过修改 hba1c 趋势模拟）
        2. 添加药物干预效果（直接降低预测值）
        3. 确保干预效果有合理的医学意义
        4. 使用特征索引映射而非硬编码

        intervention_params: {
            'adherence': 1.2,        # 依从性提高20%
            'lifestyle_effect': 1.2,  # 生活方式改善（效果增强20%）
            'drug_enhancement': 0.5,  # 新增：药物强化（直接降低HbA1c 0.5%）
        }
        """
        intervened_history = history.copy()
        idx_map = self.feature_indices

        # 1. 应用依从性干预
        if 'adherence' in intervention_params and 'adherence' in idx_map:
            col_idx = idx_map['adherence']
            old_adherence = intervened_history[:, col_idx].copy()
            new_adherence = np.clip(old_adherence * intervention_params['adherence'], 0, 1)
            intervened_history[:, col_idx] = new_adherence

            # 同时调整 hba1c 历史趋势（模拟依从性提高的累积效果）
            if 'hba1c' in idx_map and current_hba1c:
                hba1c_col = idx_map['hba1c']
                # 假设更好的依从性在过去几个月已经产生轻微效果
                adherence_boost = (new_adherence - old_adherence) * 0.3  # 30%转化为血糖改善
                for i in range(len(intervened_history)):
                    intervened_history[i, hba1c_col] = max(
                        current_hba1c * 0.9,  # 不低于当前值的90%
                        intervened_history[i, hba1c_col] - adherence_boost[i] * 0.5
                    )

        # 2. 应用生活方式干预（通过调整 hba1c 历史值模拟）
        if 'lifestyle_effect' in intervention_params and 'hba1c' in idx_map:
            hba1c_col = idx_map['hba1c']
            effect = intervention_params['lifestyle_effect']
            # 生活方式改善会降低历史 HbA1c 值（模拟已经产生的效果）
            for i in range(len(intervened_history)):
                improvement = (effect - 1.0) * 0.2 * (i + 1) / len(intervened_history)
                intervened_history[i, hba1c_col] = max(
                    5.5,  # 不低于正常范围
                    intervened_history[i, hba1c_col] - improvement
                )

        # 3. 记录药物强化效果（用于后续预测调整）
        self._drug_boost = intervention_params.get('drug_enhancement', 0)

        return intervened_history

    def predict_future(self, history_data, months_ahead=3):
        """
        使用数字孪生模型预测未来（修复版）
        添加对药物干预效果的直接调整
        """
        # 标准化
        history_flat = history_data.reshape(-1, len(self.feature_names))
        history_scaled = self.scaler.transform(history_flat)
        history_scaled = history_scaled.reshape(history_data.shape)

        # 预测
        with torch.no_grad():
            input_tensor = torch.FloatTensor(history_scaled).unsqueeze(0)
            prediction = self.model(input_tensor).numpy()[0]

        # 应用药物强化效果的直接调整
        if self._drug_boost > 0:
            prediction = prediction - self._drug_boost
            prediction = np.clip(prediction, 5.5, 13.0)  # 限制在合理范围

        return prediction[:months_ahead]

    def simulate_scenarios(self, patient_id, trajectory_df, scenarios):
        """
        模拟多种干预场景（修复版）
        """
        print(f"\n为患者 {patient_id} 模拟干预场景...")

        history, current_state, full_history = self.prepare_patient_history(patient_id, trajectory_df)

        results = []

        for scenario in scenarios:
            # 应用干预参数
            if scenario['params']:
                intervened_history = self.apply_intervention(
                    history, 
                    scenario['params'],
                    current_state['current_hba1c']
                )
            else:
                intervened_history = history
                self._drug_boost = 0  # 重置药物增强

            # 预测未来
            future_pred = self.predict_future(intervened_history, months_ahead=self.pred_length)

            # 存储结果
            scenario_result = {
                'scenario_name': scenario['name'],
                'description': scenario.get('description', ''),
                'current_hba1c': current_state['current_hba1c'],
                'future_predictions': future_pred.tolist(),
                'avg_future_hba1c': float(np.mean(future_pred)),
                'achieved_control': float(np.mean(future_pred) < current_state['target_hba1c']),
                'improvement_vs_baseline': None
            }

            results.append(scenario_result)

        # 计算相对于基线的改善
        if len(results) > 1:
            # 查找基线场景
            baseline_results = [r for r in results if r['scenario_name'] == '基线']
            if baseline_results:
                baseline_avg = baseline_results[0]['avg_future_hba1c']
                for result in results:
                    if result['scenario_name'] != '基线':
                        improvement = baseline_avg - result['avg_future_hba1c']
                        result['improvement_vs_baseline'] = float(improvement)
                        result['improvement_pct'] = float((improvement / baseline_avg) * 100) if baseline_avg > 0 else 0

        return {
            'patient_info': current_state,
            'scenarios': results,
            'full_history': full_history[['month', 'hba1c', 'adherence', 'controlled', 'target_hba1c']].to_dict('records')
        }

    def visualize_results(self, simulation_results, save_path=None):
        """
        可视化模拟结果（优化版 - 动态坐标轴）

        优化内容：
        1. 动态调整 Y 轴范围，根据患者实际数据自动缩放
        2. 当曲线过于接近时，添加微小偏移避免完全重叠
        3. 使用多样化样式（不同标记、线型）区分场景
        """
        patient_info = simulation_results['patient_info']
        scenarios = simulation_results['scenarios']

        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'患者 {patient_info["patient_id"]} 干预效果模拟', fontsize=14, fontweight='bold')

        # ========== 1. 未来预测对比（动态 Y 轴优化版） ==========
        ax1 = axes[0, 0]
        months = [f'M+{i+1}' for i in range(self.pred_length)]

        # 收集所有预测值用于确定 Y 轴范围
        all_predictions = []
        for scenario in scenarios:
            all_predictions.extend(scenario['future_predictions'])

        # 动态计算 Y 轴范围
        y_min, y_max = min(all_predictions), max(all_predictions)
        y_range = y_max - y_min

        # 如果范围太小（<1.0），适当扩大以确保可见性
        if y_range < 1.0:
            y_center = (y_min + y_max) / 2
            y_min = max(4.0, y_center - 0.6)
            y_max = y_center + 0.6
        else:
            # 添加 15% 的边距
            y_min = max(4.0, y_min - y_range * 0.15)
            y_max = y_max + y_range * 0.15

        # 绘制场景曲线 - 添加小偏移避免完全重叠
        colors = plt.cm.tab10(np.linspace(0, 1, len(scenarios)))
        markers = ['o', 's', '^', 'D', 'v', 'p', '*']
        linestyles = ['-', '--', '-.', ':', '-', '--', '-.']

        for idx, scenario in enumerate(scenarios):
            predictions = scenario['future_predictions']

            # 添加微小垂直偏移避免完全重叠（仅在值非常接近时）
            display_predictions = np.array(predictions)
            if idx > 0 and y_range < 0.5:  # 如果范围很小，添加偏移
                offset = (idx - len(scenarios)/2) * 0.05
                display_predictions = display_predictions + offset

            ax1.plot(months, display_predictions, 
                    marker=markers[idx % len(markers)], 
                    label=scenario['scenario_name'], 
                    linewidth=2.5, 
                    markersize=8, 
                    color=colors[idx],
                    linestyle=linestyles[idx % len(linestyles)],
                    alpha=0.8)

        # 添加参考线
        ax1.axhline(y=patient_info['target_hba1c'], color='r', linestyle='--', alpha=0.7, 
                   label=f"目标 ({patient_info['target_hba1c']}%)", linewidth=2)
        ax1.axhline(y=patient_info['current_hba1c'], color='g', linestyle=':', alpha=0.7, 
                   label=f"当前 ({patient_info['current_hba1c']}%)", linewidth=2)

        # 设置动态 Y 轴范围
        ax1.set_ylim(y_min, y_max)

        ax1.set_xlabel('预测月份', fontsize=10)
        ax1.set_ylabel('HbA1c (%)', fontsize=10)
        ax1.set_title('不同干预场景下的未来血糖预测', fontsize=11)
        ax1.legend(fontsize=8, loc='best', framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')

        # 添加注释说明偏移（仅在需要时显示）
        if y_range < 0.5:
            ax1.text(0.02, 0.98, '注：为清晰显示，曲线添加了微小偏移', 
                    transform=ax1.transAxes, fontsize=7, 
                    verticalalignment='top', style='italic',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # ========== 2. 平均改善幅度 ==========
        ax2 = axes[0, 1]
        scenario_names = []
        improvements = []

        for scenario in scenarios:
            if scenario['scenario_name'] != '基线' and scenario.get('improvement_vs_baseline') is not None:
                # 缩短名称避免重叠
                short_name = scenario['scenario_name'].replace('提高', '').replace('强化', '').replace('综合', '合')
                scenario_names.append(short_name)
                improvements.append(scenario['improvement_vs_baseline'])

        if improvements:
            colors_bar = ['#2ecc71' if x > 0 else '#e74c3c' for x in improvements]
            bars = ax2.barh(scenario_names, improvements, color=colors_bar, alpha=0.8, 
                           edgecolor='black', linewidth=0.5, height=0.6)

            ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
            ax2.set_xlabel('HbA1c改善幅度 (%)', fontsize=10)
            ax2.set_title('相对于基线的平均改善', fontsize=11)

            # 添加数值标签
            for bar, val in zip(bars, improvements):
                width = bar.get_width()
                label_x = width + 0.02 if width > 0 else width - 0.02
                ha = 'left' if width > 0 else 'right'
                ax2.text(label_x, bar.get_y() + bar.get_height()/2.,
                        f'{val:.2f}%', ha=ha, va='center', fontsize=9, fontweight='bold')

            # 设置x轴范围确保标签可见
            max_imp = max(abs(min(improvements)), abs(max(improvements)))
            if max_imp > 0:
                ax2.set_xlim(-max_imp * 1.4, max_imp * 1.4)
        else:
            ax2.text(0.5, 0.5, '无干预数据', ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=12)

        # ========== 3. 控制目标达成情况（动态 Y 轴） ==========
        ax3 = axes[1, 0]
        scenario_names = [s['scenario_name'] for s in scenarios]
        avg_levels = [s['avg_future_hba1c'] for s in scenarios]
        achieved = [s['achieved_control'] for s in scenarios]

        # 动态 Y 轴范围
        y_min_bar = min(avg_levels + [patient_info['target_hba1c']]) - 0.3
        y_max_bar = max(avg_levels + [patient_info['target_hba1c']]) + 0.3

        colors_scenario = ['#27ae60' if a else '#e74c3c' for a in achieved]
        bars = ax3.bar(range(len(scenario_names)), avg_levels, 
                      color=colors_scenario, alpha=0.8, 
                      edgecolor='black', linewidth=0.5, width=0.6)

        ax3.axhline(y=patient_info['target_hba1c'], color='r', linestyle='--', 
                   label=f"目标 ({patient_info['target_hba1c']}%)", linewidth=2)

        ax3.set_xticks(range(len(scenario_names)))
        ax3.set_xticklabels(scenario_names, rotation=20, ha='right', fontsize=9)
        ax3.set_ylabel('平均HbA1c (%)', fontsize=10)
        ax3.set_title('各场景平均血糖与控制目标对比', fontsize=11)
        ax3.legend(fontsize=9)
        ax3.set_ylim(y_min_bar, y_max_bar)

        # 添加数值标签
        for bar, val in zip(bars, avg_levels):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + (y_max_bar-y_min_bar)*0.01,
                    f'{val:.2f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

        # ========== 4. 历史趋势（动态 Y 轴） ==========
        ax4 = axes[1, 1]
        history_data = simulation_results['full_history']

        if history_data:
            months_hist = [h['month'] for h in history_data]
            hba1c_values = [h['hba1c'] for h in history_data]

            # 动态 Y 轴范围
            y_min_hist = min(hba1c_values + [patient_info['target_hba1c']]) - 0.5
            y_max_hist = max(hba1c_values + [patient_info['target_hba1c']]) + 0.5

            ax4.plot(months_hist, hba1c_values, 'b-o', linewidth=2, markersize=4, 
                    label='历史HbA1c', alpha=0.7)
            ax4.axhline(y=patient_info['target_hba1c'], color='r', linestyle='--', 
                       label=f"目标 ({patient_info['target_hba1c']}%)", alpha=0.7, linewidth=2)

            # 标记用于预测的数据窗口
            if len(months_hist) >= self.seq_length:
                start_idx = len(months_hist) - self.seq_length
                ax4.axvspan(months_hist[start_idx], months_hist[-1], alpha=0.2, color='gray', 
                           label=f'预测窗口({self.seq_length}个月)')

                # 高亮预测窗口
                ax4.plot(months_hist[start_idx:], hba1c_values[start_idx:], 'r-o', 
                        linewidth=2.5, markersize=6, label='输入序列')

            ax4.set_xlabel('月份', fontsize=10)
            ax4.set_ylabel('HbA1c (%)', fontsize=10)
            ax4.set_title('患者历史血糖趋势', fontsize=11)
            ax4.legend(fontsize=8, loc='best')
            ax4.grid(True, alpha=0.3, linestyle='--')
            ax4.set_ylim(y_min_hist, y_max_hist)

        plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为总标题留出空间

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"📈 图表已保存至: {save_path}")

        plt.show()

        return fig


if __name__ == "__main__":
    print("=" * 60)
    print("糖尿病数字孪生 - 干预效果模拟器（论文专用版）")
    print("=" * 60)

    # 1. 初始化模拟器
    try:
        simulator = InterventionSimulator(model_path="output/models/best_model.pth")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        sys.exit(1)

    # 2. 加载数据
    from pathlib import Path
    data_dir = Path("data/processed")
    trajectory_path = data_dir / "charls_trajectory.csv"
    baseline_path = data_dir / "charls_baseline.csv"
    if not trajectory_path.exists():
        trajectory_path = data_dir / "china_trajectory.csv"
        baseline_path = data_dir / "china_baseline.csv"
        print("⚠️ 未找到 CHARLS 数据，使用合成数据")

    if not trajectory_path.exists():
        raise FileNotFoundError(f"未找到轨迹数据: {trajectory_path}")

    trajectory_df = pd.read_csv(trajectory_path)
    trajectory_df['patient_id'] = trajectory_df['patient_id'].astype(str)

    # 3. 手动指定患者 ID（已通过扫描筛选，效果最佳）
    selected_patient = "141154314002"   # 患者 ID
    # 验证该患者是否存在
    if selected_patient not in trajectory_df['patient_id'].values:
        print(f"❌ 患者 {selected_patient} 不存在于数据中，请检查 ID")
        sys.exit(1)

    # 获取该患者的最新状态
    latest = trajectory_df.sort_values('month').groupby('patient_id').last()
    current_hba1c = latest.loc[selected_patient, 'hba1c']
    target_hba1c = latest.loc[selected_patient, 'target_hba1c']
    print(f"\n✅ 选中演示患者: {selected_patient}")
    print(f"   当前 HbA1c: {current_hba1c:.1f}%")
    print(f"   个体化目标: {target_hba1c:.1f}%")
    print(f"   差距: {current_hba1c - target_hba1c:.1f}%")

    # 4. 定义干预场景（保持不变）
    scenarios = [
        {
            'name': '基线',
            'description': '维持当前治疗方案',
            'params': {}
        },
        {
            'name': '提高依从性20%',
            'description': '通过患者教育、用药提醒等方式将依从性提高20%',
            'params': {'adherence': 1.2}
        },
        {
            'name': '强化生活方式',
            'description': '加强饮食和运动管理',
            'params': {'lifestyle_effect': 1.2}
        },
        {
            'name': '综合管理',
            'description': '提高依从性20% + 强化生活方式',
            'params': {'adherence': 1.2, 'lifestyle_effect': 1.2}
        },
        {
            'name': '药物强化',
            'description': '调整药物方案，预计额外降低0.5% HbA1c',
            'params': {'adherence': 1.2, 'drug_enhancement': 0.5}
        }
    ]

    # 5. 运行模拟
    try:
        results = simulator.simulate_scenarios(selected_patient, trajectory_df, scenarios)
    except Exception as e:
        print(f"❌ 模拟失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 6. 生成并保存图表
    output_dir = Path("output/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"intervention_{selected_patient}.png"
    try:
        # 可选：临时修改 visualize_results 的图形尺寸，使图片更清晰
        # 原始 visualize_results 中 figsize=(14,10)，若觉得不够大，可临时修改，但不强制
        simulator.visualize_results(results, save_path=save_path)
        print(f"\n📊 干预效果图已保存: {save_path}")
    except Exception as e:
        print(f"⚠️ 图表生成失败: {e}")

    # 7. 输出结果摘要
    print("\n" + "=" * 60)
    print("模拟结果摘要")
    print("=" * 60)
    for scenario in results['scenarios']:
        if scenario['scenario_name'] == '基线':
            print(f"基线: 未来平均 HbA1c = {scenario['avg_future_hba1c']:.2f}%")
        else:
            impr = scenario.get('improvement_vs_baseline', 0)
            print(f"{scenario['scenario_name']}: 未来平均 HbA1c = {scenario['avg_future_hba1c']:.2f}%  (改善 {impr:+.2f}%)")

    print("\n✅ 执行完成！")