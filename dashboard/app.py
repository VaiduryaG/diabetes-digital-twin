"""
糖尿病数字孪生与精准防控系统 - 终极修复版
完全移除 Plotly，使用 Streamlit 原生图表 + Matplotlib
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(
    page_title="糖尿病数字孪生系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# 兼容低版本Streamlit
try:
    from streamlit import cache_data
    data_cache = cache_data
except ImportError:
    data_cache = st.cache


@st.cache(allow_output_mutation=True)
def load_model_cached():
    """加载预测模型"""
    try:
        from src.intervention_simulator import InterventionSimulator
        model_path = PROJECT_ROOT / "output" / "models" / "best_model.pth"
        if not model_path.exists():
            return None
        simulator = InterventionSimulator(model_path=str(model_path))
        return simulator
    except Exception as e:
        return None


@data_cache
def load_data():
    """加载患者数据"""
    data_dir = PROJECT_ROOT / "data" / "processed"
    try:
        baseline_path = data_dir / "charls_baseline.csv"
        trajectory_path = data_dir / "charls_trajectory.csv"
        if not baseline_path.exists():
            baseline_path = data_dir / "china_baseline.csv"
            trajectory_path = data_dir / "china_trajectory.csv"
        
        baseline = pd.read_csv(baseline_path)
        trajectory = pd.read_csv(trajectory_path)
        baseline['patient_id'] = baseline['patient_id'].astype(str)
        trajectory['patient_id'] = trajectory['patient_id'].astype(str)
        baseline['_data_source'] = 'CHARLS' if 'charls' in str(baseline_path) else 'Synthetic'
        return baseline, trajectory
    except Exception as e:
        st.error(f"数据错误：{e}")
        return None, None


def get_patient_list(baseline_df):
    if baseline_df is None:
        return []
    return baseline_df['patient_id'].unique().tolist()


def get_patient_baseline(baseline_df, patient_id):
    patient_id = str(patient_id)
    matches = baseline_df[baseline_df['patient_id'] == patient_id]
    if len(matches) == 0:
        raise ValueError(f"找不到患者 {patient_id}")
    return matches.iloc[0]


def get_patient_trajectory(trajectory_df, patient_id):
    patient_id = str(patient_id)
    return trajectory_df[trajectory_df['patient_id'] == patient_id].sort_values('month')


def plot_trajectory_matplotlib(patient_trajectory, target_hba1c):
    """
    🔧 使用 Matplotlib 绘制历史轨迹（100%兼容）
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    months = patient_trajectory['month'].values
    hba1c = patient_trajectory['hba1c'].values
    
    # 绘制HbA1c曲线
    ax.plot(months, hba1c, 'b-o', linewidth=2, markersize=6, label='HbA1c')
    
    # 目标线
    ax.axhline(y=target_hba1c, color='r', linestyle='--', linewidth=2, label=f'目标 {target_hba1c}%')
    
    # 控制区域
    ax.axhspan(4, target_hba1c, alpha=0.1, color='green', label='控制区')
    
    # 设置
    ax.set_xlabel('月份', fontsize=12)
    ax.set_ylabel('HbA1c (%)', fontsize=12)
    ax.set_title('历史血糖趋势', fontsize=14, fontweight='bold')
    ax.set_ylim(4, 13)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_intervention_matplotlib(results):
    """
    🔧 使用 Matplotlib 绘制干预对比
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scenarios = results['scenarios']
    months = ['M+1', 'M+2', 'M+3']
    x = np.arange(len(months))
    
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    
    for idx, scenario in enumerate(scenarios):
        preds = scenario['future_predictions']
        ax.plot(x, preds, 'o-', color=colors[idx % len(colors)], 
                linewidth=2, markersize=8, label=scenario['scenario_name'])
    
    # 目标线
    target = results['patient_info']['target_hba1c']
    ax.axhline(y=target, color='r', linestyle='--', linewidth=2, label=f'目标 {target}%')
    
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_xlabel('预测月份', fontsize=12)
    ax.set_ylabel('HbA1c (%)', fontsize=12)
    ax.set_title('不同干预方案效果预测', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_improvement_matplotlib(results):
    """
    🔧 使用 Matplotlib 绘制改善幅度
    """
    scenarios = [s for s in results['scenarios'] if s['scenario_name'] != '基线']
    if not scenarios or 'improvement_vs_baseline' not in scenarios[0]:
        return None
    
    names = [s['scenario_name'] for s in scenarios]
    improvements = [s.get('improvement_vs_baseline', 0) for s in scenarios]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    colors = ['green' if x > 0 else 'red' for x in improvements]
    bars = ax.barh(names, improvements, color=colors, alpha=0.7)
    
    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('HbA1c改善幅度 (%)', fontsize=12)
    ax.set_title('相对于基线的平均改善', fontsize=14, fontweight='bold')
    
    # 添加数值标签
    for bar, val in zip(bars, improvements):
        width = bar.get_width()
        ax.text(width + 0.02 if width > 0 else width - 0.02, 
                bar.get_y() + bar.get_height()/2,
                f'{val:.2f}%', ha='left' if width > 0 else 'right', va='center')
    
    plt.tight_layout()
    return fig


def simplified_simulation(patient_id, trajectory_df, scenarios):
    """简化模拟"""
    patient_id = str(patient_id)
    patient_traj = trajectory_df[trajectory_df['patient_id'] == patient_id].sort_values('month')
    if len(patient_traj) == 0:
        return None
    
    current_hba1c = patient_traj['hba1c'].iloc[-1]
    target_hba1c = patient_traj['target_hba1c'].iloc[-1] if 'target_hba1c' in patient_traj.columns else 7.0
    
    results = {
        'patient_info': {
            'patient_id': patient_id,
            'current_hba1c': current_hba1c,
            'target_hba1c': target_hba1c
        },
        'scenarios': []
    }
    
    baseline_pred = [current_hba1c - i*0.1 for i in range(1, 4)]
    results['scenarios'].append({
        'scenario_name': '基线',
        'future_predictions': baseline_pred,
        'avg_future_hba1c': np.mean(baseline_pred),
        'achieved_control': np.mean(baseline_pred) < target_hba1c
    })
    
    for scenario in scenarios[1:]:
        params = scenario['params']
        reduction = 0
        if 'adherence' in params: reduction += 0.3
        if 'lifestyle_effect' in params: reduction += 0.2
        if 'drug_enhancement' in params: reduction += params['drug_enhancement']
        
        pred = [current_hba1c - i*0.1 - reduction for i in range(1, 4)]
        results['scenarios'].append({
            'scenario_name': scenario['name'],
            'future_predictions': pred,
            'avg_future_hba1c': np.mean(pred),
            'achieved_control': np.mean(pred) < target_hba1c,
            'improvement_vs_baseline': np.mean(baseline_pred) - np.mean(pred)
        })
    
    return results


def generate_recommendation(results):
    """生成建议"""
    if results is None:
        return "数据不足"
    
    scenarios = results['scenarios']
    patient_info = results['patient_info']
    
    best_scenario = None
    best_improvement = 0
    for s in scenarios:
        if s['scenario_name'] != '基线' and 'improvement_vs_baseline' in s:
            if s['improvement_vs_baseline'] > best_improvement:
                best_improvement = s['improvement_vs_baseline']
                best_scenario = s
    
    current = patient_info['current_hba1c']
    target = patient_info['target_hba1c']
    
    recommendations = []
    if current <= target:
        recommendations.append("✅ **当前血糖控制良好**，建议维持现有方案")
    elif current <= target + 1.0:
        recommendations.append("⚠️ **当前血糖轻度超标**，建议加强生活方式干预")
    else:
        recommendations.append("🚨 **当前血糖控制不佳**，建议综合干预或药物强化")
    
    if best_scenario and best_improvement > 0.3:
        recommendations.append(f"""
        💡 **推荐方案：{best_scenario['scenario_name']}**
        - 预计降低 HbA1c **{best_improvement:.2f}%**
        - 3个月后平均血糖：**{best_scenario['avg_future_hba1c']:.2f}%**
        """)
    
    return "\n\n".join(recommendations)


def main():
    st.markdown('<div class="main-header">🏥 糖尿病数字孪生与精准防控系统</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">基于CHARLS真实数据的2型糖尿病患者精准防控与干预效果模拟</div>', unsafe_allow_html=True)

    baseline_df, trajectory_df = load_data()
    if baseline_df is None:
        st.error("数据加载失败")
        st.stop()

    data_source = baseline_df['_data_source'].iloc[0] if '_data_source' in baseline_df.columns else 'Unknown'
    if data_source == 'CHARLS':
        st.success("📊 当前使用 **CHARLS真实调查数据**")
    else:
        st.info("📊 当前使用 **合成模拟数据**")

    simulator = load_model_cached()

    with st.sidebar:
        st.header("👤 患者选择")
        patient_list = get_patient_list(baseline_df)
        if not patient_list:
            st.error("未找到患者数据")
            st.stop()
        
        selected_patient = st.selectbox("选择患者ID", patient_list)
        
        st.markdown("---")
        st.header("💊 干预方案配置")
        
        adherence_boost = st.slider("依从性提升幅度", 0.0, 0.5, 0.2, 0.05)
        lifestyle = st.checkbox("强化生活方式干预", True)
        drug_enhance = st.slider("药物强化力度", 0.0, 1.0, 0.0, 0.1)
        
        st.markdown("---")
        run_simulation = st.button("🚀 运行模拟")

    if selected_patient:
        selected_patient_str = str(selected_patient)
        
        try:
            patient_baseline = get_patient_baseline(baseline_df, selected_patient_str)
            patient_trajectory = get_patient_trajectory(trajectory_df, selected_patient_str)
        except Exception as e:
            st.error(f"获取患者数据失败：{e}")
            st.stop()
        
        if len(patient_trajectory) == 0:
            st.error(f"患者 {selected_patient_str} 没有轨迹数据")
            st.stop()

        # 基本信息
        st.subheader("📋 患者基线信息")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        target_hba1c = patient_trajectory['target_hba1c'].iloc[-1] if 'target_hba1c' in patient_trajectory.columns else 7.0
        
        with col1:
            display_id = selected_patient_str[-8:] if len(selected_patient_str) > 8 else selected_patient_str
            st.metric("患者ID", display_id)
        with col2:
            age = patient_baseline.get('age', 'N/A')
            st.metric("年龄", f"{age}岁" if age != 'N/A' else age)
        with col3:
            gender = patient_baseline.get('gender', 'N/A')
            gender_display = "男" if gender == 'M' else "女" if gender == 'F' else gender
            st.metric("性别", gender_display)
        with col4:
            bmi = patient_baseline.get('bmi', 'N/A')
            st.metric("BMI", f"{bmi:.1f}" if bmi != 'N/A' else bmi)
        with col5:
            st.metric("目标HbA1c", f"{target_hba1c:.1f}%")

        # 关键指标
        st.subheader("🔍 关键指标")
        col1, col2, col3, col4 = st.columns(4)
        
        current_hba1c = patient_trajectory['hba1c'].iloc[-1]
        
        with col1:
            delta = current_hba1c - target_hba1c
            st.metric("当前HbA1c", f"{current_hba1c:.1f}%", f"{delta:+.1f}%", delta_color="inverse")
        with col2:
            st.metric("目标HbA1c", f"{target_hba1c:.1f}%")
        with col3:
            duration = patient_baseline.get('diabetes_duration_years', 'N/A')
            st.metric("病程", f"{duration}年" if duration != 'N/A' else "N/A")
        with col4:
            control_rate = (patient_trajectory['hba1c'] < target_hba1c).mean()
            st.metric("历史达标率", f"{control_rate*100:.1f}%")

        # 🔧 关键：历史血糖趋势 - 使用 Matplotlib
        st.subheader("📈 历史血糖趋势与预测")
        
        col_left, col_right = st.columns([2, 1])
        
        with col_left:
            # 方案1：Matplotlib（100%可靠）
            fig = plot_trajectory_matplotlib(patient_trajectory, target_hba1c)
            st.pyplot(fig)
            plt.close(fig)
            
            # 方案2：原生表格（备用）
            with st.expander("查看数据表格"):
                st.dataframe(patient_trajectory[['month', 'hba1c', 'target_hba1c', 'adherence']])
        
        with col_right:
            st.markdown("#### 当前干预配置")
            config_summary = f"""
            - **依从性提升**: {adherence_boost*100:.0f}%
            - **生活方式干预**: {'开启' if lifestyle else '未开启'}
            - **药物强化**: {drug_enhance:.1f}%
            """
            st.info(config_summary)
            
            st.markdown("#### 历史统计")
            avg_hba1c = patient_trajectory['hba1c'].mean()
            st.write(f"- 平均HbA1c: **{avg_hba1c:.1f}%**")
            st.write(f"- 监测月数: **{len(patient_trajectory)}个月**")

        # 运行模拟
        if run_simulation:
            st.markdown("---")
            st.subheader("🎯 干预效果模拟结果")
            
            scenarios = [
                {'name': '基线', 'description': '维持当前治疗方案', 'params': {}},
                {'name': '提高依从性', 'description': f'依从性提升{adherence_boost*100:.0f}%',
                 'params': {'adherence': 1.0 + adherence_boost}}
            ]
            
            if lifestyle:
                scenarios.append({'name': '强化生活方式', 'description': '饮食运动管理',
                                'params': {'lifestyle_effect': 1.2}})
                scenarios.append({'name': '综合管理', 'description': '依从性+生活方式',
                                'params': {'adherence': 1.0 + adherence_boost, 'lifestyle_effect': 1.2}})
            
            if drug_enhance > 0:
                scenarios.append({'name': '药物强化', 'description': f'药物调整预计降低{drug_enhance:.1f}%',
                                'params': {'adherence': 1.0 + adherence_boost, 'drug_enhancement': drug_enhance}})
            
            with st.spinner('正在运行数字孪生模拟...'):
                if simulator is not None:
                    try:
                        results = simulator.simulate_scenarios(selected_patient_str, trajectory_df, scenarios)
                    except Exception as e:
                        results = simplified_simulation(selected_patient_str, trajectory_df, scenarios)
                else:
                    results = simplified_simulation(selected_patient_str, trajectory_df, scenarios)
            
            if results:
                col_pred, col_imp = st.columns([3, 2])
                
                with col_pred:
                    # Matplotlib 干预对比图
                    fig = plot_intervention_matplotlib(results)
                    st.pyplot(fig)
                    plt.close(fig)
                
                with col_imp:
                    # Matplotlib 改善幅度图
                    fig = plot_improvement_matplotlib(results)
                    if fig:
                        st.pyplot(fig)
                        plt.close(fig)
                    
                    st.markdown("#### 预测详情")
                    pred_data = []
                    for s in results['scenarios']:
                        row = {
                            '方案': s['scenario_name'],
                            '平均HbA1c': f"{s.get('avg_future_hba1c', 0):.2f}%",
                            '达标': '✅' if s['achieved_control'] else '❌'
                        }
                        improvement = s.get('improvement_vs_baseline')
                        row['改善'] = f"{improvement:+.2f}%" if improvement is not None else "-"
                        pred_data.append(row)
                    
                    st.dataframe(pd.DataFrame(pred_data))
                
                st.subheader("💡 智能治疗建议")
                st.markdown(generate_recommendation(results))

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.8rem;">
        基于北京大学CHARLS追踪调查数据 | 数字孪生技术演示系统
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()