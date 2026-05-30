# 糖尿病数字孪生与精准防控系统

基于中国2型糖尿病患者数据，构建数字孪生模型模拟不同干预方案效果。

## 功能特性
- 📊 患者基线信息展示（年龄/BMI/病程等）
- 📈 历史血糖趋势可视化
- 💊 干预方案配置与效果模拟
- 🤖 智能治疗建议生成
- 🔮 LSTM时序预测（未来3个月HbA1c）

## 技术栈
Python | Streamlit | PyTorch | LSTM | Pandas | Matplotlib

## 快速开始
1. 安装依赖：`pip install -r requirements.txt`
2. 生成数据：`python src/china_generator.py`
3. 训练模型：`python src/twin_predictor.py`
4. 启动看板：`python src/run_dashboard.py` 或 `streamlit run dashboard/app.py`

## 项目结构
- `dashboard/app.py` - Streamlit前端
- `src/china_generator.py` - 合成数据生成
- `src/twin_predictor.py` - LSTM模型训练
- `src/intervention_simulator.py` - 干预效果模拟
- `src/charls_loader.py` - CHARLS数据加载
- `src/run_dashboard.py` - 一键启动脚本

## 说明
本项目为统计建模比赛项目，数据为合成数据或公开调查数据。