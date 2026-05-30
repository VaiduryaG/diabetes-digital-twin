"""
数字孪生核心预测模型（优化版）
使用LSTM预测未来血糖变化 - 针对大数据集优化

优化内容：
1. 使用生成器避免内存溢出
2. 添加进度条显示
3. 支持数据采样（大数据集时自动采样）
4. 修复patient_id类型匹配问题
5. 修复低版本PyTorch兼容性问题
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
from pathlib import Path
import warnings
import gc

warnings.filterwarnings('ignore')


# 简单的进度条实现（不依赖tqdm）
class SimpleProgress:
    def __init__(self, total, desc=""):
        self.total = total
        self.desc = desc
        self.current = 0
        self.print_interval = max(1, total // 20)
    
    def update(self, n=1):
        self.current += n
        if self.current % self.print_interval == 0 or self.current == self.total:
            pct = 100 * self.current / self.total
            print(f"\r   {self.desc}: {self.current}/{self.total} ({pct:.1f}%)", end="")
    
    def close(self):
        print()  # 换行


class DiabetesDataset(Dataset):
    """PyTorch数据集"""
    
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class LSTMTwinModel(nn.Module):
    """LSTM数字孪生模型"""
    
    def __init__(self, input_size=10, hidden_size=64, num_layers=2, output_size=3):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, output_size)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.fc(last_hidden)


class DiabetesDigitalTwin:
    """
    数字孪生系统 - 大数据集优化版
    """
    
    def __init__(self, model_dir="output/models", max_patients=5000):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.scaler = StandardScaler()
        self.model = None
        self.feature_cols = None
        self.seq_length = 6
        self.feature_indices = {}
        self.max_patients = max_patients
        
    def prepare_data(self, baseline_path, trajectory_path):
        """
        准备训练数据 - 优化版（支持大数据集）
        """
        print("=" * 60)
        print("准备数字孪生训练数据（优化版）")
        print("=" * 60)
        
        print("📂 读取数据文件...")
        baseline = pd.read_csv(baseline_path)
        trajectory = pd.read_csv(trajectory_path)
        
        # 关键修复：确保patient_id类型一致（字符串）
        baseline['patient_id'] = baseline['patient_id'].astype(str)
        trajectory['patient_id'] = trajectory['patient_id'].astype(str)
        
        print(f"基线患者: {len(baseline):,}")
        print(f"轨迹记录: {len(trajectory):,}")
        
        # 大数据集采样
        unique_patients = baseline['patient_id'].unique()
        if len(unique_patients) > self.max_patients:
            print(f"\n⚠️  患者数量({len(unique_patients)})超过限制({self.max_patients})，进行随机采样...")
            np.random.seed(42)
            selected_patients = np.random.choice(
                unique_patients, 
                self.max_patients, 
                replace=False
            )
            baseline = baseline[baseline['patient_id'].isin(selected_patients)]
            trajectory = trajectory[trajectory['patient_id'].isin(selected_patients)]
            print(f"采样后: {len(baseline):,}例患者, {len(trajectory):,}条记录")
        
        # 构建特征
        self.feature_cols = [
            'hba1c',
            'adherence',
            'controlled',
            'target_hba1c',
            'month',
        ]
        
        self.feature_indices = {name: idx for idx, name in enumerate(self.feature_cols)}
        print(f"特征映射: {self.feature_indices}")
        
        # 检查特征是否存在
        missing_features = [f for f in self.feature_cols if f not in trajectory.columns]
        if missing_features:
            raise ValueError(f"轨迹数据缺少特征列: {missing_features}")
        
        sequences = []
        targets = []
        patient_ids = []
        
        patient_list = baseline['patient_id'].unique()
        print(f"\n🔧 正在处理 {len(patient_list):,} 个患者...")
        
        # 使用简单进度条
        progress = SimpleProgress(len(patient_list), "构建序列")
        
        for pid in patient_list:
            patient_traj = trajectory[trajectory['patient_id'] == pid]
            
            if len(patient_traj) < self.seq_length + 3:
                progress.update(1)
                continue
            
            patient_traj = patient_traj.sort_values('month')
            
            max_start = len(patient_traj) - self.seq_length - 3 + 1
            for i in range(max_start):
                try:
                    seq_data = patient_traj.iloc[i:i+self.seq_length][self.feature_cols].values
                    target_data = patient_traj.iloc[i+self.seq_length:i+self.seq_length+3]['hba1c'].values
                    
                    if np.isnan(seq_data).any() or np.isnan(target_data).any():
                        continue
                    
                    sequences.append(seq_data)
                    targets.append(target_data)
                    patient_ids.append(pid)
                    
                except Exception:
                    continue
            
            progress.update(1)
        
        progress.close()
        
        if len(sequences) == 0:
            raise ValueError("没有构建任何训练样本，请检查数据")
        
        sequences = np.array(sequences, dtype=np.float32)
        targets = np.array(targets, dtype=np.float32)
        
        print(f"\n✅ 构建样本: {len(sequences):,}个时序窗口")
        print(f"输入维度: {sequences.shape}")
        print(f"输出维度: {targets.shape}")
        
        del baseline, trajectory
        gc.collect()
        
        print("🔧 标准化数据...")
        orig_shape = sequences.shape
        sequences_flat = sequences.reshape(-1, len(self.feature_cols))
        sequences_scaled = self.scaler.fit_transform(sequences_flat)
        sequences = sequences_scaled.reshape(orig_shape)
        
        print("🔧 划分训练/测试集...")
        X_train, X_test, y_train, y_test = train_test_split(
            sequences, targets, test_size=0.2, random_state=42
        )
        
        print(f"\n训练集: {len(X_train):,} | 测试集: {len(X_test):,}")
        
        return X_train, X_test, y_train, y_test, patient_ids
    
    def train(self, X_train, y_train, X_test, y_test, epochs=30, batch_size=128, lr=0.001):
        """
        训练模型 - 修复版（兼容低版本PyTorch）
        """
        print("\n" + "=" * 60)
        print("训练LSTM数字孪生模型")
        print("=" * 60)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        train_dataset = DiabetesDataset(X_train, y_train)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=0,
            pin_memory=False
        )
        
        input_size = X_train.shape[2]
        output_size = y_train.shape[1]
        
        self.model = LSTMTwinModel(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            output_size=output_size
        ).to(device)
        
        print(f"模型结构: 输入{input_size} -> 隐藏64 -> 输出{output_size}")
        print(f"总参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        # 🔧 修复：移除verbose参数（低版本PyTorch不支持）
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        
        best_loss = float('inf')
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            # 训练
            self.model.train()
            train_losses = []
            
            batch_progress = SimpleProgress(len(train_loader), f"Epoch {epoch+1}/{epochs}")
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
                batch_progress.update(1)
            
            batch_progress.close()
            
            # 验证
            self.model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test).to(device)
                y_test_tensor = torch.FloatTensor(y_test).to(device)
                val_pred = self.model(X_test_tensor)
                val_loss = criterion(val_pred, y_test_tensor).item()
            
            avg_train_loss = np.mean(train_losses)
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(val_loss)
            
            # 更新学习率
            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(val_loss)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != old_lr:
                print(f"   学习率调整: {old_lr:.6f} -> {new_lr:.6f}")
            
            # 保存最佳模型
            if val_loss < best_loss:
                best_loss = val_loss
                self.save_model('best_model.pth')
                print(f"   💾 保存最佳模型 (val_loss: {val_loss:.4f})")
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Train: {avg_train_loss:.4f} | Val: {val_loss:.4f}")
        
        print(f"\n✅ 训练完成！最佳验证损失: {best_loss:.4f}")
        
        self.model = self.model.cpu()
        self.evaluate(X_test, y_test)
        
        return history
    
    def evaluate(self, X_test, y_test):
        """评估模型"""
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(torch.FloatTensor(X_test)).numpy()
        
        mae = np.mean(np.abs(predictions - y_test))
        within_range = np.mean(np.abs(predictions - y_test) < 0.5)
        
        print("\n" + "=" * 60)
        print("模型评估")
        print("=" * 60)
        print(f"MAE: {mae:.3f}% HbA1c")
        print(f"预测偏差<0.5%: {within_range:.1%}")
        
        return {'mae': mae, 'accuracy': within_range}
    
    def predict_future(self, patient_history):
        """预测未来血糖"""
        if self.model is None:
            raise ValueError("请先训练或加载模型")
        
        self.model.eval()
        history_scaled = self.scaler.transform(patient_history)
        history_tensor = torch.FloatTensor(history_scaled).unsqueeze(0)
        
        with torch.no_grad():
            prediction = self.model(history_tensor).numpy()[0]
        
        return prediction
    
    def simulate_intervention(self, patient_id, baseline_df, trajectory_df, 
                              intervention_plan):
        """模拟干预效果"""
        patient_traj = trajectory_df[trajectory_df['patient_id'] == str(patient_id)]
        
        if len(patient_traj) < self.seq_length:
            print(f"历史数据不足（{len(patient_traj)} < {self.seq_length}）")
            return None
        
        current_history = patient_traj.iloc[-self.seq_length:][self.feature_cols].values
        baseline_pred = self.predict_future(current_history)
        
        intervention_history = current_history.copy()
        idx_map = self.feature_indices
        
        if 'adherence' in idx_map:
            intervention_history[:, idx_map['adherence']] *= 1.2
        
        intervention_pred = self.predict_future(intervention_history)
        
        return {
            'patient_id': patient_id,
            'current_hba1c': current_history[-1, idx_map.get('hba1c', 0)],
            'baseline_future': baseline_pred.round(2),
            'intervention_future': intervention_pred.round(2),
            'improvement': (baseline_pred - intervention_pred).round(2)
        }
    
    def save_model(self, filename):
        """保存模型"""
        if self.model is None:
            return
        
        save_path = self.model_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler_mean': self.scaler.mean_ if hasattr(self.scaler, 'mean_') else None,
            'scaler_scale': self.scaler.scale_ if hasattr(self.scaler, 'scale_') else None,
            'scaler': self.scaler,
            'feature_cols': self.feature_cols,
            'feature_indices': self.feature_indices,
            'seq_length': self.seq_length
        }, save_path)
        
        print(f"💾 模型已保存: {save_path}")
    
    def load_model(self, filename):
        """加载模型"""
        load_path = self.model_dir / filename
        
        try:
            checkpoint = torch.load(load_path, map_location='cpu', weights_only=False)
        except TypeError:
            checkpoint = torch.load(load_path, map_location='cpu')
        
        self.feature_cols = checkpoint['feature_cols']
        self.feature_indices = checkpoint.get('feature_indices', 
                                           {name: idx for idx, name in enumerate(self.feature_cols)})
        self.seq_length = checkpoint['seq_length']
        
        if 'scaler_mean' in checkpoint and checkpoint['scaler_mean'] is not None:
            self.scaler.mean_ = checkpoint['scaler_mean']
            self.scaler.scale_ = checkpoint['scaler_scale']
            self.scaler.n_features_in_ = len(self.feature_cols)
        else:
            self.scaler = checkpoint.get('scaler', StandardScaler())
        
        self.model = LSTMTwinModel(
            input_size=len(self.feature_cols),
            hidden_size=64,
            num_layers=2,
            output_size=3
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✅ 模型已加载: {load_path}")


# 主程序
if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    charls_baseline = Path("data/processed/charls_baseline.csv")
    use_charls = charls_baseline.exists()
    
    if use_charls:
        print("检测到CHARLS真实数据")
        baseline_path = "data/processed/charls_baseline.csv"
        trajectory_path = "data/processed/charls_trajectory.csv"
    else:
        print("使用模拟数据")
        baseline_path = "data/processed/china_baseline.csv"
        trajectory_path = "data/processed/china_trajectory.csv"
    
    if not Path(baseline_path).exists():
        print(f"❌ 找不到数据文件: {baseline_path}")
        sys.exit(1)
    
    twin = DiabetesDigitalTwin(max_patients=5000)
    
    try:
        X_train, X_test, y_train, y_test, patient_ids = twin.prepare_data(
            baseline_path=baseline_path,
            trajectory_path=trajectory_path
        )
    except Exception as e:
        print(f"\n❌ 数据准备失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print("开始训练...")
    print(f"{'='*60}")
    
    history = twin.train(
        X_train, y_train, 
        X_test, y_test, 
        epochs=30,
        batch_size=128,
        lr=0.001
    )
    
    history_path = Path("output/models/training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n🎉 训练完成！")
    print(f"模型保存于: output/models/best_model.pth")