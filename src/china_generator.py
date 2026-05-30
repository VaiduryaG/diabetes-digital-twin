"""
中国2型糖尿病数字孪生数据生成器
基于2024年《中国2型糖尿病防治指南》
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime


class ChinaDiabetesSynthetic2024:
    """生成符合中国人群特征的2型糖尿病患者虚拟队列"""

    def __init__(self, n_patients=1000, seed=42, save_dir="data/processed"):
        np.random.seed(seed)
        self.n = n_patients
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.params = {
            'created_at': datetime.now().isoformat(),
            'n_patients': n_patients,
            'random_seed': seed,
            'source': '2024 China Diabetes Guideline',
        }

    def generate_baseline(self):
        """生成患者基线特征"""
        print(f"[1/3] 生成{self.n}例患者基线...")
        
        patients = []
        for i in range(self.n):
            age = int(np.clip(np.random.normal(63.5, 9.8), 45, 95))
            gender = 'M' if np.random.random() < 0.51 else 'F'
            rural = np.random.random() < 0.48
            
            bmi = round(np.random.lognormal(3.21, 0.14), 1)
            waist = int(np.random.normal(88 if gender == 'M' else 85, 6))
            central_obesity = (gender == 'M' and waist >= 90) or (gender == 'F' and waist >= 85)
            
            duration = int(np.clip(np.random.exponential(7.5), 0, 25))
            hba1c = round(np.random.gamma(22, 0.36) + 5.2, 1)
            
            nephro_risk = 1 / (1 + np.exp(-(duration * 0.15 + hba1c * 0.3 - 5)))
            retino_risk = 1 / (1 + np.exp(-(duration * 0.12 + hba1c * 0.25 - 4.5)))
            
            patient = {
                'patient_id': f'CN2024_{i:05d}',
                'age': age,
                'gender': gender,
                'rural': int(rural),
                'region': self._assign_region(rural),
                'bmi': bmi,
                'waist_cm': waist,
                'central_obesity': int(central_obesity),
                'diabetes_duration_years': duration,
                'hba1c_baseline': hba1c,
                'has_nephropathy': int(np.random.binomial(1, nephro_risk)),
                'has_retinopathy': int(np.random.binomial(1, retino_risk)),
            }
            patients.append(patient)
            
            if (i + 1) % 200 == 0:
                print(f"   已生成 {i + 1}/{self.n}")
        
        return pd.DataFrame(patients)

    def _assign_region(self, rural):
        """分配地区"""
        if rural:
            return np.random.choice(['西部农村','中部农村','东部农村'], p=[0.4,0.35,0.25])
        else:
            return np.random.choice(['西部城市','中部城市','东部城市'], p=[0.25,0.35,0.4])

    def assign_treatment(self, patient):
        """分配治疗方案"""
        hba1c = patient['hba1c_baseline']
        rural = patient['rural']
        
        treatment = {
            'metformin': True,
            'metformin_dose': np.random.choice([500, 1000, 1500, 2000]),
        }
        
        if hba1c > 9.0 or patient['age'] < 60:
            if np.random.random() < 0.6:
                treatment['sglt2i'] = True
            else:
                treatment['glp1'] = True
        
        if patient['diabetes_duration_years'] > 10 or hba1c > 10:
            treatment['insulin'] = True
            treatment['insulin_dose'] = np.random.choice([20, 30, 40])
        
        treatment['tcm'] = np.random.random() < (0.40 if rural else 0.25)
        
        return treatment

    def generate_trajectory(self, patient, treatment, months=24):
        """生成随访轨迹"""
        trajectory = []
        current_hba1c = patient['hba1c_baseline']
        target_hba1c = 7.0 if patient['age'] < 65 else 8.0
        adherence = 0.70 if patient['rural'] else 0.82
        
        for month in range(months):
            drug_effect = 0
            if treatment.get('metformin'):
                drug_effect += 1.0 * (treatment['metformin_dose'] / 1500) * adherence
            if treatment.get('sglt2i'):
                drug_effect += 0.8 * adherence
            if treatment.get('glp1'):
                drug_effect += 1.2 * adherence
                patient['bmi'] = max(18, patient['bmi'] - 0.3 * adherence)
            if treatment.get('insulin'):
                drug_effect += 1.5 * adherence
            if treatment.get('tcm'):
                drug_effect += 0.25 * adherence
            
            lifestyle_effect = 0.2 * adherence * np.random.beta(2.5, 2)
            lifestyle_effect += 0.15 * adherence * np.random.beta(2, 2.5)
            
            hba1c_change = -drug_effect * 0.08 - lifestyle_effect * 0.1
            hba1c_change += np.random.normal(0, 0.15) + 0.03
            
            current_hba1c = np.clip(current_hba1c + hba1c_change, 5.5, 13.0)
            
            record = {
                'patient_id': patient['patient_id'],
                'month': month,
                'year': 2024 + month // 12,
                'hba1c': round(current_hba1c, 1),
                'target_hba1c': target_hba1c,
                'controlled': int(current_hba1c < target_hba1c),
                'adherence': round(adherence, 2),
            }
            trajectory.append(record)
            adherence *= np.random.uniform(0.96, 1.0)
        
        return pd.DataFrame(trajectory)

    def generate_full_dataset(self):
        """生成完整数据集"""
        print("=" * 60)
        print("中国2型糖尿病数字孪生数据生成器")
        print("=" * 60)
        
        baseline = self.generate_baseline()
        
        print("\n[2/3] 分配治疗方案...")
        treatments = [self.assign_treatment(p.to_dict()) for _, p in baseline.iterrows()]
        
        print("[3/3] 生成24个月随访轨迹...")
        trajectories = []
        for i, (_, p) in enumerate(baseline.iterrows()):
            traj = self.generate_trajectory(p.to_dict(), treatments[i])
            trajectories.append(traj)
            if (i + 1) % 200 == 0:
                print(f"   已处理 {i + 1}/{self.n}")
        
        longitudinal = pd.concat(trajectories, ignore_index=True)
        
        self._save_and_summarize(baseline, longitudinal)
        return baseline, longitudinal

    def _save_and_summarize(self, baseline, longitudinal):
        """保存并打印摘要"""
        baseline.to_csv(self.save_dir / "china_baseline.csv", index=False)
        longitudinal.to_csv(self.save_dir / "china_trajectory.csv", index=False)
        
        with open(self.save_dir / "params.json", 'w') as f:
            json.dump(self.params, f, indent=2)
        
        print("\n" + "=" * 60)
        print("数据摘要")
        print("=" * 60)
        print(f"患者: {len(baseline)} | 记录: {len(longitudinal)}")
        print(f"年龄: {baseline['age'].mean():.1f}±{baseline['age'].std():.1f}")
        print(f"农村: {baseline['rural'].mean():.1%}")
        print(f"基线HbA1c: {baseline['hba1c_baseline'].mean():.1f}%")
        
        final = longitudinal[longitudinal['month'] == 23]
        print(f"\n24个月控制率: {final['controlled'].mean():.1%}")
        print("=" * 60)
        print("✅ 完成！文件保存在 data/processed/")


if __name__ == "__main__":
    generator = ChinaDiabetesSynthetic2024(n_patients=1000, seed=42)
    baseline_df, trajectory_df = generator.generate_full_dataset()