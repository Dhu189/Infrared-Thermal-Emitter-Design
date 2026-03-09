import os
import json
import random
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import optuna

# ================== 配置 ==================
MAX_LEN = 20
MAX_EFFECTIVE_LEN = 10
MAX_MATERIAL_ID = 9
PAD_CODE = MAX_MATERIAL_ID + 1
NUM_MATERIALS = PAD_CODE + 1

MODEL_PATH = "final_model_full.pth"
PARAMS_PATH = "best_cv_params.json"
SAVE_DIR = "bo_results"
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(PARAMS_PATH, "r") as f:
    best_params = json.load(f)

# ================== 模型定义 ==================
class MLP_with_thickness(nn.Module):
    def __init__(self, num_layers, num_materials, emb_dim, hidden1, hidden2, dropout1, dropout2, pad_code):
        super().__init__()
        self.embedding = nn.Embedding(num_materials, emb_dim, padding_idx=pad_code)
        self.fc_thick = nn.Linear(num_layers, num_layers * emb_dim)
        self.fc_layers = nn.Sequential(
            nn.Linear(num_layers * emb_dim * 2, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(hidden2, 4)
        )

    def forward(self, x_material, x_thickness):
        emb = self.embedding(x_material).view(x_material.size(0), -1)
        thick_feat = self.fc_thick(x_thickness)
        return self.fc_layers(torch.cat([emb, thick_feat], dim=1))

# ================== 模型加载 ==================
_model_cache = None
def load_model() -> nn.Module:
    global _model_cache
    if _model_cache is None:
        model = MLP_with_thickness(
            MAX_LEN, NUM_MATERIALS,
            best_params['emb_dim'], best_params['hidden1'], best_params['hidden2'],
            best_params['dropout1'], best_params['dropout2'], PAD_CODE
        ).to(DEVICE)
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        model.eval()
        _model_cache = model
    return _model_cache

# ================== 推理函数 ==================
def predict(materials: np.ndarray, thickness_nm: np.ndarray) -> np.ndarray:
    model = load_model()
    thickness_um = thickness_nm / 1000.0
    with torch.no_grad():
        mat_tensor = torch.LongTensor(materials).unsqueeze(0).to(DEVICE)
        thick_tensor = torch.FloatTensor(thickness_um).unsqueeze(0).to(DEVICE)
        preds = model(mat_tensor, thick_tensor).cpu().numpy().flatten()
    return preds

# ================== 目标函数 ==================
def build_objective(w: Tuple[float, float, float, float]):
    w1, w2, w3, w4 = w
    def objective(trial: optuna.Trial):
        effective_len = trial.suggest_int("effective_len", 3, MAX_EFFECTIVE_LEN)
        mats = [trial.suggest_int(f"mat_{i}", 0, MAX_MATERIAL_ID) for i in range(effective_len)]
        mats += [PAD_CODE] * (MAX_LEN - effective_len)
        thick = [trial.suggest_int(f"thick_{i}", 10, 10000) for i in range(effective_len)]
        thick += [0] * (MAX_LEN - effective_len)
        thick_np = np.array(thick, dtype=np.float32)
        mats_np = np.array(mats, dtype=np.int64)

        preds = np.clip(predict(mats_np, thick_np), 0, 1)

        unique_mats = len(set(mats[:effective_len]))
        penalty = 0 if 2 <= unique_mats <= 3 else 10 * abs(unique_mats - 2.5)
        for i in range(effective_len - 1):
            if mats[i] == mats[i + 1]:
                penalty += 20

        return w1*preds[0] + w2*preds[2] - w3*preds[1] - w4*preds[3] + penalty
    return objective

# ================== 单次 BO ==================
def run_bo(run_idx: int, n_trials: int, w: Tuple[float, float, float, float]):
    sampler = optuna.samplers.TPESampler(seed=random.randint(0, 2**32-1))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(build_objective(w), n_trials=n_trials, show_progress_bar=True)
    trial = study.best_trial
    effective_len = trial.params["effective_len"]
    best_mats = [trial.params.get(f"mat_{i}", PAD_CODE) for i in range(effective_len)]
    best_thick = [trial.params.get(f"thick_{i}", 10) for i in range(effective_len)]
    best_mats += [PAD_CODE]*(MAX_LEN - effective_len)
    best_thick += [0]*(MAX_LEN - effective_len)
    preds = np.clip(predict(np.array(best_mats), np.array(best_thick)), 0, 1)
    return {"run": run_idx, "score": trial.value, "preds": preds.tolist(),
            "materials": best_mats, "thickness": best_thick}

# ================== 主入口 ==================
def main(weight_list: List[Tuple[float,float,float,float]] = [(0.8,0.8,0.3,0.3)], total_runs: int = 1):
    results = []
    for w in weight_list:
        for run_idx in range(total_runs):
            res = run_bo(run_idx, n_trials=20000, w=w)
            results.append(res)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(results).to_excel(os.path.join(SAVE_DIR, f"bo_results_{timestamp}.xlsx"), index=False)
    with open(os.path.join(SAVE_DIR, f"bo_results_{timestamp}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"✅ 保存 BO 结果至 {SAVE_DIR}")

if __name__ == "__main__":
    weight_settings = [(0.8,0.8,0.3,0.3), (1.0,1.0,0.2,0.2)]
    main(weight_settings, total_runs=1)