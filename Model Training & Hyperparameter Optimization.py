import os, json, pandas as pd, numpy as np, torch, optuna
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# 数据加载
df = pd.read_excel("data/structures_dataset.xlsx")
MAX_LEN = df["material_codes"].apply(lambda x: len(str(x).split(','))).max()
MAX_MATERIAL_ID = max(int(code) for x in df["material_codes"].dropna() for code in str(x).split(','))
PAD_CODE = MAX_MATERIAL_ID + 1
NUM_MATERIALS = PAD_CODE + 1


def process_codes(code_str):
    codes = list(map(int, str(code_str).split(',')))
    return codes + [PAD_CODE] * (MAX_LEN - len(codes)) if len(codes) < MAX_LEN else codes[:MAX_LEN]


def process_thickness(thick_str):
    try:
        thick_nm = json.loads(thick_str) if isinstance(thick_str, str) else thick_str
    except:
        thick_nm = []
    thick_norm = [(t / 1000.0 - 0.01) / (10.0 - 0.01) for t in thick_nm]
    return thick_norm + [0.0] * (MAX_LEN - len(thick_norm)) if len(thick_norm) < MAX_LEN else thick_norm[:MAX_LEN]


X_material = np.array(df["material_codes"].apply(process_codes).tolist(), dtype=int)
X_thickness = np.array(df["thickness_nm"].apply(process_thickness).tolist(), dtype=np.float32)
Y = df[["avg_R_3_5", "avg_R_5_8", "avg_R_8_14", "avg_R_14_25"]].values.astype(np.float32)
X_material_tensor, X_thickness_tensor, Y_tensor = torch.LongTensor(X_material), torch.FloatTensor(
    X_thickness), torch.from_numpy(Y)


# 模型
class MLP(nn.Module):
    def __init__(self, num_layers, num_materials, emb_dim, hidden1, hidden2, dropout1, dropout2, pad_code):
        super().__init__()
        self.embedding = nn.Embedding(num_materials, emb_dim, padding_idx=pad_code)
        self.fc_thick = nn.Linear(num_layers, num_layers * emb_dim)
        self.fc = nn.Sequential(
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
        return self.fc(torch.cat([emb, thick_feat], dim=1))


# Optuna超参数优化
def objective(trial):
    hidden1 = trial.suggest_int("hidden1", 128, 512)
    hidden2 = trial.suggest_int("hidden2", 64, hidden1)
    dropout1 = trial.suggest_float("dropout1", 0.05, 0.4)
    dropout2 = trial.suggest_float("dropout2", 0.05, 0.4)
    emb_dim = trial.suggest_int("emb_dim", 4, 32)
    lr = trial.suggest_float("lr", 1e-5, 3e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True)

    subset_size = min(10000, len(X_material_tensor))
    idx = np.random.choice(len(X_material_tensor), subset_size, replace=False)
    X_mat_sub, X_thick_sub, Y_sub = X_material_tensor[idx], X_thickness_tensor[idx], Y_tensor[idx]

    kfold = KFold(n_splits=4, shuffle=True, random_state=42)
    losses = []
    for tr_idx, val_idx in kfold.split(X_mat_sub):
        model = MLP(MAX_LEN, NUM_MATERIALS, emb_dim, hidden1, hidden2, dropout1, dropout2, PAD_CODE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        criterion = nn.MSELoss()
        train_loader = DataLoader(TensorDataset(X_mat_sub[tr_idx], X_thick_sub[tr_idx], Y_sub[tr_idx]), batch_size=256,
                                  shuffle=True)
        val_loader = DataLoader(TensorDataset(X_mat_sub[val_idx], X_thick_sub[val_idx], Y_sub[val_idx]), batch_size=256)
        for _ in range(12):
            model.train()
            for xb_mat, xb_thick, yb in train_loader:
                opt.zero_grad()
                loss = criterion(model(xb_mat, xb_thick), yb)
                loss.backward()
                opt.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for xb_mat, xb_thick, _ in val_loader:
                preds.append(model(xb_mat, xb_thick).numpy())
        preds = np.vstack(preds)
        Y_val = Y_sub[val_idx].numpy()
        losses.append(mean_squared_error(Y_val, preds))
    return np.mean(losses)


study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50, n_jobs=4)
best_params = study.best_trial.params
with open(os.path.join("results/ANN_BO", "best_params.json"), "w") as f:
    json.dump(best_params, f)

# 最终模型训练
model = MLP(MAX_LEN, NUM_MATERIALS, best_params['emb_dim'], best_params['hidden1'],
            best_params['hidden2'], best_params['dropout1'], best_params['dropout2'], PAD_CODE)
optimizer = torch.optim.AdamW(model.parameters(), lr=best_params['lr'], weight_decay=best_params['weight_decay'])
criterion = nn.MSELoss()
full_loader = DataLoader(TensorDataset(X_material_tensor, X_thickness_tensor, Y_tensor), batch_size=128, shuffle=True)
for _ in range(50):
    model.train()
    for xb_mat, xb_thick, yb in full_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb_mat, xb_thick), yb)
        loss.backward()
        optimizer.step()

torch.save({"model_state_dict": model.state_dict(), "params": best_params, "pad_code": PAD_CODE},
           os.path.join("results/ANN_BO", "final_model.pth"))
print("✅")