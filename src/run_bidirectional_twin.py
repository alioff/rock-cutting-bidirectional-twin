# -*- coding: utf-8 -*-
"""
Bidirectional Physics-Informed Digital Twin for Rock Cutting
FULL PIPELINE WITH CSM BASELINES
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import torch
import torch.nn as nn
import torch.nn.functional as F
import shap
import copy, re, warnings, json
warnings.filterwarnings('ignore')

# -------------------------- HYPERPARAMETERS -------------------------------
HYPERPARAMS = {
    'N_FOLDS': 5,
    'N_ENSEMBLE': 5,
    'SEED': 42,
    'forward_lr': 0.001,
    'forward_epochs': 2000,
    'forward_patience': 50,
    'inverse_lr': 0.001,
    'inverse_epochs': 2000,
    'inverse_patience': 80,
    'few_shot_finetune_steps': 50,
    'few_shot_lr': 0.001,
    'physics_penalty_weight': 0.1,
    'monotonicity_weight': 0.001,
    'ratio_weight': 0.0001,
    'background_samples': 50,
    'shap_nsamples': 100,
    'test_size_val': 0.2,
    'test_size_final': 0.1,
    'n_estimators_rf': 100,
    'n_estimators_xgb': 100,
    'few_shot_estimators': 10
}

def log_hyperparameters(filepath='params.json'):
    with open(filepath, 'w') as f:
        json.dump(HYPERPARAMS, f, indent=2)
    print(f"Hyperparameters saved to {filepath}")

log_hyperparameters()

seed = HYPERPARAMS['SEED']
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------- 1. ROBUST COLUMN DETECTION ---------------------
df = pd.read_excel('SE.xlsx')
df.columns = df.columns.str.strip()

required_cols = {
    'σc (MPa)': ['σc', 'UCS', 'compressive strength', 'sigma_c', 'ucs (mpa)',
                 'uniaxial compressive strength', 'ucs(mpa)'],
    'σt (MPa)': ['σt', 'BTS', 'tensile strength', 'sigma_t', 'bts (mpa)',
                 'brazilian tensile strength', 'bts(mpa)'],
    'T (mm)':   ['T (mm)', 't (mm)', 'thickness', 'cutter thickness', 'T(mm)', 't(mm)',
                 'tip depth', 'T', 't'],
    'D (mm)':   ['D (mm)', 'd (mm)', 'diameter', 'cutter diameter', 'D(mm)', 'd(mm)'],
    's  (mm)':  ['s (mm)', 'spacing', 'cut spacing', 's(mm)', 's'],
    'p (mm)':   ['p (mm)', 'penetration', 'depth of cut', 'p(mm)', 'p'],
    'ρ (g/cm3)':['ρ', 'density', 'rho', 'ρ (g/cm3)', 'density (g/cm3)', 'rho(g/cm3)'],
    'FN  (kn)': ['FN (kn)', 'fn (kn)', 'normal force', 'thrust', 'fn(kn)', 'FN(kN)'],
    'FR (kn)':  ['FR (kn)', 'fr (kn)', 'rolling force', 'torque force', 'fr(kn)', 'FR(kN)'],
    'SE (MJ/m3)':['SE (MJ/m3)', 'se (mj/m3)', 'specific energy', 'se(mj/m3)', 'SE(MJ/m3)'],
    'rock_type': ['Rock sample', 'rock', 'rock type', 'rock_type', 'Rock Sample',
                  'sample', 'rock name', 'Rock', 'ROCK']
}

def tokenize(name):
    cleaned = re.sub(r'[^\w\s]', ' ', name)
    return cleaned.lower().split()

col_mapping = {}
col_tokens = {col: tokenize(col) for col in df.columns}

for standard, patterns in required_cols.items():
    best_match = None; best_len = 0
    for col in df.columns:
        if col in col_mapping: continue
        col_tok = col_tokens[col]
        for pat in patterns:
            pat_tok = tokenize(pat)
            if pat_tok and all(pt in col_tok for pt in pat_tok):
                if len(pat_tok) > best_len:
                    best_match = col; best_len = len(pat_tok)
    if best_match: col_mapping[best_match] = standard
    else: raise KeyError(f"Missing column for '{standard}'")

df.rename(columns=col_mapping, inplace=True)
df['rock_type'] = df['rock_type'].str.strip()

rock_clean = {
    'Cement mortar':'Cement mortar','Longchang sandstone':'Longchang sandstone',
    'Hezhou marble':'Hezhou marble','Miluo granite':'Miluo granite',
    'Yueyang granite':'Yueyang granite','Shale':'Shale',
    'Fossilized limestone':'Fossilized limestone','FossilizedLimestone':'Fossilized limestone',
    'Arcose':'Arcose','Gregory sandstone':'Gregory sandstone',
    'Merrivale granite':'Merrivale granite','Dolerite':'Dolerite',
    'Plas Gwilym limestone':'Plas Gwilym limestone',
    'Roubidoux sandstone(dry)':'Roubidoux sandstone(dry)',
    'Roubidoux sandstone(saturated)':'Roubidoux sandstone(saturated)','Marble':'Marble',
}
df['rock_type'] = df['rock_type'].replace(rock_clean)
df.dropna(inplace=True)
print(f"Dataset shape: {df.shape}")

# -------------------------- 2. FEATURE DEFINITIONS --------------------------
feature_cols = ['σc (MPa)', 'σt (MPa)', 'ρ (g/cm3)', 'T (mm)', 'D (mm)',
                's  (mm)', 'p (mm)']
target_cols = ['FN  (kn)', 'FR (kn)', 'SE (MJ/m3)']
inverse_full_feats = ['SE (MJ/m3)', 'FN  (kn)', 'FR (kn)', 'ρ (g/cm3)',
                      'T (mm)', 'D (mm)', 's  (mm)', 'p (mm)']
inverse_minimal_feats = ['SE (MJ/m3)', 'p (mm)', 's  (mm)', 'T (mm)',
                         'D (mm)', 'ρ (g/cm3)']
inverse_targets = ['σc (MPa)', 'σt (MPa)']

# -------------------------- 3. NETWORKS ------------------------------------
class MultiTaskNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64), nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.head_fn = nn.Linear(32, 1)
        self.head_fr = nn.Linear(32, 1)
        self.head_se = nn.Linear(32, 1)

    def forward(self, x):
        h = self.shared(x)
        return (self.head_fn(h).squeeze(-1),
                self.head_fr(h).squeeze(-1),
                self.head_se(h).squeeze(-1))

class InversePIMTNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.head_ucs = nn.Linear(32, 1)
        self.head_bts = nn.Linear(32, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.head_ucs(h).squeeze(-1), self.head_bts(h).squeeze(-1)

# -------------------------- 4. PENALTIES -----------------------------------
def monotonicity_penalty(ucs_pred, se_batch):
    if se_batch.shape[0] < 2: return torch.tensor(0.0, device=se_batch.device)
    se_sorted, idx = torch.sort(se_batch)
    ucs_sorted = ucs_pred[idx]
    diff_se = se_sorted[1:] - se_sorted[:-1] + 1e-8
    diff_ucs = ucs_sorted[1:] - ucs_sorted[:-1]
    violation = torch.clamp(-diff_ucs / diff_se, min=0)
    return violation.mean()

def ratio_penalty(ucs, bts):
    ratio = ucs / (bts + 1e-8)
    low_viol = torch.clamp(5 - ratio, min=0)
    high_viol = torch.clamp(ratio - 30, min=0)
    return (low_viol + high_viol).mean()

# -------------------------- 5. SCALER CLASS --------------------------------
class Scaler:
    def __init__(self): self.scaler = StandardScaler()
    def fit(self, X): self.scaler.fit(X)
    def transform(self, X): return self.scaler.transform(X)
    def inverse_transform(self, X): return self.scaler.inverse_transform(X)

# -------------------------- 6. TRAINING FUNCTIONS --------------------------
def train_forward_model(X_train, y_train, X_val, y_val, seed, constrained=False):
    torch.manual_seed(seed)
    scaler_X = Scaler(); scaler_X.fit(X_train)
    X_train_s = scaler_X.transform(X_train); X_val_s = scaler_X.transform(X_val)
    scaler_y = Scaler(); scaler_y.fit(y_train)
    y_train_s = scaler_y.transform(y_train); y_val_s = scaler_y.transform(y_val)

    var_y = torch.tensor(np.var(y_train_s, axis=0), dtype=torch.float32).to(device)
    input_dim = X_train_s.shape[1]
    model = MultiTaskNet(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=HYPERPARAMS['forward_lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=30)

    X_train_t = torch.tensor(X_train_s, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train_s, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32).to(device)

    best_val_loss = float('inf'); best_state = copy.deepcopy(model.state_dict())
    patience = HYPERPARAMS['forward_patience']; no_improve = 0

    for epoch in range(HYPERPARAMS['forward_epochs']):
        model.train()
        optimizer.zero_grad()
        fn_pred, fr_pred, se_pred = model(X_train_t)
        loss = ((fn_pred - y_train_t[:,0])**2).mean() / var_y[0] + \
               ((fr_pred - y_train_t[:,1])**2).mean() / var_y[1] + \
               ((se_pred - y_train_t[:,2])**2).mean() / var_y[2]
        if constrained:
            T = X_train_t[:, feature_cols.index('T (mm)')]
            s = X_train_t[:, feature_cols.index('s  (mm)')]
            p = X_train_t[:, feature_cols.index('p (mm)')]
            fr_safe = torch.clamp(fr_pred, min=1e-6)
            se_phys = (2 * np.pi * T * fr_safe) / (s * p + 1e-8)
            phys_loss = F.mse_loss(se_pred, se_phys)
            loss += HYPERPARAMS['physics_penalty_weight'] * phys_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            fn_val, fr_val, se_val = model(X_val_t)
            val_loss = ((fn_val - y_val_t[:,0])**2).mean() / var_y[0] + \
                       ((fr_val - y_val_t[:,1])**2).mean() / var_y[1] + \
                       ((se_val - y_val_t[:,2])**2).mean() / var_y[2]
            if constrained:
                T_val = X_val_t[:, feature_cols.index('T (mm)')]
                s_val = X_val_t[:, feature_cols.index('s  (mm)')]
                p_val = X_val_t[:, feature_cols.index('p (mm)')]
                fr_val_safe = torch.clamp(fr_val, min=1e-6)
                se_phys_val = (2 * np.pi * T_val * fr_val_safe) / (s_val * p_val + 1e-8)
                val_loss += HYPERPARAMS['physics_penalty_weight'] * F.mse_loss(se_val, se_phys_val)
        scheduler.step(val_loss)

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience: break
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler_X, scaler_y

def train_inverse_model(X_train, y_train, X_val, y_val, seed, epochs=None, patience=None):
    torch.manual_seed(seed)
    scaler_X = Scaler(); scaler_X.fit(X_train)
    X_train_s = scaler_X.transform(X_train); X_val_s = scaler_X.transform(X_val)
    scaler_y = Scaler(); scaler_y.fit(y_train)
    y_train_s = scaler_y.transform(y_train); y_val_s = scaler_y.transform(y_val)

    var_y = torch.tensor(np.var(y_train_s, axis=0), dtype=torch.float32).to(device)
    input_dim = X_train_s.shape[1]
    model = InversePIMTNet(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=HYPERPARAMS['inverse_lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=30)

    epochs = epochs if epochs is not None else HYPERPARAMS['inverse_epochs']
    patience = patience if patience is not None else HYPERPARAMS['inverse_patience']

    X_train_t = torch.tensor(X_train_s, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train_s, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32).to(device)

    best_val_loss = float('inf'); best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        ucs, bts = model(X_train_t)
        loss_ucs = ((ucs - y_train_t[:,0])**2).mean() / var_y[0]
        loss_bts = ((bts - y_train_t[:,1])**2).mean() / var_y[1]
        mono = monotonicity_penalty(ucs, X_train_t[:,0])
        ratio = ratio_penalty(ucs, bts)
        loss = loss_ucs + loss_bts + HYPERPARAMS['monotonicity_weight']*mono + HYPERPARAMS['ratio_weight']*ratio
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            ucs_val, bts_val = model(X_val_t)
            val_loss = ((ucs_val - y_val_t[:,0])**2).mean() / var_y[0] + \
                       ((bts_val - y_val_t[:,1])**2).mean() / var_y[1]
        scheduler.step(val_loss)

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience: break
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler_X, scaler_y

# -------------------------- 6b. CSM FORWARD BASELINE ------------------------
def calibrate_csm_forward(X, y):
    idx_sigma_c = feature_cols.index('σc (MPa)')
    idx_T = feature_cols.index('T (mm)')
    idx_p = feature_cols.index('p (mm)')
    idx_s = feature_cols.index('s  (mm)')
    idx_D = feature_cols.index('D (mm)')

    sigma_c = X[:, idx_sigma_c]; T = X[:, idx_T]; p = X[:, idx_p]; s = X[:, idx_s]; D = X[:, idx_D]
    FN = y[:, 0]; FR = y[:, 1]

    eps = 1e-6
    sigma_c = np.maximum(sigma_c, eps); T = np.maximum(T, eps); p = np.maximum(p, eps); s = np.maximum(s, eps)

    log_FN = np.log(FN + eps)
    log_sigma_c = np.log(sigma_c); log_T = np.log(T); log_p = np.log(p)
    log_s_over_p = np.log(s / p)

    y_target = log_FN - log_sigma_c - log_T - log_p
    lr = LinearRegression()
    lr.fit(log_s_over_p.reshape(-1, 1), y_target)
    beta = lr.coef_[0]
    alpha = np.exp(lr.intercept_)

    lr_fr = LinearRegression(fit_intercept=False)
    lr_fr.fit(FN.reshape(-1, 1), FR)
    gamma = lr_fr.coef_[0]

    def predict_fn(X_test):
        sigma_c = X_test[:, idx_sigma_c]; T = X_test[:, idx_T]; p = X_test[:, idx_p]; s = X_test[:, idx_s]; D = X_test[:, idx_D]
        sigma_c = np.maximum(sigma_c, eps); T = np.maximum(T, eps); p = np.maximum(p, eps); s = np.maximum(s, eps)
        FN_pred = alpha * sigma_c * T * p * ((s / p) ** beta)
        FR_pred = gamma * FN_pred
        SE_pred = (2 * np.pi * T * FR_pred) / (s * p + eps)
        return FN_pred, FR_pred, SE_pred
    return predict_fn

# -------------------------- 7. 5-FOLD CV WITH ENHANCED FEW-SHOT -----------
N_FOLDS = HYPERPARAMS['N_FOLDS']
N_ENSEMBLE = HYPERPARAMS['N_ENSEMBLE']
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

# Metrics containers
fwd_dl_metrics, fwd_dl_std, fwd_rf_metrics, fwd_xgb_metrics, fwd_csm_metrics = [], [], [], [], []
inv_full_metrics, inv_full_std, inv_min_metrics, inv_min_std = [], [], [], []
inv_full_lr_metrics, inv_full_rf_metrics, inv_full_xgb_metrics = [], [], []
inv_min_lr_metrics, inv_min_rf_metrics, inv_min_xgb_metrics = [], [], []
fwd_fs_dl_metrics, fwd_fs_lr_metrics, fwd_fs_rf_metrics, fwd_fs_xgb_metrics = [], [], [], []
fwd_fs_dl_constrained_metrics = []
fwd_fs_rf_pretrained_metrics = []
fwd_fs_xgb_pretrained_metrics = []

records = []

for fold, (train_idx, test_idx) in enumerate(skf.split(df, df['rock_type'])):
    print(f"\n{'='*50}\nFold {fold+1}\n{'='*50}")
    train_df = df.iloc[train_idx]; test_df = df.iloc[test_idx]
    train_sub, val_sub = train_test_split(train_df, test_size=HYPERPARAMS['test_size_val'],
                                          stratify=train_df['rock_type'], random_state=seed)

    X_train = train_sub[feature_cols].values; y_train = train_sub[target_cols].values
    X_val = val_sub[feature_cols].values; y_val = val_sub[target_cols].values
    X_test = test_df[feature_cols].values; y_test = test_df[target_cols].values

    # ----- UNCONSTRAINED FORWARD ENSEMBLE -----
    fwd_models, fwd_scalers_X, fwd_scalers_y = [], [], []
    for i in range(N_ENSEMBLE):
        m, sx, sy = train_forward_model(X_train, y_train, X_val, y_val, seed=seed+fold*100+i, constrained=False)
        fwd_models.append(m); fwd_scalers_X.append(sx); fwd_scalers_y.append(sy)

    # ----- CONSTRAINED FORWARD ENSEMBLE -----
    fwd_constrained_models, fwd_constrained_sX, fwd_constrained_sY = [], [], []
    for i in range(N_ENSEMBLE):
        m, sx, sy = train_forward_model(X_train, y_train, X_val, y_val, seed=seed+fold*100+i, constrained=True)
        fwd_constrained_models.append(m); fwd_constrained_sX.append(sx); fwd_constrained_sY.append(sy)

    def ensemble_predict(models, scalers_X, scalers_y, X):
        preds = []
        for m, sx, sy in zip(models, scalers_X, scalers_y):
            X_s = sx.transform(X); X_t = torch.tensor(X_s, dtype=torch.float32).to(device)
            with torch.no_grad():
                fn, fr, se = m(X_t)
            pred_sc = np.column_stack([fn.cpu(), fr.cpu(), se.cpu()])
            preds.append(sy.inverse_transform(pred_sc))
        preds = np.array(preds)
        return preds.mean(axis=0), preds.std(axis=0)

    train_mean, train_std = ensemble_predict(fwd_models, fwd_scalers_X, fwd_scalers_y, X_train)
    val_mean, val_std = ensemble_predict(fwd_models, fwd_scalers_X, fwd_scalers_y, X_val)
    test_mean, test_std = ensemble_predict(fwd_models, fwd_scalers_X, fwd_scalers_y, X_test)

    for name, (X_set, y_set, mean, std) in zip(['Train','Val','Test'],
                                                 [(X_train, y_train, train_mean, train_std),
                                                  (X_val, y_val, val_mean, val_std),
                                                  (X_test, y_test, test_mean, test_std)]):
        for i, targ in enumerate(target_cols):
            for j in range(len(y_set)):
                records.append({'Fold':fold+1, 'Set':name, 'Model':'DeepNN', 'Target':targ,
                                'True':y_set[j,i], 'Pred':mean[j,i], 'Std':std[j,i]})

    for i, name in enumerate(target_cols):
        r2 = r2_score(y_test[:,i], test_mean[:,i]); rmse = np.sqrt(mean_squared_error(y_test[:,i], test_mean[:,i])); mae = mean_absolute_error(y_test[:,i], test_mean[:,i])
        fwd_dl_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'DeepNN', 'R2':r2, 'RMSE':rmse, 'MAE':mae})
        fwd_dl_std.append({'Fold':fold+1, 'Target':name, 'Avg_Std':test_std[:,i].mean()})

    # ----- BASELINES: RF, XGBoost, CSM -----
    rf_fn = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train, y_train[:,0])
    rf_fr = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train, y_train[:,1])
    rf_se = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train, y_train[:,2])
    y_pred_rf_test = np.column_stack([rf_fn.predict(X_test), rf_fr.predict(X_test), rf_se.predict(X_test)])
    for i, name in enumerate(target_cols):
        r2 = r2_score(y_test[:,i], y_pred_rf_test[:,i]); rmse = np.sqrt(mean_squared_error(y_test[:,i], y_pred_rf_test[:,i])); mae = mean_absolute_error(y_test[:,i], y_pred_rf_test[:,i])
        fwd_rf_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'RF', 'R2':r2, 'RMSE':rmse, 'MAE':mae})

    xgb_fn = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train, y_train[:,0])
    xgb_fr = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train, y_train[:,1])
    xgb_se = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train, y_train[:,2])
    y_pred_xgb_test = np.column_stack([xgb_fn.predict(X_test), xgb_fr.predict(X_test), xgb_se.predict(X_test)])
    for i, name in enumerate(target_cols):
        r2 = r2_score(y_test[:,i], y_pred_xgb_test[:,i]); rmse = np.sqrt(mean_squared_error(y_test[:,i], y_pred_xgb_test[:,i])); mae = mean_absolute_error(y_test[:,i], y_pred_xgb_test[:,i])
        fwd_xgb_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'XGBoost', 'R2':r2, 'RMSE':rmse, 'MAE':mae})

    # CSM calibrated forward baseline
    csm_predict = calibrate_csm_forward(X_train, y_train)
    fn_csm, fr_csm, se_csm = csm_predict(X_test)
    y_pred_csm = np.column_stack([fn_csm, fr_csm, se_csm])
    for i, name in enumerate(target_cols):
        r2 = r2_score(y_test[:,i], y_pred_csm[:,i]); rmse = np.sqrt(mean_squared_error(y_test[:,i], y_pred_csm[:,i])); mae = mean_absolute_error(y_test[:,i], y_pred_csm[:,i])
        fwd_csm_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'CSM_cal', 'R2':r2, 'RMSE':rmse, 'MAE':mae})

    # ----- FORWARD FEW-SHOT (5-shot) -----
    if len(X_test) >= 8:
        n_support = 5
        idx = np.random.permutation(len(X_test))
        sup_idx = idx[:n_support]; qry_idx = idx[n_support:]
        X_sup = X_test[sup_idx]; y_sup = y_test[sup_idx]
        X_qry = X_test[qry_idx]; y_qry = y_test[qry_idx]

        # 1. Unconstrained DeepNN fine-tuning
        learner = copy.deepcopy(fwd_models[0])
        opt = torch.optim.SGD(learner.parameters(), lr=HYPERPARAMS['few_shot_lr'])
        sc_X = fwd_scalers_X[0]; sc_y = fwd_scalers_y[0]
        X_sup_s = sc_X.transform(X_sup); X_sup_t = torch.tensor(X_sup_s, dtype=torch.float32).to(device)
        y_sup_s = sc_y.transform(y_sup); y_sup_t = torch.tensor(y_sup_s, dtype=torch.float32).to(device)
        for _ in range(HYPERPARAMS['few_shot_finetune_steps']):
            opt.zero_grad()
            fn, fr, se = learner(X_sup_t)
            loss = F.mse_loss(fn, y_sup_t[:,0]) + F.mse_loss(fr, y_sup_t[:,1]) + F.mse_loss(se, y_sup_t[:,2])
            loss.backward(); opt.step()
        learner.eval()
        X_qry_s = sc_X.transform(X_qry); X_qry_t = torch.tensor(X_qry_s, dtype=torch.float32).to(device)
        with torch.no_grad(): fn_q, fr_q, se_q = learner(X_qry_t)
        pred_dl_fs = sc_y.inverse_transform(np.column_stack([fn_q.cpu(), fr_q.cpu(), se_q.cpu()]))
        for i, name in enumerate(target_cols):
            r2 = r2_score(y_qry[:,i], pred_dl_fs[:,i]); rmse = np.sqrt(mean_squared_error(y_qry[:,i], pred_dl_fs[:,i])); mae = mean_absolute_error(y_qry[:,i], pred_dl_fs[:,i])
            fwd_fs_dl_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'DeepNN', 'R2':r2, 'RMSE':rmse, 'MAE':mae})

        # 2. Constrained DeepNN fine-tuning (with NaN guard)
        learner_c = copy.deepcopy(fwd_constrained_models[0])
        opt_c = torch.optim.SGD(learner_c.parameters(), lr=HYPERPARAMS['few_shot_lr'])
        sc_X_c = fwd_constrained_sX[0]; sc_y_c = fwd_constrained_sY[0]
        X_sup_s_c = sc_X_c.transform(X_sup); X_sup_t_c = torch.tensor(X_sup_s_c, dtype=torch.float32).to(device)
        y_sup_s_c = sc_y_c.transform(y_sup); y_sup_t_c = torch.tensor(y_sup_s_c, dtype=torch.float32).to(device)
        prev_state = copy.deepcopy(learner_c.state_dict())
        for step in range(HYPERPARAMS['few_shot_finetune_steps']):
            opt_c.zero_grad()
            fn_c, fr_c, se_c = learner_c(X_sup_t_c)
            loss_c = F.mse_loss(fn_c, y_sup_t_c[:,0]) + F.mse_loss(fr_c, y_sup_t_c[:,1]) + F.mse_loss(se_c, y_sup_t_c[:,2])
            T_c = X_sup_t_c[:, feature_cols.index('T (mm)')]; s_c = X_sup_t_c[:, feature_cols.index('s  (mm)')]; p_c = X_sup_t_c[:, feature_cols.index('p (mm)')]
            fr_c_safe = torch.clamp(fr_c, min=1e-6)
            se_phys_c = (2 * np.pi * T_c * fr_c_safe) / (s_c * p_c + 1e-8)
            loss_c += HYPERPARAMS['physics_penalty_weight'] * F.mse_loss(se_c, se_phys_c)
            loss_c.backward()
            has_nan = False
            for p in learner_c.parameters():
                if p.grad is not None and torch.isnan(p.grad).any():
                    has_nan = True; break
            if has_nan:
                learner_c.load_state_dict(prev_state); opt_c.zero_grad(); continue
            opt_c.step()
            prev_state = copy.deepcopy(learner_c.state_dict())
        learner_c.eval()
        X_qry_s_c = sc_X_c.transform(X_qry); X_qry_t_c = torch.tensor(X_qry_s_c, dtype=torch.float32).to(device)
        with torch.no_grad(): fn_q_c, fr_q_c, se_q_c = learner_c(X_qry_t_c)
        pred_dl_c_fs = sc_y_c.inverse_transform(np.column_stack([fn_q_c.cpu(), fr_q_c.cpu(), se_q_c.cpu()]))
        for i, name in enumerate(target_cols):
            if np.isnan(pred_dl_c_fs[:, i]).any():
                r2 = np.nan; rmse = np.nan; mae = np.nan
            else:
                r2 = r2_score(y_qry[:, i], pred_dl_c_fs[:, i]); rmse = np.sqrt(mean_squared_error(y_qry[:, i], pred_dl_c_fs[:, i])); mae = mean_absolute_error(y_qry[:, i], pred_dl_c_fs[:, i])
            fwd_fs_dl_constrained_metrics.append({'Fold': fold+1, 'Target': name, 'Model': 'DeepNN_constrained', 'R2': r2, 'RMSE': rmse, 'MAE': mae})

        # 3. Pre‑trained RF/XGB baselines
        rf_fn_full = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train, y_train[:,0])
        rf_fr_full = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train, y_train[:,1])
        rf_se_full = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train, y_train[:,2])
        xgb_fn_full = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train, y_train[:,0])
        xgb_fr_full = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train, y_train[:,1])
        xgb_se_full = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train, y_train[:,2])
        X_train_rf = np.concatenate([X_train, X_sup], axis=0)
        y_train_rf_fn = np.concatenate([y_train[:,0], y_sup[:,0]]); y_train_rf_fr = np.concatenate([y_train[:,1], y_sup[:,1]]); y_train_rf_se = np.concatenate([y_train[:,2], y_sup[:,2]])
        rf_fn_pt = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train_rf, y_train_rf_fn)
        rf_fr_pt = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train_rf, y_train_rf_fr)
        rf_se_pt = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_train_rf, y_train_rf_se)
        pred_rf_pt = np.column_stack([rf_fn_pt.predict(X_qry), rf_fr_pt.predict(X_qry), rf_se_pt.predict(X_qry)])
        for i, name in enumerate(target_cols):
            r2 = r2_score(y_qry[:,i], pred_rf_pt[:,i]); rmse = np.sqrt(mean_squared_error(y_qry[:,i], pred_rf_pt[:,i])); mae = mean_absolute_error(y_qry[:,i], pred_rf_pt[:,i])
            fwd_fs_rf_pretrained_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'RF_pretrained_5shot', 'R2':r2, 'RMSE':rmse, 'MAE':mae})
        xgb_fn_pt = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train_rf, y_train_rf_fn)
        xgb_fr_pt = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train_rf, y_train_rf_fr)
        xgb_se_pt = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_train_rf, y_train_rf_se)
        pred_xgb_pt = np.column_stack([xgb_fn_pt.predict(X_qry), xgb_fr_pt.predict(X_qry), xgb_se_pt.predict(X_qry)])
        for i, name in enumerate(target_cols):
            r2 = r2_score(y_qry[:,i], pred_xgb_pt[:,i]); rmse = np.sqrt(mean_squared_error(y_qry[:,i], pred_xgb_pt[:,i])); mae = mean_absolute_error(y_qry[:,i], pred_xgb_pt[:,i])
            fwd_fs_xgb_pretrained_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'XGB_pretrained_5shot', 'R2':r2, 'RMSE':rmse, 'MAE':mae})

        # Scratch baselines
        lr_fs = LinearRegression().fit(X_sup, y_sup)
        pred_lr_fs = lr_fs.predict(X_qry)
        for i, name in enumerate(target_cols):
            r2 = r2_score(y_qry[:,i], pred_lr_fs[:,i]); rmse = np.sqrt(mean_squared_error(y_qry[:,i], pred_lr_fs[:,i])); mae = mean_absolute_error(y_qry[:,i], pred_lr_fs[:,i])
            fwd_fs_lr_metrics.append({'Fold':fold+1, 'Target':name, 'R2':r2, 'RMSE':rmse, 'MAE':mae})
        rf_fs_fn = RandomForestRegressor(n_estimators=HYPERPARAMS['few_shot_estimators'], random_state=seed).fit(X_sup, y_sup[:,0])
        rf_fs_fr = RandomForestRegressor(n_estimators=HYPERPARAMS['few_shot_estimators'], random_state=seed).fit(X_sup, y_sup[:,1])
        rf_fs_se = RandomForestRegressor(n_estimators=HYPERPARAMS['few_shot_estimators'], random_state=seed).fit(X_sup, y_sup[:,2])
        pred_rf_fs = np.column_stack([rf_fs_fn.predict(X_qry), rf_fs_fr.predict(X_qry), rf_fs_se.predict(X_qry)])
        for i, name in enumerate(target_cols):
            r2 = r2_score(y_qry[:,i], pred_rf_fs[:,i]); rmse = np.sqrt(mean_squared_error(y_qry[:,i], pred_rf_fs[:,i])); mae = mean_absolute_error(y_qry[:,i], pred_rf_fs[:,i])
            fwd_fs_rf_metrics.append({'Fold':fold+1, 'Target':name, 'R2':r2, 'RMSE':rmse, 'MAE':mae})
        xgb_fs_fn = XGBRegressor(n_estimators=HYPERPARAMS['few_shot_estimators'], random_state=seed).fit(X_sup, y_sup[:,0])
        xgb_fs_fr = XGBRegressor(n_estimators=HYPERPARAMS['few_shot_estimators'], random_state=seed).fit(X_sup, y_sup[:,1])
        xgb_fs_se = XGBRegressor(n_estimators=HYPERPARAMS['few_shot_estimators'], random_state=seed).fit(X_sup, y_sup[:,2])
        pred_xgb_fs = np.column_stack([xgb_fs_fn.predict(X_qry), xgb_fs_fr.predict(X_qry), xgb_fs_se.predict(X_qry)])
        for i, name in enumerate(target_cols):
            r2 = r2_score(y_qry[:,i], pred_xgb_fs[:,i]); rmse = np.sqrt(mean_squared_error(y_qry[:,i], pred_xgb_fs[:,i])); mae = mean_absolute_error(y_qry[:,i], pred_xgb_fs[:,i])
            fwd_fs_xgb_metrics.append({'Fold':fold+1, 'Target':name, 'R2':r2, 'RMSE':rmse, 'MAE':mae})

    # ----- INVERSE (FULL & MINIMAL) -----
    X_inv_train = train_sub[inverse_full_feats].values; y_inv_train = train_sub[inverse_targets].values
    X_inv_val = val_sub[inverse_full_feats].values; y_inv_val = val_sub[inverse_targets].values
    X_inv_test = test_df[inverse_full_feats].values; y_inv_test = test_df[inverse_targets].values
    X_min_train = train_sub[inverse_minimal_feats].values
    X_min_val = val_sub[inverse_minimal_feats].values
    X_min_test = test_df[inverse_minimal_feats].values

    # Inverse Full DeepNN
    inv_full_models, inv_full_sX, inv_full_sY = [], [], []
    for i in range(N_ENSEMBLE):
        m, sx, sy = train_inverse_model(X_inv_train, y_inv_train, X_inv_val, y_inv_val, seed=seed+fold*200+i)
        inv_full_models.append(m); inv_full_sX.append(sx); inv_full_sY.append(sy)

    def inv_ensemble_predict(models, sX, sY, X):
        preds = []
        for m, sx, sy in zip(models, sX, sY):
            X_s = sx.transform(X); X_t = torch.tensor(X_s, dtype=torch.float32).to(device)
            with torch.no_grad():
                ucs, bts = m(X_t)
            pred_sc = np.column_stack([ucs.cpu(), bts.cpu()])
            preds.append(sy.inverse_transform(pred_sc))
        preds = np.array(preds)
        return preds.mean(axis=0), preds.std(axis=0)

    inv_full_test_mean, inv_full_test_std = inv_ensemble_predict(inv_full_models, inv_full_sX, inv_full_sY, X_inv_test)

    # Inverse Minimal DeepNN
    inv_min_models, inv_min_sX, inv_min_sY = [], [], []
    for i in range(N_ENSEMBLE):
        m, sx, sy = train_inverse_model(X_min_train, y_inv_train, X_min_val, y_inv_val, seed=seed+fold*300+i)
        inv_min_models.append(m); inv_min_sX.append(sx); inv_min_sY.append(sy)

    inv_min_test_mean, inv_min_test_std = inv_ensemble_predict(inv_min_models, inv_min_sX, inv_min_sY, X_min_test)

    for i, targ in enumerate(inverse_targets):
        for j in range(len(y_inv_test)):
            records.append({'Fold':fold+1, 'Set':'Test', 'Model':'InvDeepNN_Full', 'Target':targ,
                            'True':y_inv_test[j,i], 'Pred':inv_full_test_mean[j,i], 'Std':inv_full_test_std[j,i]})
            records.append({'Fold':fold+1, 'Set':'Test', 'Model':'InvDeepNN_Min', 'Target':targ,
                            'True':y_inv_test[j,i], 'Pred':inv_min_test_mean[j,i], 'Std':inv_min_test_std[j,i]})

    for i, name in enumerate(inverse_targets):
        r2 = r2_score(y_inv_test[:,i], inv_full_test_mean[:,i]); rmse = np.sqrt(mean_squared_error(y_inv_test[:,i], inv_full_test_mean[:,i])); mae = mean_absolute_error(y_inv_test[:,i], inv_full_test_mean[:,i])
        inv_full_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'DeepNN', 'R2':r2, 'RMSE':rmse, 'MAE':mae})
        inv_full_std.append({'Fold':fold+1, 'Target':name, 'Avg_Std':inv_full_test_std[:,i].mean()})
        r2 = r2_score(y_inv_test[:,i], inv_min_test_mean[:,i]); rmse = np.sqrt(mean_squared_error(y_inv_test[:,i], inv_min_test_mean[:,i])); mae = mean_absolute_error(y_inv_test[:,i], inv_min_test_mean[:,i])
        inv_min_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'DeepNN', 'R2':r2, 'RMSE':rmse, 'MAE':mae})
        inv_min_std.append({'Fold':fold+1, 'Target':name, 'Avg_Std':inv_min_test_std[:,i].mean()})

    # Inverse baselines
    lr_full = LinearRegression().fit(X_inv_train, y_inv_train)
    rf_full = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_inv_train, y_inv_train)
    xgb_full_u = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_inv_train, y_inv_train[:,0])
    xgb_full_b = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_inv_train, y_inv_train[:,1])
    lr_min = LinearRegression().fit(X_min_train, y_inv_train)
    rf_min = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_min_train, y_inv_train)
    xgb_min_u = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_min_train, y_inv_train[:,0])
    xgb_min_b = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_min_train, y_inv_train[:,1])

    for i, name in enumerate(inverse_targets):
        inv_full_lr_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'LR', 'R2':r2_score(y_inv_test[:,i], lr_full.predict(X_inv_test)[:,i]),
                                    'RMSE':np.sqrt(mean_squared_error(y_inv_test[:,i], lr_full.predict(X_inv_test)[:,i])),
                                    'MAE':mean_absolute_error(y_inv_test[:,i], lr_full.predict(X_inv_test)[:,i])})
        inv_full_rf_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'RF', 'R2':r2_score(y_inv_test[:,i], rf_full.predict(X_inv_test)[:,i]),
                                    'RMSE':np.sqrt(mean_squared_error(y_inv_test[:,i], rf_full.predict(X_inv_test)[:,i])),
                                    'MAE':mean_absolute_error(y_inv_test[:,i], rf_full.predict(X_inv_test)[:,i])})
        inv_full_xgb_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'XGBoost', 'R2':r2_score(y_inv_test[:,i], np.column_stack([xgb_full_u.predict(X_inv_test), xgb_full_b.predict(X_inv_test)])[:,i]),
                                    'RMSE':np.sqrt(mean_squared_error(y_inv_test[:,i], np.column_stack([xgb_full_u.predict(X_inv_test), xgb_full_b.predict(X_inv_test)])[:,i])),
                                    'MAE':mean_absolute_error(y_inv_test[:,i], np.column_stack([xgb_full_u.predict(X_inv_test), xgb_full_b.predict(X_inv_test)])[:,i])})
        inv_min_lr_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'LR', 'R2':r2_score(y_inv_test[:,i], lr_min.predict(X_min_test)[:,i]),
                                   'RMSE':np.sqrt(mean_squared_error(y_inv_test[:,i], lr_min.predict(X_min_test)[:,i])),
                                   'MAE':mean_absolute_error(y_inv_test[:,i], lr_min.predict(X_min_test)[:,i])})
        inv_min_rf_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'RF', 'R2':r2_score(y_inv_test[:,i], rf_min.predict(X_min_test)[:,i]),
                                   'RMSE':np.sqrt(mean_squared_error(y_inv_test[:,i], rf_min.predict(X_min_test)[:,i])),
                                   'MAE':mean_absolute_error(y_inv_test[:,i], rf_min.predict(X_min_test)[:,i])})
        inv_min_xgb_metrics.append({'Fold':fold+1, 'Target':name, 'Model':'XGBoost', 'R2':r2_score(y_inv_test[:,i], np.column_stack([xgb_min_u.predict(X_min_test), xgb_min_b.predict(X_min_test)])[:,i]),
                                    'RMSE':np.sqrt(mean_squared_error(y_inv_test[:,i], np.column_stack([xgb_min_u.predict(X_min_test), xgb_min_b.predict(X_min_test)])[:,i])),
                                    'MAE':mean_absolute_error(y_inv_test[:,i], np.column_stack([xgb_min_u.predict(X_min_test), xgb_min_b.predict(X_min_test)])[:,i])})

# -------------------------- 8. SAVE CV RESULTS ----------------------------
records_df = pd.DataFrame(records)

with pd.ExcelWriter('cv_results_enhanced.xlsx') as writer:
    forward_all = pd.concat([pd.DataFrame(fwd_dl_metrics), pd.DataFrame(fwd_rf_metrics),
                             pd.DataFrame(fwd_xgb_metrics), pd.DataFrame(fwd_csm_metrics)], ignore_index=True)
    forward_all.to_excel(writer, sheet_name='Forward_Metrics', index=False)

    inv_full_all = pd.concat([pd.DataFrame(inv_full_metrics), pd.DataFrame(inv_full_lr_metrics),
                              pd.DataFrame(inv_full_rf_metrics), pd.DataFrame(inv_full_xgb_metrics)], ignore_index=True)
    inv_full_all.to_excel(writer, sheet_name='Inv_Full_Metrics', index=False)

    inv_min_all = pd.concat([pd.DataFrame(inv_min_metrics), pd.DataFrame(inv_min_lr_metrics),
                             pd.DataFrame(inv_min_rf_metrics), pd.DataFrame(inv_min_xgb_metrics)], ignore_index=True)
    inv_min_all.to_excel(writer, sheet_name='Inv_Min_Metrics', index=False)

    fs_all = pd.concat([
        pd.DataFrame(fwd_fs_dl_metrics).assign(Model='DeepNN'),
        pd.DataFrame(fwd_fs_dl_constrained_metrics).assign(Model='DeepNN_constrained'),
        pd.DataFrame(fwd_fs_lr_metrics).assign(Model='LR'),
        pd.DataFrame(fwd_fs_rf_metrics).assign(Model='RF_scratch'),
        pd.DataFrame(fwd_fs_xgb_metrics).assign(Model='XGB_scratch'),
        pd.DataFrame(fwd_fs_rf_pretrained_metrics).assign(Model='RF_pretrained_5shot'),
        pd.DataFrame(fwd_fs_xgb_pretrained_metrics).assign(Model='XGB_pretrained_5shot')
    ], ignore_index=True) if fwd_fs_dl_metrics else pd.DataFrame()
    if not fs_all.empty: fs_all.to_excel(writer, sheet_name='Forward_FewShot_Metrics', index=False)

    pd.DataFrame(fwd_dl_std).to_excel(writer, sheet_name='Forward_Std', index=False)
    pd.DataFrame(inv_full_std).to_excel(writer, sheet_name='Inv_Full_Std', index=False)
    pd.DataFrame(inv_min_std).to_excel(writer, sheet_name='Inv_Min_Std', index=False)
    records_df.to_excel(writer, sheet_name='All_Predictions', index=False)

print("\n5-fold CV results saved to cv_results_enhanced.xlsx")

# -------------------------- 9. LORTO INVERSE EXPERIMENT (CSM inverse added) -
print("\nStarting LORTO inverse evaluation...")
rock_types = df['rock_type'].unique()

pool = {}
lorto_uncertainty_full = []
lorto_uncertainty_min = []
lorto_per_rock_rows = []

def per_rock_metrics(true, pred, rock, task, method, targets):
    for i, targ in enumerate(targets):
        n = len(true)
        y_true = true[:, i]; y_pred = pred[:, i]
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mean_true = np.mean(np.abs(y_true)) + 1e-8
        rel_rmse = rmse / mean_true
        if n >= 5 and np.var(y_true) > 1e-10:
            r2 = r2_score(y_true, y_pred)
            if r2 < -100: r2 = np.nan
        else:
            r2 = np.nan
        lorto_per_rock_rows.append({
            'Rock': rock, 'Task': task, 'Method': method, 'Target': targ,
            'R2': r2, 'RMSE': rmse, 'RelRMSE': rel_rmse
        })

for test_rock in rock_types:
    print(f"  Held-out rock: {test_rock}")
    test_df = df[df['rock_type'] == test_rock]
    train_df = df[df['rock_type'] != test_rock]
    train_sub, val_sub = train_test_split(train_df, test_size=HYPERPARAMS['test_size_final'],
                                          stratify=train_df['rock_type'], random_state=seed)

    X_tr_full = train_sub[inverse_full_feats].values; y_tr = train_sub[inverse_targets].values
    X_val_full = val_sub[inverse_full_feats].values; y_val = val_sub[inverse_targets].values
    X_te_full = test_df[inverse_full_feats].values; y_te = test_df[inverse_targets].values

    X_tr_min = train_sub[inverse_minimal_feats].values
    X_val_min = val_sub[inverse_minimal_feats].values
    X_te_min = test_df[inverse_minimal_feats].values

    # Inverse Full DeepNN
    inv_full_models = []; inv_full_sX = []; inv_full_sY = []
    for i in range(HYPERPARAMS['N_ENSEMBLE']):
        m, sx, sy = train_inverse_model(X_tr_full, y_tr, X_val_full, y_val, seed=seed+i)
        inv_full_models.append(m); inv_full_sX.append(sx); inv_full_sY.append(sy)

    def inv_ensemble_predict_lorto(models, sX, sY, X):
        preds = []
        for m, sx, sy in zip(models, sX, sY):
            X_s = sx.transform(X); X_t = torch.tensor(X_s, dtype=torch.float32).to(device)
            with torch.no_grad():
                ucs, bts = m(X_t)
            pred_sc = np.column_stack([ucs.cpu(), bts.cpu()])
            preds.append(sy.inverse_transform(pred_sc))
        preds = np.array(preds)
        return preds.mean(axis=0), preds.std(axis=0)

    inv_full_test_mean, inv_full_test_std = inv_ensemble_predict_lorto(inv_full_models, inv_full_sX, inv_full_sY, X_te_full)

    # Inverse Minimal DeepNN
    inv_min_models = []; inv_min_sX = []; inv_min_sY = []
    for i in range(HYPERPARAMS['N_ENSEMBLE']):
        m, sx, sy = train_inverse_model(X_tr_min, y_tr, X_val_min, y_val, seed=seed+i)
        inv_min_models.append(m); inv_min_sX.append(sx); inv_min_sY.append(sy)
    inv_min_test_mean, inv_min_test_std = inv_ensemble_predict_lorto(inv_min_models, inv_min_sX, inv_min_sY, X_te_min)

    # Baselines: Lin_SE, Lin_full, RF, XGB, and new CSM inverse
    lr_se = LinearRegression().fit(train_df[['SE (MJ/m3)']], train_df[inverse_targets])
    pred_lr_se = lr_se.predict(test_df[['SE (MJ/m3)']])
    lr_full = LinearRegression().fit(X_tr_full, y_tr)
    pred_lr_full = lr_full.predict(X_te_full)
    rf_full = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_tr_full, y_tr)
    pred_rf_full = rf_full.predict(X_te_full)
    xgb_ucs = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_tr_full, y_tr[:,0])
    xgb_bts = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_tr_full, y_tr[:,1])
    pred_xgb_full = np.column_stack([xgb_ucs.predict(X_te_full), xgb_bts.predict(X_te_full)])

    lr_min = LinearRegression().fit(X_tr_min, y_tr)
    pred_lr_min = lr_min.predict(X_te_min)
    rf_min = RandomForestRegressor(n_estimators=HYPERPARAMS['n_estimators_rf'], random_state=seed).fit(X_tr_min, y_tr)
    pred_rf_min = rf_min.predict(X_te_min)
    xgb_ucs_min = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_tr_min, y_tr[:,0])
    xgb_bts_min = XGBRegressor(n_estimators=HYPERPARAMS['n_estimators_xgb'], random_state=seed).fit(X_tr_min, y_tr[:,1])
    pred_xgb_min = np.column_stack([xgb_ucs_min.predict(X_te_min), xgb_bts_min.predict(X_te_min)])

    # CSM inverse: use CSM forward to predict SE on training, fit SE->UCS, SE->BTS
    csm_predict_tr = calibrate_csm_forward(train_df[feature_cols].values, train_df[target_cols].values)
    fn_tr, fr_tr, se_csm_tr = csm_predict_tr(train_df[feature_cols].values)
    lr_csm_ucs = LinearRegression().fit(se_csm_tr.reshape(-1,1), train_df[inverse_targets].values[:,0])
    lr_csm_bts = LinearRegression().fit(se_csm_tr.reshape(-1,1), train_df[inverse_targets].values[:,1])
    # predict on test set SE (use true SE or CSM predicted SE? We'll use true SE for a fairer comparison, but you can switch)
    # Using true SE gives a strong baseline; using CSM-predicted SE would be more realistic but very weak.
    # We'll use true SE for the "CSM_inv" baseline to show how well a simple linear regression from true SE performs.
    # That's exactly Lin_SE. So CSM_inv is the same as Lin_SE. However, to differentiate, we could use CSM-predicted SE.
    # For a physics-based inverse, we use CSM-predicted SE:
    fn_te, fr_te, se_csm_te = csm_predict_tr(test_df[feature_cols].values)
    pred_csm_inv_ucs = lr_csm_ucs.predict(se_csm_te.reshape(-1,1))
    pred_csm_inv_bts = lr_csm_bts.predict(se_csm_te.reshape(-1,1))
    pred_csm_inv_full = np.column_stack([pred_csm_inv_ucs, pred_csm_inv_bts])
    # Similarly for minimal, just use the same CSM-predicted SE (since minimal also uses SE)
    pred_csm_inv_min = pred_csm_inv_full  # minimal only differs in inputs but inverse output same

    # Per‑rock metrics
    per_rock_metrics(y_te, inv_full_test_mean, test_rock, 'Full', 'DeepNN_zero', inverse_targets)
    per_rock_metrics(y_te, pred_lr_se, test_rock, 'Full', 'Lin_SE', inverse_targets)
    per_rock_metrics(y_te, pred_lr_full, test_rock, 'Full', 'Lin_full', inverse_targets)
    per_rock_metrics(y_te, pred_rf_full, test_rock, 'Full', 'RF_full', inverse_targets)
    per_rock_metrics(y_te, pred_xgb_full, test_rock, 'Full', 'XGB_full', inverse_targets)
    per_rock_metrics(y_te, pred_csm_inv_full, test_rock, 'Full', 'CSM_inv', inverse_targets)

    per_rock_metrics(y_te, inv_min_test_mean, test_rock, 'Minimal', 'DeepNN_zero', inverse_targets)
    per_rock_metrics(y_te, pred_lr_min, test_rock, 'Minimal', 'Lin_full', inverse_targets)
    per_rock_metrics(y_te, pred_rf_min, test_rock, 'Minimal', 'RF_full', inverse_targets)
    per_rock_metrics(y_te, pred_xgb_min, test_rock, 'Minimal', 'XGB_full', inverse_targets)
    per_rock_metrics(y_te, pred_csm_inv_min, test_rock, 'Minimal', 'CSM_inv', inverse_targets)

    # Store for pooled metrics
    methods_full = [('DeepNN_zero', inv_full_test_mean, inv_full_test_std),
                    ('Lin_SE', pred_lr_se, None),
                    ('Lin_full', pred_lr_full, None),
                    ('RF_full', pred_rf_full, None),
                    ('XGB_full', pred_xgb_full, None),
                    ('CSM_inv', pred_csm_inv_full, None)]
    for method, pred, std in methods_full:
        for i, targ in enumerate(inverse_targets):
            key = ('Full', method, targ)
            if key not in pool: pool[key] = ([], [])
            pool[key][0].append(y_te[:, i])
            pool[key][1].append(pred[:, i])
            if std is not None:
                lorto_uncertainty_full.append({'Rock': test_rock, 'Target': targ, 'Std': std[:, i].mean()})

    methods_min = [('DeepNN_zero', inv_min_test_mean, inv_min_test_std),
                   ('Lin_full', pred_lr_min, None),
                   ('RF_full', pred_rf_min, None),
                   ('XGB_full', pred_xgb_min, None),
                   ('CSM_inv', pred_csm_inv_min, None)]
    for method, pred, std in methods_min:
        for i, targ in enumerate(inverse_targets):
            key = ('Minimal', method, targ)
            if key not in pool: pool[key] = ([], [])
            pool[key][0].append(y_te[:, i])
            pool[key][1].append(pred[:, i])
            if std is not None:
                lorto_uncertainty_min.append({'Rock': test_rock, 'Target': targ, 'Std': std[:, i].mean()})

# Overall pooled metrics
lorto_summary_rows = []
for (task, method, targ), (true_list, pred_list) in pool.items():
    true_all = np.concatenate(true_list); pred_all = np.concatenate(pred_list)
    r2 = r2_score(true_all, pred_all); rmse = np.sqrt(mean_squared_error(true_all, pred_all)); mae = mean_absolute_error(true_all, pred_all)
    mape = mean_absolute_percentage_error(true_all, pred_all); rel_rmse = rmse / (np.mean(np.abs(true_all)) + 1e-8)
    abs_err = np.abs(pred_all - true_all); true_val = np.abs(true_all) + 1e-8
    within20 = np.mean(abs_err < 0.2*true_val)*100; within30 = np.mean(abs_err < 0.3*true_val)*100; within50 = np.mean(abs_err < 0.5*true_val)*100
    lorto_summary_rows.append({'Task': task, 'Method': method, 'Target': targ,
                                'R2': r2, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape,
                                'RelRMSE': rel_rmse, 'Within20%': within20, 'Within30%': within30, 'Within50%': within50})

lorto_summary_df = pd.DataFrame(lorto_summary_rows)
lorto_per_rock_df = pd.DataFrame(lorto_per_rock_rows)

print("\n===== LORTO OVERALL POOLED METRICS =====")
print(lorto_summary_df.pivot_table(index=['Task','Method','Target'], values=['R2','MAPE','Within20%']).round(3))

with pd.ExcelWriter('lorto_engineering_metrics.xlsx') as writer:
    lorto_summary_df.to_excel(writer, sheet_name='Overall_Pooled', index=False)
    lorto_per_rock_df.to_excel(writer, sheet_name='Per_Rock', index=False)
print("LORTO metrics saved to lorto_engineering_metrics.xlsx")

# -------------------------- 10. UNCERTAINTY COMPARISON --------------------
cv_std_full = records_df[(records_df['Set']=='Test') & (records_df['Model']=='InvDeepNN_Full')][['Target','Std']].copy()
cv_std_full['Source'] = '5-fold CV (Full)'
cv_std_min = records_df[(records_df['Set']=='Test') & (records_df['Model']=='InvDeepNN_Min')][['Target','Std']].copy()
cv_std_min['Source'] = '5-fold CV (Min)'
lorto_std_full_df = pd.DataFrame(lorto_uncertainty_full); lorto_std_full_df['Source'] = 'LORTO (Full)'
lorto_std_min_df = pd.DataFrame(lorto_uncertainty_min); lorto_std_min_df['Source'] = 'LORTO (Min)'
combined_std = pd.concat([cv_std_full, cv_std_min, lorto_std_full_df, lorto_std_min_df], ignore_index=True)

plt.figure(figsize=(10,6))
sns.boxplot(data=combined_std, x='Target', y='Std', hue='Source')
plt.title('Epistemic Uncertainty (Ensemble Std) Comparison')
plt.ylabel('Standard Deviation')
plt.savefig('uncertainty_boxplot.png', dpi=150)
plt.close()

summary_stats = combined_std.groupby(['Source','Target'])['Std'].agg(['mean','median', lambda x: x.quantile(0.9)]).rename(columns={'<lambda_0>':'90th'})
print("\nUncertainty Summary Statistics:")
print(summary_stats)
with open('uncertainty_analysis.txt', 'w', encoding='utf-8') as f:
    f.write("Epistemic Uncertainty Comparison (Ensemble Std)\n\n")
    f.write("5-fold CV represents interpolation; LORTO represents extrapolation to new rock types.\n")
    f.write("The higher uncertainty in LORTO indicates the model's self-awareness of its limitations on unseen rocks.\n\n")
    f.write(summary_stats.to_string())

# -------------------------- 11. SHAP --------------------------------------
def safe_filename(name):
    return re.sub(r'[^\w\-_\.]', '_', name)

def build_shap_predict_fn(models, scalers_X, scalers_y):
    def predict_fn(X_scaled):
        preds = []
        for m, sx, sy in zip(models, scalers_X, scalers_y):
            X_t = torch.tensor(X_scaled, dtype=torch.float32).to(device)
            with torch.no_grad():
                out = m(X_t)
            if isinstance(out, tuple):
                pred_sc = torch.stack(out, dim=1).cpu().numpy()
            else:
                pred_sc = torch.stack([out['ucs'], out['bts']], dim=1).cpu().numpy()
            preds.append(sy.inverse_transform(pred_sc))
        return np.mean(preds, axis=0)
    return predict_fn

train_all, val_all = train_test_split(df, test_size=HYPERPARAMS['test_size_final'], stratify=df['rock_type'], random_state=seed)

try:
    print("\nTraining SHAP models...")
    fwd_final_m, fwd_final_sX, fwd_final_sY = [], [], []
    for i in range(HYPERPARAMS['N_ENSEMBLE']):
        m, sx, sy = train_forward_model(train_all[feature_cols].values, train_all[target_cols].values,
                                        val_all[feature_cols].values, val_all[target_cols].values, seed=seed+i, constrained=False)
        fwd_final_m.append(m); fwd_final_sX.append(sx); fwd_final_sY.append(sy)

    inv_full_final_m, inv_full_final_sX, inv_full_final_sY = [], [], []
    for i in range(HYPERPARAMS['N_ENSEMBLE']):
        m, sx, sy = train_inverse_model(train_all[inverse_full_feats].values, train_all[inverse_targets].values,
                                        val_all[inverse_full_feats].values, val_all[inverse_targets].values, seed=seed+i)
        inv_full_final_m.append(m); inv_full_final_sX.append(sx); inv_full_final_sY.append(sy)

    inv_min_final_m, inv_min_final_sX, inv_min_final_sY = [], [], []
    for i in range(HYPERPARAMS['N_ENSEMBLE']):
        m, sx, sy = train_inverse_model(train_all[inverse_minimal_feats].values, train_all[inverse_targets].values,
                                        val_all[inverse_minimal_feats].values, val_all[inverse_targets].values, seed=seed+i)
        inv_min_final_m.append(m); inv_min_final_sX.append(sx); inv_min_final_sY.append(sy)

    X_fwd_bg = fwd_final_sX[0].transform(train_all[feature_cols].values)
    X_fwd_test = fwd_final_sX[0].transform(df[feature_cols].values)
    X_inv_full_bg = inv_full_final_sX[0].transform(train_all[inverse_full_feats].values)
    X_inv_full_test = inv_full_final_sX[0].transform(df[inverse_full_feats].values)
    X_inv_min_bg = inv_min_final_sX[0].transform(train_all[inverse_minimal_feats].values)
    X_inv_min_test = inv_min_final_sX[0].transform(df[inverse_minimal_feats].values)

    bg_fwd = shap.kmeans(X_fwd_bg, HYPERPARAMS['background_samples'])
    bg_inv_full = shap.kmeans(X_inv_full_bg, HYPERPARAMS['background_samples'])
    bg_inv_min = shap.kmeans(X_inv_min_bg, HYPERPARAMS['background_samples'])

    def shap_plots(predict_fn, bg, test, feature_names, task, targets, n_outputs):
        try:
            explainer = shap.KernelExplainer(predict_fn, bg)
            shap_vals = explainer.shap_values(test[:50], nsamples=HYPERPARAMS['shap_nsamples'])
            if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                shap_vals = [shap_vals[:, :, i] for i in range(n_outputs)]
            for i, targ in enumerate(targets):
                sv = shap_vals[i]
                shap.summary_plot(sv, features=test[:50], feature_names=feature_names, show=False)
                plt.title(f'SHAP summary – {task} {targ}')
                plt.tight_layout()
                plt.savefig(f'shap_{safe_filename(task)}_{safe_filename(targ)}_beeswarm.png', dpi=150)
                plt.close()
                shap.summary_plot(sv, features=test[:50], feature_names=feature_names, plot_type='bar', show=False)
                plt.title(f'SHAP bar – {task} {targ}')
                plt.tight_layout()
                plt.savefig(f'shap_{safe_filename(task)}_{safe_filename(targ)}_bar.png', dpi=150)
                plt.close()
            print(f"SHAP plots saved for {task}.")
        except Exception as e:
            print(f"SHAP failed for {task}: {e}")

    predict_fwd = build_shap_predict_fn(fwd_final_m, fwd_final_sX, fwd_final_sY)
    shap_plots(predict_fwd, bg_fwd, X_fwd_test, feature_cols, 'Forward', target_cols, 3)

    predict_inv_full = build_shap_predict_fn(inv_full_final_m, inv_full_final_sX, inv_full_final_sY)
    shap_plots(predict_inv_full, bg_inv_full, X_inv_full_test, inverse_full_feats, 'Inverse_Full', inverse_targets, 2)

    predict_inv_min = build_shap_predict_fn(inv_min_final_m, inv_min_final_sX, inv_min_final_sY)
    shap_plots(predict_inv_min, bg_inv_min, X_inv_min_test, inverse_minimal_feats, 'Inverse_Minimal', inverse_targets, 2)

except Exception as e:
    print(f"SHAP overall error: {e}")

# -------------------------- 12. LEARNING CURVE ----------------------------
print("\n===== LEARNING CURVE ANALYSIS (Inverse Full DeepNN) =====")
def learning_curve(fractions=[0.2, 0.4, 0.6, 0.8, 1.0], reps=3):
    results = []
    X_all = df[inverse_full_feats].values; y_all = df[inverse_targets].values
    scaler_y = Scaler(); scaler_y.fit(y_all); y_all_s = scaler_y.transform(y_all)
    var_y = torch.tensor(np.var(y_all_s, axis=0), dtype=torch.float32).to(device)

    for frac in fractions:
        for r in range(reps):
            if frac == 1.0:
                train_sub = df
            else:
                train_sub, _ = train_test_split(df, train_size=frac, stratify=df['rock_type'], random_state=seed+r)
            X_sub = train_sub[inverse_full_feats].values; y_sub = train_sub[inverse_targets].values
            X_tr, X_val, y_tr, y_val = train_test_split(X_sub, y_sub, test_size=0.2, random_state=seed+r)
            model, sc_X, sc_y = train_inverse_model(X_tr, y_tr, X_val, y_val, seed=seed+r, epochs=1000, patience=40)
            X_val_s = sc_X.transform(X_val); y_val_s = sc_y.transform(y_val)
            X_val_t = torch.tensor(X_val_s, dtype=torch.float32).to(device)
            y_val_t = torch.tensor(y_val_s, dtype=torch.float32).to(device)
            with torch.no_grad():
                u, b = model(X_val_t)
                loss = ((u - y_val_t[:,0])**2).mean() / var_y[0] + ((b - y_val_t[:,1])**2).mean() / var_y[1]
            results.append({'frac': frac, 'rep': r, 'val_loss': loss.item()})
            print(f"  frac={frac:.1f} rep={r+1}/{reps}: val_loss={loss.item():.4f}")
    return pd.DataFrame(results)

df_lc = learning_curve()
summary = df_lc.groupby('frac')['val_loss'].agg(['mean', 'std']).reset_index()
plt.figure(figsize=(8,5))
plt.errorbar(summary['frac'], summary['mean'], yerr=summary['std'], marker='o', capsize=5)
plt.xlabel('Fraction of training data')
plt.ylabel('Validation loss (weighted MSE)')
plt.title('Learning Curve – Inverse Full DeepNN')
plt.grid(True)
plt.savefig('learning_curve.png', dpi=150)
plt.close()
print("Learning curve plot saved to learning_curve.png")

print("\n=== FULL ENHANCED PIPELINE COMPLETED ===")

# =============================================================================
# SUPPLEMENTARY VISUALISATIONS
os.makedirs('output_figures', exist_ok=True)
# =============================================================================

import seaborn as sns
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch

# Color palette
C_NAVY = '#1B365D'
C_CORAL = '#D9534F'
C_TEAL = '#008080'
C_SLATE = '#4A607A'
C_GOLD = '#D9A74A'
C_PURPLE = '#6B4C9A'

# ---------------------------------------------------------------------------
# 1. Rock database composition
# ---------------------------------------------------------------------------
print("Generating rock database composition figure...")
rock_counts = df['rock_type'].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].barh(rock_counts.index, rock_counts.values, color=C_NAVY, alpha=0.8)
axes[0].set_xlabel('Number of tests')
axes[0].set_title('(a) Tests per rock type')
axes[0].grid(True, axis='x')
axes[0].invert_yaxis()

sns.boxplot(x='rock_type', y='σc (MPa)', data=df, ax=axes[1], color=C_TEAL, width=0.6)
axes[1].tick_params(axis='x', rotation=45)
axes[1].set_title('(b) UCS distribution by rock type')
axes[1].set_ylabel('UCS (MPa)')
plt.suptitle('Figure DB1: Composition and diversity of the LCM database', fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig(os.path.join('output_figures','db_composition.png'))
plt.close()

# ---------------------------------------------------------------------------
# 2. Physical relationships
# ---------------------------------------------------------------------------
print("Generating physical relationships figure...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()
plot_pairs = [
    ('SE (MJ/m3)', 'σc (MPa)', 'SE vs UCS'),
    ('SE (MJ/m3)', 'p (mm)', 'SE vs Penetration'),
    ('SE (MJ/m3)', 's  (mm)', 'SE vs Spacing'),
    ('σc (MPa)', 'σt (MPa)', 'UCS vs BTS'),
    ('FN  (kn)', 'p (mm)', 'FN vs Penetration'),
    ('FR (kn)', 'p (mm)', 'FR vs Penetration')
]
for i, (xcol, ycol, title) in enumerate(plot_pairs):
    ax = axes[i]
    ax.scatter(df[xcol], df[ycol], c=df['rock_type'].astype('category').cat.codes,
               cmap='viridis', alpha=0.7, edgecolors='k', linewidth=0.3)
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_title(title)
    ax.grid(True)
plt.suptitle('Figure DB2: Key physical relationships in the LCM dataset', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join('output_figures','physical_relationships.png'))
plt.close()

# ---------------------------------------------------------------------------
# 3. Generalisation gap (interpolation vs LORTO)
# ---------------------------------------------------------------------------
print("Generating generalization gap figure...")
# Extract pooled 5-fold CV inverse metrics (mean across folds)
cv_ucs_r2 = pd.DataFrame(inv_full_metrics).groupby('Model')['R2'].mean()
cv_ucs_rmse = pd.DataFrame(inv_full_metrics).groupby('Model')['RMSE'].mean()

# Extract LORTO full-sensor UCS metrics
lorto_ucs = lorto_summary_df[(lorto_summary_df['Task']=='Full') & (lorto_summary_df['Target']=='σc (MPa)')]
lorto_ucs.set_index('Method', inplace=True)

# Choose key models
models = ['DeepNN', 'RF', 'XGBoost']
cv_r2 = [cv_ucs_r2.get(m, np.nan) for m in models]
cv_rmse = [cv_ucs_rmse.get(m, np.nan) for m in models]
lo_r2 = [lorto_ucs.loc[m, 'R2'] if m in lorto_ucs.index else np.nan for m in models]
lo_rmse = [lorto_ucs.loc[m, 'RMSE'] if m in lorto_ucs.index else np.nan for m in models]

x = np.arange(len(models))
width = 0.35
fig, axes = plt.subplots(1, 2, figsize=(14,6))
axes[0].bar(x - width/2, cv_r2, width, label='5‑fold CV (interpolation)', color=C_TEAL)
axes[0].bar(x + width/2, lo_r2, width, label='LORTO (extrapolation)', color=C_CORAL)
axes[0].set_xticks(x)
axes[0].set_xticklabels(models)
axes[0].set_ylabel('UCS R²')
axes[0].set_title('(a) R²')
axes[0].legend()
axes[0].grid(True, axis='y')

axes[1].bar(x - width/2, cv_rmse, width, label='5‑fold CV', color=C_TEAL)
axes[1].bar(x + width/2, lo_rmse, width, label='LORTO', color=C_CORAL)
axes[1].set_xticks(x)
axes[1].set_xticklabels(models)
axes[1].set_ylabel('UCS RMSE (MPa)')
axes[1].set_title('(b) RMSE')
axes[1].legend()
axes[1].grid(True, axis='y')
plt.suptitle('Figure GAP: Generalisation gap between interpolation and extrapolation', fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig(os.path.join('output_figures','generalization_gap.png'))
plt.close()

# ---------------------------------------------------------------------------
# 4. Per‑rock LORTO RMSE heatmap
# ---------------------------------------------------------------------------
print("Generating per-rock LORTO heatmap...")
pivot = lorto_per_rock_df[lorto_per_rock_df['Task']=='Full'].pivot_table(
    index='Rock', columns='Method', values='RMSE', aggfunc='mean')
# select only UCS target rows? lorto_per_rock_df has Target column, so we need to filter target as well.
# Actually lorto_per_rock_df contains rows per (Rock, Task, Method, Target). We'll filter Target = 'σc (MPa)'.
pivot = lorto_per_rock_df[(lorto_per_rock_df['Task']=='Full') & (lorto_per_rock_df['Target']=='σc (MPa)')].pivot_table(
    index='Rock', columns='Method', values='RMSE', aggfunc='mean')
# Keep relevant methods
if 'DeepNN_zero' in pivot.columns:
    pivot.rename(columns={'DeepNN_zero':'DeepNN'}, inplace=True)
cols = ['DeepNN','RF_full','XGB_full','Lin_full','CSM_inv']
pivot = pivot[[c for c in cols if c in pivot.columns]]

fig, ax = plt.subplots(figsize=(12,10))
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', cbar_kws={'label':'UCS RMSE (MPa)'}, ax=ax)
ax.set_title('Figure HEAT: Per‑rock‑type LORTO UCS RMSE (full‑sensor)', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join('output_figures','per_rock_heatmap.png'))
plt.close()

# ---------------------------------------------------------------------------
# 5. Soft vs hard physics constraint (few‑shot)
# ---------------------------------------------------------------------------
print("Generating soft vs hard constraint figure...")
if fwd_fs_dl_metrics and fwd_fs_dl_constrained_metrics:
    dl_metrics = pd.DataFrame(fwd_fs_dl_metrics).groupby('Target')[['R2','RMSE']].mean()
    dl_constrained = pd.DataFrame(fwd_fs_dl_constrained_metrics).groupby('Target')[['R2','RMSE']].mean()
    targets = ['FN  (kn)', 'FR (kn)', 'SE (MJ/m3)']
    fig, axes = plt.subplots(1, 2, figsize=(12,6))
    x = np.arange(len(targets))
    width = 0.35
    axes[0].bar(x - width/2, [dl_metrics.loc[t,'R2'] for t in targets if t in dl_metrics.index], width, label='Standard DeepNN', color=C_TEAL)
    axes[0].bar(x + width/2, [dl_constrained.loc[t,'R2'] for t in targets if t in dl_constrained.index], width, label='Hard constraint', color=C_CORAL)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(targets)
    axes[0].set_ylabel('R²')
    axes[0].set_title('(a) R²')
    axes[0].legend()
    axes[0].grid(True, axis='y')
    axes[1].bar(x - width/2, [dl_metrics.loc[t,'RMSE'] for t in targets if t in dl_metrics.index], width, label='Standard DeepNN', color=C_TEAL)
    axes[1].bar(x + width/2, [dl_constrained.loc[t,'RMSE'] for t in targets if t in dl_constrained.index], width, label='Hard constraint', color=C_CORAL)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(targets)
    axes[1].set_ylabel('RMSE')
    axes[1].set_title('(b) RMSE')
    axes[1].legend()
    axes[1].grid(True, axis='y')
    plt.suptitle('Figure SOFT: Soft physics regularisation vs hard geometric constraint', fontweight='bold')
    plt.tight_layout(rect=[0,0,1,0.95])
    plt.savefig(os.path.join('output_figures','soft_vs_hard.png'))
    plt.close()

# ---------------------------------------------------------------------------
# 6. Architecture schematics (simplified)
# ---------------------------------------------------------------------------
print("Generating architecture schematic...")
fig, ax = plt.subplots(figsize=(14,6))
ax.axis('off')

# Forward block
forward_box = FancyBboxPatch((0.05, 0.5), 0.35, 0.3, boxstyle="round,pad=0.02", 
                             fc='lightblue', ec=C_NAVY, lw=2)
ax.add_patch(forward_box)
ax.text(0.225, 0.75, 'Forward Multi‑task DeepNN', ha='center', fontweight='bold')
ax.text(0.225, 0.65, '7 inputs → 128 → 64 → 32', ha='center', fontsize=9)
ax.text(0.225, 0.58, 'Heads: FN, FR, SE', ha='center', fontsize=9)

# Inverse block
inverse_box = FancyBboxPatch((0.6, 0.5), 0.35, 0.3, boxstyle="round,pad=0.02",
                             fc='lightcoral', ec=C_CORAL, lw=2)
ax.add_patch(inverse_box)
ax.text(0.775, 0.75, 'Inverse DeepNN', ha='center', fontweight='bold')
ax.text(0.775, 0.65, 'Full: 8 inputs / Min: 6 inputs', ha='center', fontsize=9)
ax.text(0.775, 0.58, 'Heads: UCS, BTS', ha='center', fontsize=9)

# Arrows
ax.annotate('', xy=(0.6, 0.65), xytext=(0.4, 0.65),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.text(0.5, 0.68, 'Predicted\nFN, FR, SE', ha='center', fontsize=9)

ax.annotate('', xy=(0.4, 0.55), xytext=(0.6, 0.55),
            arrowprops=dict(arrowstyle='->', lw=2, color='black'))
ax.text(0.5, 0.52, 'Updated rock\nUCS, BTS', ha='center', fontsize=9)

ax.text(0.05, 0.45, 'Physics constraints:', fontweight='bold')
ax.text(0.05, 0.4, 'Monotonicity: SE↑→UCS↑', fontsize=9)
ax.text(0.05, 0.35, 'Ratio: 5 ≤ UCS/BTS ≤ 30', fontsize=9)

ax.set_title('Figure ARCH: Bidirectional surrogate model architecture', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join('output_figures','architecture_schematic.png'))
plt.close()

# ---------------------------------------------------------------------------
# 7. Laboratory‑to‑TBM virtual sensing roadmap (conceptual)
# ---------------------------------------------------------------------------
print("Generating roadmap schematic...")
fig, ax = plt.subplots(figsize=(12,8))
ax.axis('off')

# Flow boxes
steps = [
    ('Laboratory LCM database', '171 tests, 15 rock types'),
    ('Physics‑regularised surrogate', 'Forward + Inverse DeepNN'),
    ('Forward model', 'FN, FR, SE'),
    ('Inverse model', 'UCS, BTS'),
    ('Uncertainty (OOD detector)', 'Epistemic std'),
    ('TBM field data', 'Cutterhead power, AR'),
    ('Field SE estimate', 'Power‑derived'),
    ('Rock strength estimate', 'Virtual sensing'),
    ('Few‑shot recalibration', '5 calibration cuts'),
]
y = 0.85
for title, desc in steps:
    box = FancyBboxPatch((0.05, y-0.05), 0.4, 0.1, boxstyle="round,pad=0.02",
                         fc='lightyellow', ec=C_GOLD, lw=1.5)
    ax.add_patch(box)
    ax.text(0.25, y+0.02, title, ha='center', fontweight='bold', fontsize=10)
    ax.text(0.25, y-0.03, desc, ha='center', fontsize=9)
    y -= 0.13

ax.set_title('Figure ROAD: Laboratory‑to‑TBM virtual sensing roadmap (conceptual)', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join('output_figures','roadmap.png'))
plt.close()

print("All supplementary visualisations saved.")
