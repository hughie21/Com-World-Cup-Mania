import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
from scipy.optimize import minimize
from scipy.stats import poisson
import warnings
warnings.filterwarnings('ignore')
from catboost import CatBoostClassifier
RAWDATAPATH = "..\\data\\raw"
SUBMISSION = "..\\submission"

# =================== DS 1: 加载原始数据并排序 ===================
train = pd.read_csv(os.path.join(RAWDATAPATH, "train.csv"))
test = pd.read_csv(os.path.join(RAWDATAPATH, "test_wc2022.csv"))

train['date'] = pd.to_datetime(train['date'])
test['date'] = pd.to_datetime(test['date'])

train = train.sort_values('date').reset_index(drop=True)
# 标签
train['label'] = train['result'].map({'H': 0, 'D': 1, 'A': 2})

# =================== DS 2: 优化版 Dixon-Coles 工具类 ===================
class StableDixonColes:
    def __init__(self):
        self.le = LabelEncoder()
        self.attack = None
        self.defend = None
        self.home_adv = None
        self.rho = None
        self.teams_ = None

    def fit(self, df_hist):
        """df_hist 必须包含 home_team, away_team, home_score, away_score 原始字符串/数值"""
        data = df_hist[['home_team', 'away_team', 'home_score', 'away_score']].dropna().copy()
        data['home_score'] = data['home_score'].astype(int)
        data['away_score'] = data['away_score'].astype(int)

        teams = pd.concat([data['home_team'], data['away_team']]).unique()
        self.le.fit(teams)
        data['home_id'] = self.le.transform(data['home_team'])
        data['away_id'] = self.le.transform(data['away_team'])

        self.teams_ = self.le.classes_
        self.n_teams = len(self.teams_)
        HOME_IDS = data['home_id'].values
        AWAY_IDS = data['away_id'].values
        HG = data['home_score'].values
        AG = data['away_score'].values

        def _ll(params):
            attack_raw = params[:self.n_teams]
            defend = params[self.n_teams:2*self.n_teams]
            home_adv = params[2*self.n_teams]
            rho = params[-1]
            attack = attack_raw - np.mean(attack_raw)

            lam = np.exp(home_adv + attack[HOME_IDS] - defend[AWAY_IDS])
            mu = np.exp(attack[AWAY_IDS] - defend[HOME_IDS])
            log_p_h = poisson.logpmf(HG, lam)
            log_p_a = poisson.logpmf(AG, mu)

            corr = np.ones_like(lam)
            mask00 = (HG == 0) & (AG == 0)
            corr[mask00] = 1 - lam[mask00] * mu[mask00] * rho
            mask01 = (HG == 0) & (AG == 1)
            corr[mask01] = 1 + lam[mask01] * rho
            mask10 = (HG == 1) & (AG == 0)
            corr[mask10] = 1 + mu[mask10] * rho
            mask11 = (HG == 1) & (AG == 1)
            corr[mask11] = 1 - rho

            if np.any(corr <= 0):
                return 1e18
            return -np.sum(log_p_h + log_p_a + np.log(corr))

        init = np.concatenate([np.zeros(self.n_teams), np.zeros(self.n_teams), [0.1], [0.0]])
        bounds = [(-3,3)]*self.n_teams + [(-3,3)]*self.n_teams + [(0,1), (-0.3,0.3)]
        res = minimize(_ll, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
        fitted = res.x
        self.attack = fitted[:self.n_teams] - np.mean(fitted[:self.n_teams])
        self.defend = fitted[self.n_teams:2*self.n_teams]
        self.home_adv = fitted[2*self.n_teams]
        self.rho = fitted[-1]

    def predict_proba(self, home_team, away_team, max_goals=5):
        try:
            h_id = self.le.transform([home_team])[0]
            a_id = self.le.transform([away_team])[0]
        except:
            return [0.33, 0.34, 0.33]

        lam = np.exp(self.home_adv + self.attack[h_id] - self.defend[a_id])
        mu = np.exp(self.attack[a_id] - self.defend[h_id])

        p_home = p_draw = p_away = 0.0
        for hg in range(max_goals+1):
            for ag in range(max_goals+1):
                ph = poisson.pmf(hg, lam)
                pa = poisson.pmf(ag, mu)
                if hg == 0 and ag == 0:
                    corr = 1 - lam * mu * self.rho
                elif hg == 0 and ag == 1:
                    corr = 1 + lam * self.rho
                elif hg == 1 and ag == 0:
                    corr = 1 + mu * self.rho
                elif hg == 1 and ag == 1:
                    corr = 1 - self.rho
                else:
                    corr = 1.0
                if corr <= 0:
                    continue
                prob = ph * pa * corr
                if hg > ag:
                    p_home += prob
                elif hg == ag:
                    p_draw += prob
                else:
                    p_away += prob
        total = p_home + p_draw + p_away
        return [p_home/total, p_draw/total, p_away/total]

# =================== 3. 时间序列生成 DC 特征（无泄露） ===================
print("⏳ 滚动生成训练集 DC 概率特征...")
train_dc = np.zeros((len(train), 3))
tscv = TimeSeriesSplit(n_splits=5)
for fold, (tr_idx, val_idx) in enumerate(tscv.split(train)):
    print(f"Fold {fold+1}/5")
    hist = train.iloc[tr_idx]
    dc = StableDixonColes()
    dc.fit(hist)
    for i, idx in enumerate(val_idx):
        row = train.iloc[idx]
        train_dc[idx] = dc.predict_proba(row['home_team'], row['away_team'])

train['dc_home'] = train_dc[:, 0]
train['dc_draw'] = train_dc[:, 1]
train['dc_away'] = train_dc[:, 2]

print("✅ 生成测试集 DC 特征...")
dc_final = StableDixonColes()
dc_final.fit(train)               # 用全部训练数据（含 label，但只用了比分信息）
test_dc = []
for _, row in test.iterrows():
    test_dc.append(dc_final.predict_proba(row['home_team'], row['away_team']))
test_dc = np.array(test_dc)
test['dc_home'] = test_dc[:, 0]
test['dc_draw'] = test_dc[:, 1]
test['dc_away'] = test_dc[:, 2]

# =================== 4. 原有特征工程（复用你之前的函数） ===================
def process_date(df):
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    max_date = df['date'].max()
    df['days_diff'] = (max_date - df['date']).dt.days
    df['time_weight'] = np.exp(-df['days_diff'] / 365)
    return df

def encode_categorical_features(df):
    cat_features = ['home_team', 'away_team', 'home_conf', 'away_conf',
                    'tournament', 'group', 'phase']
    le = LabelEncoder()
    for col in cat_features:
        df[col] = df[col].astype(str).fillna('unknown')
        df[col] = le.fit_transform(df[col])
    return df

def calculate_elo(df, k_factor=20):
    elo_dict = {}
    home_elo_list, away_elo_list = [], []
    default_elo = 1500
    home_adv = 100
    train_matches = df[df['is_train']==1].sort_values('date').to_dict('records')
    for m in train_matches:
        home, away = m['home_team'], m['away_team']
        neutral = m['neutral']
        elo_home = elo_dict.get(home, default_elo)
        elo_away = elo_dict.get(away, default_elo)
        if not neutral:
            elo_home += home_adv
        home_elo_list.append(elo_home)
        away_elo_list.append(elo_away)
        exp_home = 1 / (1 + 10**((elo_away - elo_home)/400))
        actual = 1 if m['result'] == 'H' else (0.5 if m['result']=='D' else 0)
        elo_dict[home] = elo_home + k_factor*(actual - exp_home)
        elo_dict[away] = elo_away + k_factor*((1-actual) - (1-exp_home))
    train_idx = df[df['is_train']==1].index
    test_idx = df[df['is_train']==0].index
    df.loc[train_idx, 'home_elo'] = home_elo_list
    df.loc[train_idx, 'away_elo'] = away_elo_list
    df.loc[test_idx, 'home_elo'] = df.loc[test_idx, 'home_team'].map(elo_dict).fillna(default_elo)
    df.loc[test_idx, 'away_elo'] = df.loc[test_idx, 'away_team'].map(elo_dict).fillna(default_elo)
    df['elo_diff'] = df['home_elo'] - df['away_elo']
    return df

def build_recent_form_features(df):
    # 略，直接用你原来 notebook 里的代码
    pass   # 这里可以粘贴你之前的完整实现

# 由于 ELO 和 recent form 需要 is_train 标记，我们先合并 train 和 test，统一处理
train['is_train'] = 1
test[['home_score', 'away_score', 'result', 'tournament', 'home_conf', 'away_conf']] = np.nan
test['is_train'] = 0
df_all = pd.concat([train, test], ignore_index=True)

# 执行特征工程（DC 概率已经包含在 df_all 里了）
df_all = process_date(df_all)
df_all = encode_categorical_features(df_all)
df_all = calculate_elo(df_all)
# df_all = build_recent_form_features(df_all)   # 如果你需要，把函数放上去

# =================== 5. 准备最终特征矩阵 ===================
FINAL_FEATURES = [
    'home_team', 'away_team', 'home_conf', 'away_conf',
    'neutral', 'year', 'time_weight',
    'group', 'phase', 'is_knockout',
    'home_elo', 'away_elo', 'elo_diff',
    'dc_home', 'dc_draw', 'dc_away'      # 🔥 Dixon-Coles 概率
]

# 注意：is_knockout 需要自己创建
df_all['is_knockout'] = (df_all['phase'] != 0).astype(int)

train_final = df_all[df_all['is_train']==1].copy()
test_final = df_all[df_all['is_train']==0].copy()

X_train = train_final[FINAL_FEATURES]
y_train = train_final['label']
X_test  = test_final[FINAL_FEATURES]

# =================== 6. LightGBM 训练 ===================
print("🚀 训练 Catboost...")
cat_features_indices = [X_train.columns.get_loc(col) for col in 
    ['home_team', 'away_team', 'home_conf', 'away_conf', 'group', 'phase']]
model = CatBoostClassifier(
    iterations=10000,
    learning_rate=0.03,
    depth=8,
    l2_leaf_reg=3,
    loss_function='MultiClass',
    eval_metric='MultiClass',
    classes_count=3,
    cat_features=cat_features_indices,  # 必须指定！
    random_seed=42,
    od_type='Iter',                     # 过拟合检测
    od_wait=50,                         # 50轮无提升停止
    verbose=100
)
model.fit(X_train, y_train)

# =================== 7. 预测提交 ===================
test_proba = model.predict_proba(X_test)
sub = pd.DataFrame({
    'match_id': test['match_id'],
    'p_home_win': test_proba[:, 0],
    'p_draw': test_proba[:, 1],
    'p_away_win': test_proba[:, 2]
})
prob_cols = ['p_home_win', 'p_draw', 'p_away_win']
sub[prob_cols] = sub[prob_cols].div(sub[prob_cols].sum(axis=1), axis=0)
sub.to_csv(os.path.join(SUBMISSION, f"submission_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}.csv"), index=False)
print("✅ 完成！")