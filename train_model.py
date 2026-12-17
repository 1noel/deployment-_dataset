"""Train the Isoko customer segmentation model (Question 1) and export dashboard data.

Reproduces the pipeline of Q1_Isoko_Customer_Segmentation.ipynb:
  clean (drop duplicates, median-fill) -> log1p on skewed features -> StandardScaler
  -> K-Means (k = 4), clusters renumbered by average income -> PCA.

Outputs:
  model/isoko_model.joblib     everything the API needs to segment a new customer
  static/dashboard_data.json   all the data shown on index.html

Run:  python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
RANDOM_STATE = 42
K = 4
FEATURES = ['Age', 'MonthlyIncome_RWF', 'VisitsPerMonth', 'AvgBasket_RWF',
            'MoMoPayment_Percent', 'Distance_km', 'Membership_Months']
SKEWED = ['MonthlyIncome_RWF', 'VisitsPerMonth', 'AvgBasket_RWF']
FILL_COLS = ['Age', 'MonthlyIncome_RWF', 'Distance_km']

SEGMENTS = {
    0: {'name': 'Young Digital Budget Shoppers',
        'traits': 'About 23 years old, lowest income, small basket, 80% Mobile Money',
        'action': 'MoMo cashback and low-price bundles'},
    1: {'name': 'Loyal Neighbourhood Regulars',
        'traits': 'About 50 years old, 16 visits a month, lives 1 km away, 23% Mobile Money',
        'action': 'Loyalty points and daily-essentials discounts'},
    2: {'name': 'Middle-Income Regular Shoppers',
        'traits': 'About 38 years old, middle income, basket about 18,700 RWF',
        'action': '"Buy more, save more" offers'},
    3: {'name': 'Affluent Big-Basket Shoppers',
        'traits': 'Highest income, basket about 52,000 RWF, lives 6.5 km away',
        'action': 'Home delivery and VIP offers'},
}


def transform(frame, scaler=None):
    X = frame[FEATURES].astype(float).copy()
    X[SKEWED] = np.log1p(X[SKEWED])
    if scaler is None:
        scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def renumber_by_income(labels, income):
    order = pd.Series(income).groupby(labels).mean().sort_values().index
    return {old: new for new, old in enumerate(order)}


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def main():
    df_raw = pd.read_csv(BASE / 'data' / 'isoko_customers.csv')

    # ---- Data quality (before cleaning)
    quality = {
        'rows_raw': int(len(df_raw)),
        'columns': int(df_raw.shape[1]),
        'duplicates': int(df_raw.duplicated().sum()),
        'missing': {c: int(v) for c, v in df_raw.isna().sum().items() if v > 0},
    }

    # ---- Cleaning
    df = df_raw.drop_duplicates().reset_index(drop=True)
    medians = {}
    for col in FILL_COLS:
        medians[col] = float(df[col].median())
        df[col] = df[col].fillna(medians[col])
    quality['rows_clean'] = int(len(df))
    quality['medians'] = medians

    X_scaled, scaler = transform(df)

    # ---- Choosing k
    k_table = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_scaled)
        k_table.append({'k': k,
                        'inertia': r(km.inertia_, 1),
                        'silhouette': r(silhouette_score(X_scaled, km.labels_)),
                        'davies_bouldin': r(davies_bouldin_score(X_scaled, km.labels_)),
                        'calinski_harabasz': r(calinski_harabasz_score(X_scaled, km.labels_), 1)})

    # ---- Final K-Means
    kmeans = KMeans(n_clusters=K, n_init=20, random_state=RANDOM_STATE).fit(X_scaled)
    relabel = renumber_by_income(kmeans.labels_, df['MonthlyIncome_RWF'].values)
    df['Cluster'] = pd.Series(kmeans.labels_).map(relabel).values

    # ---- Hierarchical (Ward) for comparison
    Z = linkage(X_scaled, method='ward')
    hc_raw = fcluster(Z, t=K, criterion='maxclust')
    hc_map = renumber_by_income(hc_raw, df['MonthlyIncome_RWF'].values)
    df['HC_Cluster'] = pd.Series(hc_raw).map(hc_map).values

    # ---- PCA
    pca = PCA(random_state=RANDOM_STATE).fit(X_scaled)
    pcs = pca.transform(X_scaled)[:, :2]
    df['PC1'], df['PC2'] = pcs[:, 0], pcs[:, 1]
    cum = np.cumsum(pca.explained_variance_ratio_)

    # ---- Profiles
    sizes = df['Cluster'].value_counts().sort_index()
    means = df.groupby('Cluster')[FEATURES].mean()
    z = pd.DataFrame(X_scaled, columns=FEATURES).groupby(df['Cluster'].values).mean()
    female = df.groupby('Cluster')['Gender'].apply(lambda s: (s == 'Female').mean() * 100)
    district = pd.crosstab(df['Cluster'], df['District'], normalize='index') * 100

    segments = []
    for c in range(K):
        segments.append({
            'id': c, **SEGMENTS[c],
            'size': int(sizes[c]),
            'percent': r(sizes[c] / len(df) * 100, 1),
            'means': {f: r(means.loc[c, f], 1) for f in FEATURES},
            'z': {f: r(z.loc[c, f], 2) for f in FEATURES},
            'female_pct': r(female[c], 0),
            'districts': {d: r(district.loc[c, d], 0) for d in district.columns},
        })

    cross = pd.crosstab(df['Cluster'], df['HC_Cluster'])
    data = {
        'quality': quality,
        'features': FEATURES,
        'k_chosen': K,
        'k_table': k_table,
        'metrics': {
            'silhouette_kmeans': r(silhouette_score(X_scaled, df['Cluster'])),
            'silhouette_hc': r(silhouette_score(X_scaled, df['HC_Cluster'])),
            'davies_bouldin_kmeans': r(davies_bouldin_score(X_scaled, df['Cluster'])),
            'davies_bouldin_hc': r(davies_bouldin_score(X_scaled, df['HC_Cluster'])),
            'ari': r(adjusted_rand_score(df['Cluster'], df['HC_Cluster'])),
            'crosstab': cross.values.tolist(),
        },
        'pca': {
            'explained': [r(v * 100, 2) for v in pca.explained_variance_ratio_],
            'cumulative': [r(v * 100, 2) for v in cum],
            'n_80': int(np.argmax(cum >= 0.80) + 1),
            'loadings': {f: [r(pca.components_[0, i]), r(pca.components_[1, i])]
                         for i, f in enumerate(FEATURES)},
            'names': ['Customer maturity', 'Big trips vs small nearby trips'],
        },
        'segments': segments,
        'customers': [
            {'CustomerID': row.CustomerID, 'Gender': row.Gender, 'District': row.District,
             **{f: r(getattr(row, f), 1) for f in FEATURES},
             'Cluster': int(row.Cluster), 'PC1': r(row.PC1), 'PC2': r(row.PC2)}
            for row in df.itertuples(index=False)
        ],
    }

    (BASE / 'static').mkdir(exist_ok=True)
    (BASE / 'model').mkdir(exist_ok=True)
    with open(BASE / 'static' / 'dashboard_data.json', 'w', encoding='utf-8') as fh:
        json.dump(data, fh, ensure_ascii=False, separators=(',', ':'))

    joblib.dump({'scaler': scaler, 'kmeans': kmeans, 'relabel': relabel, 'pca': pca,
                 'features': FEATURES, 'skewed': SKEWED, 'medians': medians,
                 'segments': SEGMENTS}, BASE / 'model' / 'isoko_model.joblib')

    print(f"Customers after cleaning: {len(df)}")
    print("Cluster sizes:", sizes.to_dict())
    print("Silhouette (k=4):", data['metrics']['silhouette_kmeans'], "| ARI:", data['metrics']['ari'])
    print("PCA cumulative %:", data['pca']['cumulative'][:2])
    print("Saved model/isoko_model.joblib and static/dashboard_data.json")


if __name__ == '__main__':
    main()
