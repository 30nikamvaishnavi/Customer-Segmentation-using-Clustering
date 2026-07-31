"""
Customer Segmentation using K-Means Clustering
------------------------------------------------
Dataset: Mall Customers Dataset (Kaggle)
Goal: Segment customers into meaningful groups for targeted marketing strategies.

Workflow:
1. Data Loading & Exploration
2. Preprocessing & Feature Selection
3. K-Means Clustering (Elbow Method for optimal K)
4. Visualize Clusters (Age / Income / Spending Score)
5. Label Groups as "Low Spenders", "Medium Spenders", "High Spenders"
6. Business Insights Summary
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
import os

warnings.filterwarnings('ignore')

# Set plot style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ─────────────────────────────────────────────
# 1. DATA LOADING & EXPLORATION
# ─────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "Mall_Customers.csv")

print("=" * 60)
print("CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")

print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
df.info()
print("\nDescriptive Statistics:")
print(df.describe())

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
# Encode Gender
df['Gender_Encoded'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Feature sets for clustering
feature_sets = {
    "Age & Income": ['Age', 'Annual Income (k$)'],
    "Age & Spending Score": ['Age', 'Spending Score (1-100)'],
    "Income & Spending Score": ['Annual Income (k$)', 'Spending Score (1-100)'],
    "All Features (Age, Income, Spending)": ['Age', 'Annual Income (k$)', 'Spending Score (1-100)'],
}

# ─────────────────────────────────────────────
# 3. ELBOW METHOD + SILHOUETTE SCORE
# ─────────────────────────────────────────────
def find_optimal_k(X, max_k=10, show_plot=True):
    """Find optimal number of clusters using Elbow Method & Silhouette Score."""
    inertias = []
    sil_scores = []
    K_range = range(2, max_k + 1)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        sil_scores.append(silhouette_score(X, kmeans.labels_))

    if show_plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Elbow plot
        ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
        ax1.set_ylabel('Inertia (WCSS)', fontsize=12)
        ax1.set_title('Elbow Method for Optimal K', fontsize=14)
        ax1.grid(True, alpha=0.3)

        # Silhouette plot
        ax2.plot(K_range, sil_scores, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
        ax2.set_ylabel('Silhouette Score', fontsize=12)
        ax2.set_title('Silhouette Score for Optimal K', fontsize=14)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    best_k = K_range[np.argmax(sil_scores)]
    print(f"\n✅ Optimal K (Silhouette Score): {best_k} with score {max(sil_scores):.4f}")
    return best_k


# ─────────────────────────────────────────────
# 4. CLUSTERING & VISUALIZATION
# ─────────────────────────────────────────────
def apply_kmeans_and_plot(df, features, n_clusters, feature_set_name):
    """Apply K-Means and visualize the clusters."""
    print(f"\n{'─' * 50}")
    print(f"📊 Clustering on: {feature_set_name}")
    print(f"{'─' * 50}")

    X = df[features].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    df_temp = df.copy()
    df_temp['Cluster'] = labels

    # Center coordinates (original scale) for labeling
    centers_scaled = kmeans.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)

    # ─── Determine labels based on Spending Score ───
    if 'Spending Score (1-100)' in features:
        ss_idx = features.index('Spending Score (1-100)')
        cluster_ss_means = [centers[i][ss_idx] for i in range(n_clusters)]
        sorted_idx = np.argsort(cluster_ss_means)

        label_map = {}
        for rank, cluster_id in enumerate(sorted_idx):
            if rank == 0:
                label_map[cluster_id] = "Low Spenders"
            elif rank == n_clusters - 1:
                label_map[cluster_id] = "High Spenders"
            else:
                label_map[cluster_id] = "Medium Spenders"

        df_temp['Segment'] = df_temp['Cluster'].map(label_map)
    else:
        df_temp['Segment'] = df_temp['Cluster'].astype(str)

    # ─── Print Cluster Centers ───
    print("\nCluster Centers (Original Scale):")
    for i in range(n_clusters):
        center_info = ", ".join([f"{features[j]}: {centers[i][j]:.2f}" for j in range(len(features))])
        segment = label_map.get(i, f"Cluster {i}") if 'Spending Score (1-100)' in features else f"Cluster {i}"
        print(f"  {segment}: {center_info}")

    print(f"\nCluster Distribution:")
    print(df_temp['Segment'].value_counts())

    # ─── Visualization ───
    palette = "Set2" if n_clusters <= 8 else "tab10"

    if len(features) == 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Raw cluster plot
        scatter1 = sns.scatterplot(
            data=df_temp, x=features[0], y=features[1],
            hue='Cluster', palette=palette, s=70, alpha=0.8, ax=ax1
        )
        ax1.set_title(f'K-Means Clusters (K={n_clusters}) - {feature_set_name}', fontsize=13)
        ax1.legend(title='Cluster', bbox_to_anchor=(1.05, 1))

        # Labeled segment plot
        scatter2 = sns.scatterplot(
            data=df_temp, x=features[0], y=features[1],
            hue='Segment', palette='viridis', s=70, alpha=0.8, ax=ax2
        )
        ax2.set_title(f'Customer Segments - {feature_set_name}', fontsize=13)
        ax2.legend(title='Segment', bbox_to_anchor=(1.05, 1))

        plt.tight_layout()
        plt.show()

    elif len(features) == 3:
        # 3D Scatter Plot
        fig = plt.figure(figsize=(16, 7))

        ax1 = fig.add_subplot(121, projection='3d')
        scatter = ax1.scatter(
            df_temp[features[0]], df_temp[features[1]], df_temp[features[2]],
            c=labels, cmap='viridis', s=50, alpha=0.8
        )
        ax1.set_xlabel(features[0], fontsize=10)
        ax1.set_ylabel(features[1], fontsize=10)
        ax1.set_zlabel(features[2], fontsize=10)
        ax1.set_title(f'3D Clusters (K={n_clusters})', fontsize=13)
        fig.colorbar(scatter, ax=ax1, shrink=0.6)

        ax2 = fig.add_subplot(122, projection='3d')
        if 'Segment' in df_temp.columns and 'Spending Score (1-100)' in features:
            segments = df_temp['Segment'].unique()
            colors = plt.cm.viridis(np.linspace(0, 1, len(segments)))
            for seg, color in zip(segments, colors):
                mask = df_temp['Segment'] == seg
                ax2.scatter(
                    df_temp.loc[mask, features[0]],
                    df_temp.loc[mask, features[1]],
                    df_temp.loc[mask, features[2]],
                    label=seg, c=[color], s=50, alpha=0.8
                )
            ax2.legend()
        ax2.set_xlabel(features[0], fontsize=10)
        ax2.set_ylabel(features[1], fontsize=10)
        ax2.set_zlabel(features[2], fontsize=10)
        ax2.set_title('Customer Segments (3D)', fontsize=13)

        plt.tight_layout()
        plt.show()

    # Pairplot for 3+ features
    if len(features) > 2:
        plot_cols = features + ['Segment']
        sns.pairplot(
            df_temp[plot_cols],
            hue='Segment',
            palette='viridis',
            diag_kind='kde',
            plot_kws={'alpha': 0.7, 's': 30}
        )
        plt.suptitle(f'Pairplot - {feature_set_name}', y=1.02, fontsize=14)
        plt.show()

    return df_temp


# ─────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # ─── Elbow Analysis on Income & Spending Score ───
    print("\n" + "=" * 60)
    print("📈 FINDING OPTIMAL K (Elbow Method & Silhouette Score)")
    print("=" * 60)

    features_2d = ['Annual Income (k$)', 'Spending Score (1-100)']
    X_2d = df[features_2d].values
    scaler_2d = StandardScaler()
    X_2d_scaled = scaler_2d.fit_transform(X_2d)
    optimal_k = find_optimal_k(X_2d_scaled, max_k=10, show_plot=True)

    # ─── Cluster on Income vs Spending Score ───
    print("\n" + "=" * 60)
    print("🛒 SEGMENTATION: Income vs Spending Score")
    print("=" * 60)
    df_segmented = apply_kmeans_and_plot(
        df, features_2d, n_clusters=optimal_k,
        feature_set_name="Income vs Spending Score"
    )

    # ─── Cluster on Age vs Spending Score ───
    print("\n" + "=" * 60)
    print("🛒 SEGMENTATION: Age vs Spending Score")
    print("=" * 60)
    features_age_ss = ['Age', 'Spending Score (1-100)']
    X_age_ss = df[features_age_ss].values
    scaler_age_ss = StandardScaler()
    X_age_ss_scaled = scaler_age_ss.fit_transform(X_age_ss)
    optimal_k_age_ss = find_optimal_k(X_age_ss_scaled, max_k=10, show_plot=True)
    df_age_ss = apply_kmeans_and_plot(
        df, features_age_ss, n_clusters=optimal_k_age_ss,
        feature_set_name="Age vs Spending Score"
    )

    # ─── Cluster on Age vs Income ───
    print("\n" + "=" * 60)
    print("🛒 SEGMENTATION: Age vs Income")
    print("=" * 60)
    features_age_inc = ['Age', 'Annual Income (k$)']
    X_age_inc = df[features_age_inc].values
    scaler_age_inc = StandardScaler()
    X_age_inc_scaled = scaler_age_inc.fit_transform(X_age_inc)
    optimal_k_age_inc = find_optimal_k(X_age_inc_scaled, max_k=10, show_plot=True)
    df_age_inc = apply_kmeans_and_plot(
        df, features_age_inc, n_clusters=optimal_k_age_inc,
        feature_set_name="Age vs Income"
    )

    # ─── Cluster on All 3 Features ───
    print("\n" + "=" * 60)
    print("🛒 SEGMENTATION: All Features (Age, Income, Spending Score)")
    print("=" * 60)
    features_3d = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    X_3d = df[features_3d].values
    scaler_3d = StandardScaler()
    X_3d_scaled = scaler_3d.fit_transform(X_3d)
    optimal_k_3d = find_optimal_k(X_3d_scaled, max_k=10, show_plot=True)
    df_3d = apply_kmeans_and_plot(
        df, features_3d, n_clusters=optimal_k_3d,
        feature_set_name="All 3 Features"
    )

    # ─── GENDER-BASED ANALYSIS ───
    print("\n" + "=" * 60)
    print("📊 GENDER DISTRIBUTION ACROSS SEGMENTS")
    print("=" * 60)
    if 'Segment' in df_segmented.columns:
        gender_segment = pd.crosstab(
            df_segmented['Gender'], df_segmented['Segment'],
            margins=True, margins_name='Total'
        )
        print(gender_segment)

        # Plot
        plt.figure(figsize=(10, 6))
        ct = pd.crosstab(df_segmented['Segment'], df_segmented['Gender'])
        ct.plot(kind='bar', stacked=True, colormap='Set2', figsize=(10, 6))
        plt.title('Gender Distribution Across Customer Segments', fontsize=14)
        plt.xlabel('Customer Segment', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=45)
        plt.legend(title='Gender')
        plt.tight_layout()
        plt.show()

    # ─── BUSINESS INSIGHTS ───
    print("\n" + "=" * 60)
    print("💡 BUSINESS INSIGHTS SUMMARY")
    print("=" * 60)

    insights = [
        ("1. Customer Segmentation Strategy",
         "Customers are segmented into spending groups based on income and spending behavior. "
         "This enables targeted marketing campaigns for each group."),
        ("2. Target High Spenders",
         "High Spenders (high income, high spending score) are the most valuable segment. "
         "Loyalty programs and premium product recommendations can maximize revenue from this group."),
        ("3. Engage Medium Spenders",
         "Medium Spenders represent an opportunity for upselling. Personalized offers and "
         "discounts can encourage them to increase their spending."),
        ("4. Convert Low Spenders",
         "Low Spenders may be price-sensitive or new customers. Bundle deals, introductory offers, "
         "and targeted promotions can help move them up the spending ladder."),
        ("5. Age-Based Marketing",
         f"Age clusters show that customers aged {df['Age'].mean():.0f} (average) exhibit diverse spending patterns. "
         "Age-specific marketing (e.g., student discounts, retirement plans) can improve engagement."),
        ("6. Income-Based Pricing",
         f"Income ranges from ${df['Annual Income (k$)'].min():.0f}k to ${df['Annual Income (k$)'].max():.0f}k. "
         "Tiered pricing and flexible payment options can cater to different income segments."),
    ]

    for title, desc in insights:
        print(f"\n{title}")
        print(f"   {desc}")

    print("\n" + "=" * 60)
    print("✅ CUSTOMER SEGMENTATION COMPLETE")
    print("=" * 60)

