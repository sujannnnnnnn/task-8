# ================================================
# K-Means Clustering on Mall Customers Dataset
# ================================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# -------------------------------------------------
# 2. Load Dataset
df = pd.read_csv("Mall-Customers.csv")   # <-- Make sure the file is in the same folder
print("Dataset shape:", df.shape)
print(df.head())

# -------------------------------------------------
# 3. Select Features for Clustering
# Common choice: Annual Income & Spending Score
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Optional: Scale the features for better clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------
# 4. Elbow Method to find optimal K
inertia = []
K_range = range(1, 11)  # Test K from 1 to 10

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)  # Sum of squared distances

# Plot Elbow Curve
plt.figure(figsize=(6,4))
plt.plot(K_range, inertia, 'bo-')
plt.xlabel('Number of clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal K')
plt.grid(True)
plt.show()

# -------------------------------------------------
# 5. Fit K-Means with Optimal K (Choose K from Elbow curve, e.g., K=5)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

# Add cluster labels to the dataset
df['Cluster'] = y_kmeans

print("\nCluster centers (scaled):")
print(kmeans.cluster_centers_)
print("\nFirst few rows with cluster labels:")
print(df.head())

# -------------------------------------------------
# 6. Visualize Clusters (2D)
plt.figure(figsize=(7,5))
colors = ['red', 'blue', 'green', 'purple', 'orange']

for i in range(optimal_k):
    plt.scatter(
        X_scaled[y_kmeans == i, 0],
        X_scaled[y_kmeans == i, 1],
        s=60,
        c=colors[i],
        label=f'Cluster {i}'
    )

# Plot cluster centers
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    c='yellow',
    edgecolors='black',
    marker='*',
    label='Centroids'
)

plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.legend()
plt.title('Customer Segments by K-Means')
plt.show()

# -------------------------------------------------
# 7. Evaluate Clustering
sil_score = silhouette_score(X_scaled, y_kmeans)
print(f"\nSilhouette Score for K={optimal_k}: {sil_score:.3f}")

# -------------------------------------------------
# 8. Optional: PCA for high-dimensional visualization
# (If you select more than 2 features for clustering)
if X.shape[1] > 2:
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(7,5))
    for i in range(optimal_k):
        plt.scatter(
            X_pca[y_kmeans == i, 0],
            X_pca[y_kmeans == i, 1],
            s=60,
            c=colors[i],
            label=f'Cluster {i}'
        )
    plt.scatter(
        kmeans.cluster_centers_[:,0],
        kmeans.cluster_centers_[:,1],
        s=200,
        c='yellow',
        edgecolors='black',
        marker='*',
        label='Centroids'
    )
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.legend()
    plt.title('Clusters Visualized after PCA')
    plt.show()
