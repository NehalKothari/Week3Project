import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("marketing_campaign.csv", sep="\t")
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.shape)
print(df.dtypes)
num_col=df.select_dtypes(include="number").columns
df.dropna(inplace=True)
df.drop(["ID", "Z_CostContact", "Z_Revenue"], axis=1, inplace=True)
df["Age"] = 2026 - df["Year_Birth"]
df.drop("Year_Birth", axis=1, inplace=True)
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"],format="%d-%m-%Y")
df["Total_Spending"] = (
    df["MntWines"]
    + df["MntFruits"]
    + df["MntMeatProducts"]
    + df["MntFishProducts"]
    + df["MntSweetProducts"]
    + df["MntGoldProds"]
)
print(df.head())
print(df.info())
df=pd.get_dummies(df,columns=["Education","Marital_Status"],drop_first=True)
print(df.head())
print(df.info())
print(df.shape)
df.drop("Dt_Customer", axis=1, inplace=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
print(X_scaled.shape)
pca = PCA(n_components=2)
X_pca=pca.fit_transform(X_scaled)
print(X_pca.shape)
print(pca.explained_variance_ratio_)
print("Total Variance:",pca.explained_variance_ratio_.sum())
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0],X_pca[:,1])
plt.title("PCA Projection")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.savefig("elbow_method.png")
plt.show()
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_pca)
    wcss.append(kmeans.inertia_)
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()
for k in range(2,11):
    kmeans = KMeans(n_clusters=k,random_state=42,n_init=10)
    labels = kmeans.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    print(f"K = {k}  Silhouette Score = {score:.4f}")
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_pca)
print(df["Cluster"].value_counts())
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0],X_pca[:,1],c=df["Cluster"],cmap="viridis")
plt.title("Customer Segmentation using K-Means")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster")
plt.savefig("customer_clusters.png")
plt.show()
print(kmeans.cluster_centers_)
cluster_summary = df.groupby("Cluster").mean(numeric_only=True)
print(cluster_summary)
print(df["Cluster"].value_counts())
df.to_csv("Customer_Segmentation_Output.csv", index=False)
print("File Saved Successfully!")