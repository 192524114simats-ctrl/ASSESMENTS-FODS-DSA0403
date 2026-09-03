"""
DSA0403 - Fundamentals of Data Science
Integrated COs and SDG Assignment
Title: House Price Prediction and Property Market Segmentation System
Student: D.Hemasree | Register No: 192524114

Dataset: California Housing Prices
Source: StatLib repository (1990 U.S. Census), redistributed publicly via
        Aurelien Geron's "Hands-On Machine Learning" GitHub repository:
        https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.width", 120)

# =================================================================
# STEP 1: Data Retrieval
# =================================================================
df = pd.read_csv("housing.csv")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nColumn info:")
print(df.dtypes)

# =================================================================
# STEP 2: Data Preprocessing
# =================================================================

# ---- 2a. Missing values ----
print("\nMissing values per column:\n", df.isnull().sum())
# total_bedrooms has missing values -> fill with the median (robust to skew)
df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

# ---- 2b. Inconsistent / invalid data ----
# Remove rows with non-positive rooms/households (physically invalid)
df = df[(df["total_rooms"] > 0) & (df["households"] > 0)]

# ---- 2c. Remove duplicate / redundant records ----
df = df.drop_duplicates()

# ---- 2d. Feature engineering (more meaningful attributes) ----
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]

# ---- 2e. Categorical -> numeric ----
le = LabelEncoder()
df["ocean_proximity_encoded"] = le.fit_transform(df["ocean_proximity"])
print("\nOcean proximity categories:", list(le.classes_))

# ---- 2f. Outlier detection (IQR method) on target variable ----
Q1 = df["median_house_value"].quantile(0.25)
Q3 = df["median_house_value"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outliers = df[(df["median_house_value"] < lower) | (df["median_house_value"] > upper)]
print(f"\nOutliers detected in median_house_value: {len(outliers)} "
      f"({len(outliers)/len(df)*100:.1f}% of records)")
# Cap the well-known $500,001 ceiling-clipped values (a known artifact of this dataset)
df = df[df["median_house_value"] < 500001]

print("\nShape after cleaning:", df.shape)

# =================================================================
# STEP 3: Exploratory Data Analysis (EDA)
# =================================================================
print("\nSummary statistics:\n", df.describe().round(2))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["median_house_value"], bins=40, kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Distribution of House Prices")
sns.histplot(df["total_rooms"].clip(upper=8000), bins=40, kde=True, ax=axes[1], color="seagreen")
axes[1].set_title("Distribution of Total Rooms")
sns.histplot(df["housing_median_age"], bins=30, kde=True, ax=axes[2], color="indianred")
axes[2].set_title("Distribution of Property Age")
plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(y=df["median_house_value"], color="lightblue")
plt.title("Outlier Analysis: House Price")
plt.tight_layout()
plt.savefig("eda_outliers.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(x="ocean_proximity", y="median_house_value", data=df)
plt.title("House Price by Ocean Proximity")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("eda_price_by_category.png", dpi=150)
plt.close()

numeric_cols = ["median_house_value", "median_income", "housing_median_age",
                 "total_rooms", "total_bedrooms", "population", "households",
                 "rooms_per_household", "bedrooms_per_room"]
plt.figure(figsize=(8, 6))
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_correlation.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 5))
plt.scatter(df["median_income"], df["median_house_value"], alpha=0.15, s=10, color="darkblue")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Income vs House Price")
plt.tight_layout()
plt.savefig("eda_income_vs_price.png", dpi=150)
plt.close()

# =================================================================
# STEP 4: Descriptive Statistics
# =================================================================
mean_price = df["median_house_value"].mean()
var_price = df["median_house_value"].var()
cov_price_income = df[["median_house_value", "median_income"]].cov().iloc[0, 1]
corr_price_income = df["median_house_value"].corr(df["median_income"])

print(f"\nMean House Price: {mean_price:.2f}")
print(f"Variance of House Price: {var_price:.2f}")
print(f"Covariance(Price, Income): {cov_price_income:.2f}")
print(f"Correlation(Price, Income): {corr_price_income:.3f}")

corr_with_price = df[numeric_cols].corr()["median_house_value"].sort_values(ascending=False)
print("\nCorrelation of all numeric attributes with house price:\n", corr_with_price)

# =================================================================
# STEP 5: Statistical Inference — 95% Confidence Interval for Mean Price
# =================================================================
n = len(df)
sample_mean = df["median_house_value"].mean()
sample_std = df["median_house_value"].std()
sem = sample_std / np.sqrt(n)
ci_low, ci_high = stats.norm.interval(0.95, loc=sample_mean, scale=sem)
print(f"\n95% Confidence Interval for mean house price: "
      f"({ci_low:.2f}, {ci_high:.2f})")

# =================================================================
# STEP 6: Feature/Target Selection and Train-Test Split
# =================================================================
feature_cols = ["median_income", "housing_median_age", "total_rooms",
                 "total_bedrooms", "population", "households",
                 "rooms_per_household", "bedrooms_per_room",
                 "population_per_household", "ocean_proximity_encoded"]
X = df[feature_cols]
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =================================================================
# STEP 7: Supervised Learning — 3 Regression Models
# =================================================================
lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)
lin_pred = lin_model.predict(X_test_scaled)

knn_model = KNeighborsRegressor(n_neighbors=7)
knn_model.fit(X_train_scaled, y_train)
knn_pred = knn_model.predict(X_test_scaled)

tree_model = DecisionTreeRegressor(max_depth=8, random_state=42)
tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_test)

# =================================================================
# STEP 8: Model Evaluation
# =================================================================
def evaluate(name, y_true, y_pred):
    return {
        "Model": name,
        "MAE": round(mean_absolute_error(y_true, y_pred), 2),
        "MSE": round(mean_squared_error(y_true, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "R2": round(r2_score(y_true, y_pred), 3),
    }

results = pd.DataFrame([
    evaluate("Linear Regression", y_test, lin_pred),
    evaluate("K-Nearest Neighbors", y_test, knn_pred),
    evaluate("Decision Tree", y_test, tree_pred),
])
print("\nModel comparison:\n", results)
best_model_name = results.loc[results["R2"].idxmax(), "Model"]
print(f"\nBest performing model: {best_model_name}")

# Actual vs Predicted plot (best model = Decision Tree, typically)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, pred) in zip(axes, [("Linear Regression", lin_pred),
                                    ("KNN", knn_pred),
                                    ("Decision Tree", tree_pred)]):
    ax.scatter(y_test, pred, alpha=0.15, s=10, color="teal")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_title(f"{name}: Actual vs Predicted")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4.5))
x_pos = np.arange(len(results))
plt.bar(x_pos - 0.2, results["RMSE"], width=0.4, label="RMSE", color="salmon")
plt.bar(x_pos + 0.2, results["MAE"], width=0.4, label="MAE", color="skyblue")
plt.xticks(x_pos, results["Model"])
plt.ylabel("Error")
plt.title("Model Performance Comparison (MAE vs RMSE)")
plt.legend()
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()

# =================================================================
# STEP 9: Unsupervised Learning — K-Means Property Segmentation
# =================================================================
cluster_features = ["total_rooms", "housing_median_age", "median_house_value",
                     "median_income", "rooms_per_household"]
Xc = df[cluster_features]
Xc_scaled = StandardScaler().fit_transform(Xc)

wcss = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    km.fit(Xc_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(6, 4.5))
plt.plot(list(K_range), wcss, marker="o", color="purple")
plt.title("Elbow Method for Optimal K (Property Clustering)")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.tight_layout()
plt.savefig("kmeans_elbow.png", dpi=150)
plt.close()

OPTIMAL_K = 4
kmeans_final = KMeans(n_clusters=OPTIMAL_K, init="k-means++", random_state=42, n_init=10)
df["Cluster"] = kmeans_final.fit_predict(Xc_scaled)

plt.figure(figsize=(6.5, 5))
colors = ["red", "green", "blue", "orange"]
for c in range(OPTIMAL_K):
    subset = df[df["Cluster"] == c]
    plt.scatter(subset["median_income"], subset["median_house_value"],
                s=8, alpha=0.4, c=colors[c], label=f"Cluster {c}")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Property Clusters (K-Means, K=4)")
plt.legend()
plt.tight_layout()
plt.savefig("kmeans_clusters.png", dpi=150)
plt.close()

cluster_summary = df.groupby("Cluster")[cluster_features].mean().round(1)
cluster_counts = df["Cluster"].value_counts().sort_index()
print("\nCluster characteristics (mean values):\n", cluster_summary)
print("\nCluster sizes:\n", cluster_counts)

# =================================================================
# STEP 10: Save outputs
# =================================================================
results.to_csv("model_comparison_results.csv", index=False)
cluster_summary.to_csv("cluster_summary.csv")
df.to_csv("processed_housing_data.csv", index=False)
print("\nAll outputs saved successfully.")
