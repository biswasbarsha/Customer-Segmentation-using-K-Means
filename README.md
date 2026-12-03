# Retail Customer Segmentation (K-Means)

This project groups 303 retail customers into segments using K-Means clustering in scikit-learn. The idea is to find clear shopping patterns so a retail team can tailor promotions instead of sending the same offer to everyone.

## Features
- `Age`
- `Annual_Income_k` (annual income in thousands)
- `Spending_Score` (1 to 100)
- `Store_Visits_Per_Month`

`Customer_ID` was dropped since it is just an ID number and would mess up the distance calculations.

## Approach
1. Checked for missing values, duplicates, and feature distributions. The columns have mild right skew (+0.22 to +0.61) and 3 outlier rows out of 303.
2. Scaled all four features using `StandardScaler` so columns with larger ranges (income and spending score) would not overpower age and monthly store visits.
3. Tested K values from 2 to 10 (`init="k-means++"`, `n_init=10`) and reviewed both the Elbow Method and Silhouette Score.
4. Went with **K = 4** (Inertia: 504.23, Silhouette Score: 0.2872). It sits near the elbow and cleanly separates high-income low-spenders from regular big spenders, which is more practical than fewer, broader clusters.

## Final Clusters (K = 4)

| Cluster | Customers | Avg Age | Avg Income (k) | Avg Spending Score | Visits / Month | Group |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 89 (29.4%) | 44.51 | 28.77 | 29.39 | 2.25 | Older budget shoppers |
| 1 | 96 (31.7%) | 39.53 | 72.37 | 74.71 | 5.33 | Frequent high spenders |
| 2 | 87 (28.7%) | 31.00 | 33.33 | 33.62 | 2.74 | Younger budget shoppers |
| 3 | 31 (10.2%) | 38.77 | 91.53 | 24.86 | 1.48 | High-income, low spenders |

## Notes and Limitations
- Because the features had slight skew, I also checked `RobustScaler` (0.2479) and `PowerTransformer` (0.2778) at K = 4. `StandardScaler` still gave the best Silhouette Score (0.2872).
- K-Means forces every row into a cluster, including the 3 unusual customers. On a noisier real-world dataset, DBSCAN or Gaussian Mixture Models (GMM) would handle outliers better.

## Tools Used
Python, pandas, NumPy, matplotlib, scikit-learn
