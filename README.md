# Week3Project
# Customer Segmentation using PCA and K-Means Clustering

## Project Overview

This project performs **Customer Segmentation** using **Unsupervised Machine Learning**. The objective is to group customers based on their purchasing behavior, income, demographics, and shopping habits without using any target variable.

The project uses **Principal Component Analysis (PCA)** for dimensionality reduction and **K-Means Clustering** to identify meaningful customer groups.

---

## Objectives

- Clean and preprocess customer data.
- Handle missing values.
- Perform feature engineering.
- Encode categorical variables.
- Standardize the dataset.
- Reduce dimensionality using PCA.
- Determine the optimal number of clusters using the Elbow Method and Silhouette Score.
- Segment customers using K-Means Clustering.
- Visualize customer clusters.
- Generate business insights from the clusters.

---

## Dataset

**Dataset:** Customer Personality Analysis

The dataset contains customer demographic information, income, purchasing behavior, campaign responses, and spending across different product categories.

Main features include:

- Age
- Income
- Education
- Marital Status
- Number of Children
- Customer Recency
- Product Spending
- Web Purchases
- Store Purchases
- Campaign Acceptance

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Machine Learning Workflow

### 1. Data Loading

- Import dataset
- Explore dataset structure

### 2. Data Cleaning

- Handle missing values
- Remove unnecessary columns
- Convert date column
- Create new features

### 3. Feature Engineering

- Age
- Total Spending
- Customer Tenure

### 4. Encoding

- One-Hot Encoding for categorical features

### 5. Feature Scaling

- StandardScaler

### 6. Dimensionality Reduction

- Principal Component Analysis (PCA)

### 7. Cluster Selection

- Elbow Method
- Silhouette Score

### 8. Model Building

- K-Means Clustering

### 9. Visualization

- PCA Scatter Plot
- Customer Cluster Visualization

### 10. Business Interpretation

- Customer Personas
- Marketing Insights

---

## Results

- Successfully reduced high-dimensional customer data using PCA.
- Determined the optimal number of clusters using the Elbow Method and Silhouette Score.
- Segmented customers into meaningful groups.
- Visualized customer clusters in a two-dimensional space.
- Generated actionable customer insights for targeted marketing strategies.

---

## Project Structure

```
Customer-Segmentation/
│
├── marketing_campaign.csv
├── main.py
├── Customer_Segmentation_Output.csv
├── customer_clusters.png
├── README.md
├── requirements.txt
└── report
```

---

## Output

The project generates:

- Customer cluster visualization
- Cluster labels for every customer
- Segmented customer dataset
- Business insights

---

## Business Applications

Customer segmentation helps businesses to:

- Identify high-value customers
- Create personalized marketing campaigns
- Improve customer retention
- Increase sales through targeted promotions
- Understand customer purchasing behavior

---

## Future Improvements

- Use PCA while retaining 95% variance for clustering.
- Compare K-Means with DBSCAN and Hierarchical Clustering.
- Build an interactive dashboard using Streamlit.
- Deploy the project as a web application.

---

## How to Run

### Clone Repository

```bash
git clone https://github.com/yourusername/Week3Project.git
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python main.py
```

---

## Sample Output

- PCA Visualization
- Elbow Method Graph
- Customer Cluster Plot
- Cluster Summary Table

---

## Author

**Nehal Kothari**

B.Tech CSE (AI)

Machine Learning | Data Science | Artificial Intelligence Enthusiast

---
