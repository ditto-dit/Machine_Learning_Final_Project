 # 🥦 SmartFood: A Recommender System for Healthy & Cost-Effective Foods

> **Course:** Machine Learning
> **Team:** Bilwa Khaparde, Kai Yang, Linh Tran, Rifa Safeer Shah, Sangita Poudel

---

## 📌 Project Overview

Diets high in ultra-processed foods have been linked to over 30 health conditions — including obesity, diabetes, and cardiovascular disease. Yet for many consumers, identifying how processed a food product actually is remains difficult due to confusing labels and misleading marketing. Healthier options are also frequently perceived as more expensive, creating a **health vs. cost dilemma** that pushes shoppers toward cheaper, more harmful choices.

**SmartFood** tackles this problem with a two-part system:

1. **A food processing level classifier** — automatically labels each food item (0 to 3) based on its nutritional profile using machine learning
2. **A content-based recommender system** — suggests healthier and/or cheaper substitutes within the same food category, helping consumers make better dietary choices without breaking their budget

---

## 🎯 Project Objectives

- Classify food products by their level of processing (0 = unprocessed → 3 = ultra-processed)
- Recommend substitutes that are lower in processing level and/or lower in price per calorie
- Ensure all recommendations stay within the same food category for relevance
- Empower consumers to balance nutrition and cost simultaneously

---

## 🗂️ Repository Structure

```
smartfood-recommender/
│
├── data/
│   ├── Project_Data.csv              # Full dataset (21,408 food products)
│   └── df2_recommendations.csv       # Recommender output (21,089 substitute pairings)
│
├── code/
│   └── Codes.ipynb                   # Full analysis, modeling, and recommender code
│
├── slides/
│   └── Slides.pdf
│
├── report/
│   └── Project_Report.pdf
│
└── README.md
```

---

## 📊 Dataset

### Source
Grocery product data scraped from **Target**, **Whole Foods**, and **Walmart** — three major U.S. retailers covering a wide range of food categories and price points.

### Scale
- **21,408 rows** (food products)
- **21 columns** (features)

### Features

| Type | Features |
|---|---|
| **Categorical** | Store (`Target`, `WholeFoods`, `Walmart`), Category (e.g., `baby-food`, `snacks`, `cheese`, `bread`) |
| **Numerical** | Price, Price per Calorie, Package Weight, Protein, Fat, Carbohydrate, Sugar, Fiber, Calcium, Iron, Sodium, Vitamin C, Cholesterol, Fatty Acids, Vitamin A |
| **Target Variable** | `fp_level` — Food Processing Level (0, 1, 2, or 3) |

### Food Processing Level Scale

| Level | Category | Examples |
|---|---|---|
| 0 | Unprocessed / Minimally Processed | Fresh fruits, vegetables, raw grains |
| 1 | Processed Culinary Ingredients | Oils, salts, sugars |
| 2 | Processed Foods | Canned vegetables, cheese |
| 3 | Ultra-Processed Foods | Packaged snacks, frozen meals, soft drinks |

---

## 🔍 Exploratory Data Analysis — Key Findings

- The **vast majority of products (~16,000+) are Level 3** (ultra-processed), revealing just how dominant heavily processed products are on grocery store shelves
- **Whole Foods stocks more minimally processed items**, while Target and Walmart carry a mix across all levels
- **Snacks, frozen foods, and ready-to-eat meals** are consistently the most highly processed categories
- **Baby food shows a wide variance** in processing levels — some items are completely natural while others contain additives, suggesting parents should check labels carefully
- **Strongest nutrient correlations with processing level**: Fatty Acids, Carbohydrates, and Sugar — meaning the higher these values, the more likely the product is ultra-processed

---

## 🛠️ Tools & Technologies

| Tool / Library | Purpose |
|---|---|
| **Python** | Core programming language |
| **Pandas & NumPy** | Data cleaning, feature engineering, manipulation |
| **Scikit-learn** | Random Forest classifier, preprocessing, train-test split, Grid Search CV |
| **XGBoost** | Gradient boosting classifier |
| **LightGBM** | Fast gradient boosting classifier |
| **Cosine Similarity** (Scikit-learn) | Nutritional profile similarity for recommender |
| **Euclidean Distance** | Price similarity for recommender |
| **Matplotlib & Seaborn** | EDA visualizations (bar charts, box plots, correlation heatmap) |

---

## 🤖 Part 1: Food Processing Level Classifier

### Goal
Automatically label each food item with its processing level (0–3) based on its nutritional content and store/category metadata — enabling the recommender to identify healthier alternatives.

### Preprocessing Steps
1. Handle missing values
2. Encode categorical variables (Store, Category) via label encoding
3. Scale numerical features
4. Stratified train-test split to preserve class distribution given class imbalance

### Models Trained & Results

| Model | Validation Accuracy | Test Accuracy | F1-Score (Val) | Cohen's Kappa (Val) |
|---|---|---|---|---|
| **Random Forest** | 96.0% | 95.4% | 0.9580 | 0.8852 |
| **XGBoost** | 95.7% | **96.5%** | — | — |
| **LightGBM** | 96.1% | **96.9%** | — | — |

**Best tuned Random Forest** (via Grid Search CV, max depth = 14, max features = 10):

| Metric | Value |
|---|---|
| Accuracy | 93.9% |
| F1-Score | 0.9362 |
| Cohen's Kappa | 0.8157 |

> **Cohen's Kappa** measures how much better the model performs than random chance. A score of 0.82 indicates strong agreement between predicted and actual labels — well above what random guessing would produce.

**Why Random Forest?** It handles large datasets and mixed feature types efficiently, is robust to overfitting via bagging (bootstrap aggregating), works well with class imbalance, and supports parallel training for speed.

---

## 🛒 Part 2: Recommender System

### Goal
For any food product a consumer selects, suggest up to 5 substitutes that are within the same category, cost the same or less per calorie, and are equal or lower in processing level.

### How It Works — Step by Step

**Step 1 — Limit Search Space**
Only items from the **same food category** are considered (e.g., snacks → snacks, cheese → cheese), ensuring relevance.

**Step 2 — Find Nutritional Similarity**
Candidate substitutes are ranked by **cosine similarity** on their full nutritional profile (protein, fat, carbs, sugar, fiber, vitamins, minerals). The top 5 most nutritionally similar items are selected.

**Step 3 — Re-sort by Processing Level and Price**
The top 5 candidates are re-ranked to prioritize:
- **Lower food processing level** (healthier first)
- **Lower or equal price per calorie** (more affordable first)

**Step 4 — Default Fallback**
If no substitute meets all criteria, the system selects the best available alternative from the same category.

### Recommendation Output File
`df2_recommendations.csv` contains **21,089 substitute pairings** — each original product matched with its recommended substitute, along with similarity scores, processing levels, and price per calorie for both items.

---

## 📈 Key Results & Insights

### Recommender Performance Summary

| Metric | Result |
|---|---|
| Recommendations with a lower-priced substitute | **99.6%** |
| Recommendations with a healthier (lower processing) substitute | **17.5%** |
| Recommendations that were both healthier and cheaper | **17.2%** |

### Example 1: Substituting "Little Debbie Honey Buns (9ct, 21.25oz)"
The top 5 substitutes included Little Debbie Frosted Mini Donuts, Great Value Honey Buns, Freshness Guaranteed Cherry Pie, and Great Value Mini Honey Buns — all from the `cakes` category, all at Level 3, with **similarity scores above 0.98** and comparable or lower price per calorie.

### Example 2: Substituting "Plant-Based Cheddar Cheese (8oz)"
The top recommendation was **Belgioioso Mascarpone Italian Sweet Cream Cheese** at **Level 0** (unprocessed) — a meaningful health improvement. Other suggestions included cream cheese and non-dairy mozzarella, all within the `cheese` category with similarity scores above 0.98 and competitive pricing.

### What This Means
- The system reliably finds cost-effective alternatives — nearly every product has a cheaper comparable option already on shelves
- 1 in 6 recommendations successfully identifies a meaningfully healthier substitute
- The dual optimization (health + cost) makes this practical for budget-conscious shoppers, not just health enthusiasts

---

## 🔮 Future Scope

- **Inventory Management** — Integrate real-time stock data to suggest substitutes for out-of-stock items, preventing lost sales and reducing customer frustration
- **Demand Forecasting** — Analyze recommendation trends to help retailers predict demand and optimize inventory levels
- **Personalized Shopping** — Tailor recommendations based on individual dietary preferences, past purchases, and budget constraints
- **Dynamic Pricing** — Adjust recommendations in real time based on current promotions and price changes
- **Grocery Delivery Integration** — Embed the recommender into delivery platforms for seamless in-cart substitutions
- **Voice / Chatbot Interface** — Allow users to ask for substitutes conversationally

---

## ▶️ How to Run

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn
   ```
3. Place `Project_Data.csv` in the `data/` folder
4. Open and run `code/Codes.ipynb` top to bottom

The notebook is organized into three sections:
- **Section 1** — Exploratory Data Analysis
- **Section 2** — Food Processing Level Classifier (Random Forest, XGBoost, LightGBM)
- **Section 3** — Recommender System (cosine similarity + price-per-calorie filtering)
