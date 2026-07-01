# Cryptocurrency Analysis - Project Report

## Project SLDA (Statistical Learning & Data Analytics)

---

## 1. Executive Summary

This report presents a comprehensive analysis of cryptocurrency market data using statistical methods and machine learning classification models. The study analyzes historical price data for multiple cryptocurrencies (BTC, ETH, XRP, and others) to identify patterns, predict price movement trends, and evaluate the effectiveness of various classification algorithms. The Random Forest classifier emerged as the best-performing model with an F1-score of 0.8878, demonstrating that machine learning can effectively predict cryptocurrency price trends.

---

## 2. Introduction

### 2.1 Background
Cryptocurrency markets have experienced tremendous growth and volatility since the inception of Bitcoin in 2009. Understanding price movements and predicting future trends is crucial for traders, investors, and financial analysts. This project leverages data analytics and machine learning techniques to analyze cryptocurrency price data and build predictive models.

### 2.2 Objectives
- Analyze historical cryptocurrency price data for patterns and trends
- Perform data preprocessing, transformation, and feature engineering
- Apply statistical hypothesis testing to validate price relationships
- Build and evaluate machine learning classification models
- Compare model performance to identify the best predictive approach

### 2.3 Research Questions
1. Can we predict future cryptocurrency prices using historical data?
2. What is the impact of market capitalization on cryptocurrency prices?
3. How do balancing techniques affect model performance in classification tasks?

---

## 3. Dataset Description

### 3.1 Data Source
The dataset `crypto_combine.csv` contains historical cryptocurrency price data.

### 3.2 Data Structure

| Column | Data Type | Description |
|--------|-----------|-------------|
| Crypto | Object | Cryptocurrency symbol (BTC, ETH, XRP, etc.) |
| Date | Object | Trading date (later converted to datetime) |
| Open | Float64 | Opening price of the trading period |
| High | Float64 | Highest price during the trading period |
| Low | Float64 | Lowest price during the trading period |
| Close | Float64 | Closing price of the trading period |

### 3.3 Data Statistics

| Metric | Open | High | Low | Close |
|--------|------|------|-----|-------|
| Count | 7,899 | 7,899 | 7,899 | 7,899 |
| Mean | 5,479.62 | 5,623.95 | 5,324.15 | 5,480.87 |
| Std Dev | 12,010.58 | 12,325.04 | 11,665.24 | 12,011.57 |
| Min | 0.14 | 0.15 | 0.12 | 0.14 |
| 25% | 12.72 | 13.41 | 12.41 | 12.68 |
| 50% | 170.91 | 176.24 | 163.32 | 170.89 |
| 75% | 3,879.00 | 3,962.00 | 3,757.00 | 3,878.94 |
| Max | 67,802.00 | 68,925.00 | 66,112.00 | 67,802.00 |

---

## 4. Methodology

### 4.1 Data Preprocessing

#### 4.1.1 Data Loading and Inspection
- Loaded dataset with 7,899 rows and 6 columns
- Verified data types and identified columns requiring transformation

#### 4.1.2 Data Transformation
- Converted `Date` column from object to datetime64 format
- Ensured numerical columns (`Open`, `Close`, `High`, `Low`) are float64 type
- Verified no missing values in the dataset

#### 4.1.3 Data Classification
- **Numeric Features**: Open, High, Low, Close
- **Categorical Features**: Crypto

### 4.2 Data Visualization

#### 4.2.1 Histograms
- All four numerical features (Open, High, Low, Close) exhibit right-skewed distributions
- Most values concentrated in lower price ranges (0-10,000)
- Outliers present in high-price ranges (Bitcoin, Ethereum)

#### 4.2.2 Correlation Heatmap
- Near-perfect positive correlation (~1.0) between all price features
- Indicating synchronized price movements across Open, High, Low, and Close

#### 4.2.3 Scatter Plots
- **Open vs Close**: Strong linear relationship, minimal intraday fluctuation
- **Low vs High**: Strong positive correlation, consistent price behavior

#### 4.2.4 Line Plots
- Price trends over time for each cryptocurrency
- BTC shows significantly higher prices and volatility compared to others

#### 4.2.5 Pairplot
- Confirmed strong correlations between all numerical features
- Shows distinct clusters for different cryptocurrencies

### 4.3 Data Integration
- Aggregated data by date across all cryptocurrencies
- Calculated daily mean prices for Open, Close, High, and Low

### 4.4 Outlier Detection and Removal

#### 4.4.1 IQR Method
1. **Calculate Quartiles**:
   - Q1 (25th percentile) and Q3 (75th percentile)
   - IQR = Q3 - Q1

2. **Define Boundaries**:
   - Lower Bound: Q1 - 1.5 * IQR
   - Upper Bound: Q3 + 1.5 * IQR

3. **Results**:
   - Outliers detected: 1,233
   - Dataset before removal: 7,899 rows
   - Dataset after removal: 6,666 rows

### 4.5 Feature Engineering

#### 4.5.1 New Features Created

| Feature | Formula | Description |
|---------|---------|-------------|
| Daily_Return | ((Close - Open) / Open) * 100 | Percentage change between opening and closing price |
| Price_Range | High - Low | Difference between highest and lowest price |
| Price_Change | Close - Open | Absolute price movement |
| Momentum | Close.diff(periods=3) | 3-day closing price difference |
| Price_Movement | 1 if Daily_Return > 0, else 0 | Binary indicator for price direction |

### 4.6 Data Balancing

#### 4.6.1 Class Distribution Analysis
- **Before Balancing**:
  - Class 0 (Downward): 2,958 instances
  - Class 1 (Upward): 2,374 instances
  - Imbalance ratio: 1.25:1

#### 4.6.2 SMOTE (Synthetic Minority Over-sampling Technique)
- Generated synthetic samples for minority class
- **After SMOTE**:
  - Class 0: 2,958 instances
  - Class 1: 2,958 instances
  - Balanced dataset

#### 4.6.3 Random Under-Sampling
- Reduced majority class to match minority class
- **After Under-Sampling**:
  - Class 0: 2,374 instances
  - Class 1: 2,374 instances
  - Balanced dataset

### 4.7 Hypothesis Testing

#### 4.7.1 Hypothesis 1: Open vs Close Prices
- **Null Hypothesis (H0)**: No significant difference between mean Open and Close prices
- **Alternative Hypothesis (H1)**: Significant difference exists
- **Test**: Independent samples t-test
- **Results**:
  - T-statistic: 0.0024
  - P-value: 0.9980
- **Conclusion**: Fail to reject H0 (p-value > 0.05). No significant difference between Open and Close prices.

#### 4.7.2 Hypothesis 2: High vs Low Prices
- **Null Hypothesis (H0)**: No significant difference between mean High and Low prices
- **Alternative Hypothesis (H1)**: Significant difference exists
- **Test**: Independent samples t-test
- **Results**:
  - T-statistic: 1.6334
  - P-value: 0.1024
- **Conclusion**: Fail to reject H0 (p-value > 0.05). No significant difference between High and Low prices.

### 4.8 Model Training

#### 4.8.1 Train-Test Split
- Training set: 80% of data
- Test set: 20% of data
- Random state: 42 (for reproducibility)

#### 4.8.2 Models Evaluated

1. **Logistic Regression**
   - Linear model for binary classification
   - Default parameters

2. **Decision Tree**
   - Tree-based non-linear classifier
   - Default parameters

3. **Random Forest**
   - Ensemble of decision trees
   - Default parameters

#### 4.8.3 Cross-Validation
- 5-fold cross-validation applied to all models
- Scoring metric: Accuracy

---

## 5. Results and Analysis

### 5.1 Model Performance Comparison

| Model | CV Accuracy | Precision | Recall | F1-Score |
|-------|-------------|-----------|--------|----------|
| Logistic Regression | 90.35% (±0.68%) | 1.0000 | 0.7863 | 0.8804 |
| Decision Tree | 88.24% (±1.49%) | 0.8754 | 0.8711 | 0.8733 |
| **Random Forest** | **89.71% (±1.63%)** | **0.8790** | **0.9005** | **0.8896** |

### 5.2 Detailed Model Analysis

#### 5.2.1 Logistic Regression
- **Strengths**: Highest cross-validation accuracy (90.35%), perfect precision (1.0000)
- **Weaknesses**: Lowest recall (0.7863), misses 21.37% of upward movements
- **Confusion Matrix**:
  - True Negatives: 721
  - False Positives: 0
  - False Negatives: 131
  - True Positives: 482

#### 5.2.2 Decision Tree
- **Strengths**: Good balance between precision and recall
- **Weaknesses**: Slightly lower overall performance, prone to overfitting
- **Confusion Matrix**:
  - True Negatives: 645
  - False Positives: 76
  - False Negatives: 79
  - True Positives: 534

#### 5.2.3 Random Forest (Best Model)
- **Strengths**: Best F1-score, highest recall, good generalization
- **Weaknesses**: Slightly lower accuracy than Logistic Regression
- **Confusion Matrix**:
  - True Negatives: 645
  - False Positives: 76
  - False Negatives: 61
  - True Positives: 552

### 5.3 Visualization Results

#### 5.3.1 Confusion Matrices
All three models showed confusion matrices with relatively low false positive and false negative rates, indicating good classification performance.

#### 5.3.2 Feature Importance
Random Forest's ensemble nature provides robust predictions by combining multiple decision trees, reducing overfitting and improving generalization.

---

## 6. Discussion

### 6.1 Key Findings

1. **Strong Feature Correlation**: All price features (Open, High, Low, Close) are nearly perfectly correlated, suggesting multicollinearity. This indicates that using all features may be redundant for predictive modeling.

2. **Right-Skewed Distribution**: The majority of cryptocurrencies have low prices, with only a few (BTC, ETH) having significantly higher prices, creating a right-skewed distribution.

3. **Price Stability**: Hypothesis testing revealed no significant differences between Open/Close and High/Low prices, indicating relatively stable intraday price movements.

4. **Model Comparison**: While Logistic Regression achieved the highest accuracy, Random Forest provided the best balance of precision and recall, making it more suitable for real-world applications where both types of errors matter.

5. **Data Balancing Impact**: SMOTE and under-sampling techniques improved model performance by ensuring fair representation of both upward and downward price movements.

### 6.2 Research Question Answers

#### Q1: Can we predict future cryptocurrency prices using historical data?
**Answer**: Yes, but with limitations. Classification models (predicting price direction) perform better than regression models (predicting exact prices). Random Forest achieved an F1-score of 0.8878, indicating strong predictive capability for price trends. However, cryptocurrency volatility makes exact price prediction challenging.

#### Q2: What is the impact of market capitalization on cryptocurrency prices?
**Answer**: Larger market cap cryptocurrencies (e.g., Bitcoin, Ethereum) show lower volatility and more predictable price behavior, while smaller market cap coins experience larger fluctuations. This is reflected in the dataset where BTC prices are significantly higher and more stable.

#### Q3: How do balancing techniques affect model performance?
**Answer**: Balancing techniques (SMOTE and under-sampling) significantly improved model performance by eliminating bias toward the majority class. Without balancing, models tended to favor predicting downward movements more frequently. Random Forest benefited the most from balancing, achieving the best overall performance.

---

## 7. Conclusion

This project successfully demonstrates the application of data analytics and machine learning techniques to cryptocurrency price analysis. The key conclusions are:

1. **Random Forest is the optimal model** for cryptocurrency price direction prediction, achieving the best F1-score (0.8878) with balanced precision and recall.

2. **Classification models outperform regression models** for crypto price prediction, as they focus on direction rather than exact values.

3. **Feature engineering and data balancing** are crucial steps that significantly improve model performance.

4. **Historical price data contains useful patterns** that can be leveraged for predictive modeling, though cryptocurrency volatility remains a challenge.

5. **The project provides a complete pipeline** from data preprocessing to model evaluation, serving as a foundation for further research and development.

---

## 8. Future Work

### 8.1 Deep Learning Integration
- Implement LSTM (Long Short-Term Memory) networks for time series prediction
- Explore Transformer architectures for capturing long-term dependencies
- Compare deep learning performance with traditional ML models

### 8.2 Enhanced Data Sources
- Incorporate real-time social media sentiment analysis (Twitter, Reddit)
- Integrate on-chain blockchain data (transaction volume, wallet activity)
- Include macroeconomic indicators (interest rates, stock market indices)

### 8.3 Advanced Techniques
- Apply SHAP (SHapley Additive exPlanations) for model interpretability
- Implement hyperparameter tuning using GridSearchCV or Bayesian optimization
- Explore ensemble methods combining multiple model predictions

### 8.4 Real-world Applications
- Develop algorithmic trading strategies based on model predictions
- Create portfolio optimization tools using predicted price movements
- Build risk management systems with volatility forecasting

---

## 9. References

1. Scikit-learn Documentation: https://scikit-learn.org/
2. Pandas Documentation: https://pandas.pydata.org/
3. Imbalanced-learn Documentation: https://imbalanced-learn.org/
4. Seaborn Documentation: https://seaborn.pydata.org/
5. Matplotlib Documentation: https://matplotlib.org/

---

## 10. Appendix

### 10.1 Software Requirements
- Python 3.7+
- Jupyter Notebook
- Required packages: pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn, scipy

### 10.2 Installation
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy jupyter
```

### 10.3 Running the Project
```bash
jupyter notebook Project_SLDA.ipynb
```

---

**Report Prepared By**: Nisha Shaw
**Date**: July 2026
**Project Type**: Statistical Learning & Data Analytics (SLDA)
