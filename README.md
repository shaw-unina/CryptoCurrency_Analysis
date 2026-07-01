# CryptoCurrency Analysis

A comprehensive cryptocurrency price analysis and prediction project using machine learning classification models. The project analyzes historical price data for multiple cryptocurrencies (BTC, ETH, XRP, etc.) to predict price movement trends.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Model Performance](#model-performance)
- [How to Run](#how-to-run)
- [Future Work](#future-work)

## Project Overview

This project performs end-to-end analysis of cryptocurrency market data, including:

- **Data Exploration**: Summary statistics, data types, and shape analysis
- **Data Transformation**: DateTime conversion, numeric type enforcement
- **Data Visualization**: Histograms, correlation heatmaps, scatter plots, line plots, and pairplots
- **Outlier Detection**: Using the Interquartile Range (IQR) method
- **Feature Engineering**: Daily Return, Price Range, Price Change, Momentum, and Price Movement
- **Data Balancing**: SMOTE and Random Under-Sampling techniques
- **Hypothesis Testing**: T-tests for price comparisons
- **Model Training**: Logistic Regression, Decision Tree, and Random Forest classifiers
- **Model Evaluation**: Cross-validation, confusion matrices, precision, recall, and F1-score

## Dataset

| Feature | Description |
|---------|-------------|
| **Crypto** | Cryptocurrency symbol (BTC, ETH, XRP, etc.) |
| **Date** | Trading date |
| **Open** | Opening price |
| **High** | Highest price during the trading period |
| **Low** | Lowest price during the trading period |
| **Close** | Closing price |

- **Total Records**: 7,899 entries
- **Cryptocurrencies**: BTC, ETH, XRP, and others
- **Date Range**: 2019 - 2022

## Technologies Used

- **Python 3**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computations
- **Matplotlib** - Basic plotting
- **Seaborn** - Statistical data visualization
- **Scikit-learn** - Machine learning models and metrics
- **Imbalanced-learn** - SMOTE and Random Under-Sampling
- **SciPy** - Statistical hypothesis testing

## Project Structure

```
CryptoCurrency_Analysis/
├── Project_SLDA.ipynb    # Main Jupyter notebook with full analysis
├── README.md             # Project documentation
└── REPORT.md             # Detailed project report
```

## Methodology

### 1. Data Preprocessing
- Converted `Date` column to datetime format
- Ensured numerical columns (`Open`, `Close`, `High`, `Low`) are float64
- Verified no missing values in the dataset

### 2. Feature Engineering
- **Daily_Return**: Percentage change between closing and opening price
- **Price_Range**: Difference between High and Low prices
- **Price_Change**: Absolute difference between Close and Open
- **Momentum**: 3-day closing price difference
- **Price_Movement**: Binary indicator (1 = Up, 0 = Down)

### 3. Outlier Removal
- Applied IQR method (Q1 - 1.5*IQR to Q3 + 1.5*IQR)
- Removed 1,233 outliers from 7,899 records
- Final dataset: 6,666 records

### 4. Data Balancing
- **SMOTE**: Generated synthetic minority class samples (2,958 each)
- **Random Under-Sampling**: Reduced majority class to 2,374 each

### 5. Hypothesis Testing
- **Hypothesis 1**: No significant difference between Open and Close prices (p-value: 0.9980)
- **Hypothesis 2**: No significant difference between High and Low prices (p-value: 0.1024)

### 6. Model Training
- 80-20 Train-Test split
- 5-Fold Cross-Validation
- Models: Logistic Regression, Decision Tree, Random Forest

## Key Findings

1. **Strong Correlation**: All price features (Open, High, Low, Close) are nearly perfectly correlated (~1.0)
2. **Right-Skewed Distribution**: Most cryptocurrencies have low prices; only a few (BTC, ETH) have high prices
3. **Price Stability**: Open and Close prices are not significantly different, indicating minimal intraday movement
4. **Best Model**: Random Forest achieved the highest F1-score (0.8878)
5. **Classification > Regression**: Classification models outperform regression for crypto price trend prediction

## Model Performance

| Model | Cross-Val Accuracy | Precision | Recall | F1-Score |
|-------|-------------------|-----------|--------|----------|
| Logistic Regression | 90.35% | 1.0000 | 0.7863 | 0.8804 |
| Decision Tree | 88.24% | 0.8754 | 0.8711 | 0.8733 |
| **Random Forest** | **89.71%** | **0.8790** | **0.9005** | **0.8896** |

**Best Model**: Random Forest (highest F1-score and best precision-recall balance)

## How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy jupyter
```

### Running the Notebook
```bash
jupyter notebook Project_SLDA.ipynb
```

## Future Work

1. **Deep Learning Integration**: Implement LSTM and Transformer models for better prediction accuracy
2. **Real-time Sentiment Analysis**: Incorporate social media and news sentiment data
3. **On-chain Data**: Use blockchain metrics (transaction volume, wallet activity) for enhanced predictions
4. **Model Interpretability**: Apply SHAP values for feature importance analysis
5. **Multimodal Data Fusion**: Combine price trends, order book data, and economic indicators

## License

This project is for educational and research purposes.

## Author

Nisha Shaw
