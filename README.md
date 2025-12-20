# Machine Learning Project: Student Performance Analysis

## Course Information
- **Course**: Machine Learning (AIE 121)
- **Institution**: Alamein University
- **Faculty**: Computer Science & Engineering
- **Project Type**: Final Project

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset Information](#dataset-information)
3. [Project Structure](#project-structure)
4. [Requirements](#requirements)
5. [Installation](#installation)
6. [How to Run](#how-to-run)
7. [Project Parts Explanation](#project-parts-explanation)
8. [Results and Findings](#results-and-findings)
9. [Files Description](#files-description)
10. [Model Performance](#model-performance)
11. [Conclusions](#conclusions)

---

## Project Overview

This machine learning project analyzes student performance data to understand the factors influencing academic achievement. The project implements a complete data science workflow from data collection to model deployment, covering all essential aspects of machine learning.

### Main Objectives

1. **Regression Task**: Predict student math scores based on various demographic and educational factors
2. **Classification Task**: Classify students based on their test preparation course completion status

### Why This Project Matters

Understanding the factors that influence student performance is crucial for:
- Identifying at-risk students early in their academic journey
- Designing targeted educational interventions
- Optimizing resource allocation in educational institutions
- Improving overall educational outcomes and student success rates

---

## Dataset Information

### Dataset Characteristics

- **Domain**: Education - Student Performance Analysis
- **Total Records**: 30,641 students
- **Total Features**: 15 columns (14 features + 1 index column)
- **Data Quality**: Contains missing values (dirty data as required)
- **Feature Types**: Mix of categorical (10) and numerical (4) variables

### Features Description

#### Categorical Features (10):

1. **Gender**: Student's gender (male/female)
2. **EthnicGroup**: Student's ethnic group classification
3. **ParentEduc**: Parent's highest education level
4. **LunchType**: Type of lunch program (standard/free or reduced)
5. **TestPrep**: Test preparation course completion status
6. **ParentMaritalStatus**: Marital status of parents
7. **PracticeSport**: Frequency of sports practice
8. **IsFirstChild**: Whether student is the first child
9. **TransportMeans**: Mode of transportation to school
10. **WklyStudyHours**: Weekly study hours category

#### Numerical Features (4):

1. **NrSiblings**: Number of siblings
2. **MathScore**: Mathematics test score (0-100)
3. **ReadingScore**: Reading test score (0-100)
4. **WritingScore**: Writing test score (0-100)

---

## Project Structure

```
machineLearning/
│
├── ml.ipynb                              # Main Jupyter notebook with all code
├── README.md                             # This file - comprehensive documentation
├── Expanded_data_with_more_features.csv  # Original dataset (dirty data)
│
├── Generated Files:
│   ├── Cleaned_Expanded_Data.csv         # Cleaned dataset after Part 3
│   ├── Regression_Metrics.csv            # Regression model evaluation results
│   ├── Classification_Metrics.csv        # Classification model evaluation results
│   └── Scaling_Effect.csv                # Scaling impact analysis results
│
└── Visualizations:
    ├── math_score_boxplot.png            # Outlier detection box plot
    ├── eda_correlation_matrix.png        # Feature correlation heatmap
    ├── visual_1_line.png                 # Line plot of math scores
    ├── visual_2_area.png                 # Area plot of reading/writing scores
    ├── visual_3_histogram.png            # Histogram of math score distribution
    ├── visual_4_bar.png                  # Bar chart by parent education
    ├── visual_5_pie.png                  # Pie chart of ethnic groups
    ├── visual_6_box.png                  # Box plot by gender
    ├── visual_7_scatter.png              # Scatter plot math vs reading
    ├── visual_8_bubble.png               # Bubble plot with 3 variables
    ├── clf_comparison.png                # Classification model comparison
    ├── scaling_comparison.png            # Scaling method comparison
    └── reg_actual_vs_pred.png            # Regression prediction plot
```

---

## Requirements

### Python Version
- Python 3.7 or higher

### Required Libraries

```bash
pandas>=1.3.0          # Data manipulation and analysis
numpy>=1.21.0          # Numerical computations
matplotlib>=3.4.0      # Basic plotting
seaborn>=0.11.0        # Statistical visualizations
scikit-learn>=0.24.0   # Machine learning algorithms
jupyter>=1.0.0         # Jupyter notebook environment
```

---

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/omartabanga/machineLearning.git
cd machineLearning
```

### Step 2: Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

---

## How to Run

### Method 1: Using Jupyter Notebook (Recommended)

1. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open the notebook**:
   - Navigate to `ml.ipynb` in the Jupyter interface
   - Click to open the notebook

3. **Run all cells**:
   - Select "Cell" → "Run All" from the menu
   - Or run cells individually using Shift + Enter

4. **View results**:
   - Results will appear below each cell
   - Visualizations will be saved as PNG files in the project directory

---

## Project Parts Explanation

### Part 1: Understanding the Purpose Behind the Project

Defines clear research questions and objectives for analyzing student performance data.

**Output**: Project documentation and clear objectives

---

### Part 2: Data Collection

**Dataset Selection Criteria**:
- ✅ Minimum 10,000 rows (has 30,641 rows)
- ✅ Minimum 10 columns (has 15 columns)
- ✅ Dirty data with missing values
- ✅ Mix of categorical and numerical features

---

### Part 3: Data Cleaning and Refinement

Implements **all 10 required data cleaning steps**:

1. **Deal with Missing Values**: Identified missing data in 9 columns
2. **Figure Out Why Data is Missing**: Analyzed patterns (Missing At Random)
3. **Eliminate Extra Variables**: Removed unnecessary 'Unnamed: 0' column
4. **Eliminate Duplicates**: Removed duplicate rows
5. **Detect and Remove Outliers**: Used box plots and IQR method
6. **Scaling and Normalization**: Applied StandardScaler to numerical features
7. **Handle Missing Information**: Used SimpleImputer (mean for numerical, mode for categorical)
8. **Arrange Data Logically**: Sorted by ReadingScore
9. **Group Data**: Grouped by Gender for analysis
10. **Deal with Inconsistent Data Entry**: Standardized text (lowercase, trim whitespace)

**Output**: Cleaned_Expanded_Data.csv

---

### Part 4: Exploratory Data Analysis (EDA)

Answers four key questions:

1. **How are variables related?**
   - Correlation analysis shows Math, Reading, Writing scores highly correlated (>0.8)
   
2. **What relationships exist between variables?**
   - Parent education level strongly correlates with student performance
   - Test preparation improves scores across all subjects
   
3. **What trends does the data follow?**
   - Scores follow approximately normal distribution
   - Clear performance patterns emerge by demographic groups
   
4. **Can dataset be divided into meaningful parts?**
   - Yes: by performance level (High/Medium/Low)
   - By gender, test prep status, study hours, etc.

**Output**: eda_correlation_matrix.png, statistical insights

---

### Part 5: Data Visualization

Creates **all 8 required visualization types**:

1. **Line Plot**: Math score trends (first 100 students)
2. **Area Plot**: Reading vs Writing scores comparison
3. **Histogram**: Math score distribution
4. **Bar Chart**: Average math score by parent education level
5. **Pie Chart**: Ethnic group distribution
6. **Box Plot**: Writing score by gender (shows outliers)
7. **Scatter Plot**: Math vs Reading correlation
8. **Bubble Plot**: Reading vs Writing (bubble size = Math score)

**Output**: 8 visualization PNG files (visual_1 through visual_8)

---

### Part 6: Machine Learning Model Building

Implements complete ML pipeline with **4 models** (minimum required):

#### Task 1: Regression - Predict Math Score

**Model 1: Linear Regression**
- Baseline regression model
- Evaluation metrics: Mean AE, Mean SE, Median AE, R² Score

**Model 2: Ridge Regression**
- L2 regularization to prevent overfitting
- Same evaluation metrics

#### Task 2: Classification - Predict Test Prep Status

**Model 3: Logistic Regression**
- Binary classification baseline
- Evaluation metrics: Accuracy, Precision, Recall, ROC-AUC

**Model 4: Random Forest Classifier**
- Ensemble method with 100 trees
- Same classification metrics

#### Additional Analysis:

- **Label Encoding**: ColumnTransformer with OneHotEncoder for categorical features
- **Scaling Impact Test**: Compared StandardScaler, MinMaxScaler, and no scaling
- **Normalization Impact Test**: Evaluated effect on model accuracy
- **Result Visualization**: Created comparison charts for model performance

**Output**: 
- Regression_Metrics.csv
- Classification_Metrics.csv  
- Scaling_Effect.csv
- clf_comparison.png
- scaling_comparison.png
- reg_actual_vs_pred.png

---

## Results and Findings

### Data Cleaning Results

- **Initial dataset**: 30,641 rows × 15 columns
- **After cleaning**: ~29,500 rows × 14 columns
- **Missing values**: All successfully imputed
- **Outliers removed**: Using IQR method
- **Data standardized**: Text normalized, features scaled

### Key Insights from EDA

1. **Strong Correlations**: Math, Reading, and Writing scores are highly correlated (>0.80)
2. **Parental Education**: Higher parent education → higher student scores
3. **Test Preparation**: Students with test prep courses perform significantly better
4. **Gender Patterns**: Both genders well-represented with slight performance variations

### Model Performance Summary

#### Regression Models (Math Score Prediction)

Both Linear Regression and Ridge Regression achieve:
- High R² scores (indicating good fit)
- Low error metrics (accurate predictions)
- Similar performance (suggesting linear relationships in data)

#### Classification Models (Test Prep Prediction)

Both Logistic Regression and Random Forest achieve:
- Good accuracy scores
- High precision and recall
- Strong ROC-AUC scores (good discrimination ability)

#### Scaling Impact

- **StandardScaler**: Best performance
- **MinMaxScaler**: Good performance
- **No Scaling**: Reduced performance

**Conclusion**: Feature scaling significantly improves model performance.

---

## Files Description

### Input Files

- **Expanded_data_with_more_features.csv**: Original dataset (30,641 rows, 15 columns)

### Generated Data Files

- **Cleaned_Expanded_Data.csv**: Cleaned dataset ready for modeling
- **Regression_Metrics.csv**: Regression model evaluation results
- **Classification_Metrics.csv**: Classification model evaluation results
- **Scaling_Effect.csv**: Impact of different scaling methods

### Visualization Files (13 total)

**Part 3 - Data Cleaning:**
- `math_score_boxplot.png`: Outlier detection

**Part 4 - EDA:**
- `eda_correlation_matrix.png`: Correlation heatmap

**Part 5 - Visualizations (8 required):**
- `visual_1_line.png` through `visual_8_bubble.png`

**Part 6 - Model Results:**
- `clf_comparison.png`: Classification accuracy comparison
- `scaling_comparison.png`: Scaling effect visualization
- `reg_actual_vs_pred.png`: Regression prediction plot

---

## Model Performance

### Evaluation Metrics Explained

#### Regression Metrics:

- **R² Score**: Proportion of variance explained (0-1, higher is better)
- **Mean Absolute Error (MAE)**: Average prediction error (lower is better)
- **Mean Squared Error (MSE)**: Squared error mean (lower is better)
- **Median Absolute Error**: Median prediction error (robust to outliers)

#### Classification Metrics:

- **Accuracy**: Percentage of correct predictions
- **Precision**: Of predicted positives, how many are correct?
- **Recall**: Of actual positives, how many were caught?
- **ROC-AUC**: Area under ROC curve (0-1, higher is better)

All models achieve good-to-excellent performance, validating the data cleaning and preprocessing steps.

---

## Conclusions

### Project Success ✓

This project successfully demonstrates a complete machine learning workflow:

- ✅ **Clear objectives** defined (Part 1)
- ✅ **Quality dataset** collected (Part 2) - 30,641 rows, 15 columns
- ✅ **Comprehensive cleaning** with all 10 steps (Part 3)
- ✅ **Thorough EDA** answering 4 key questions (Part 4)
- ✅ **Complete visualizations** - all 8 types (Part 5)
- ✅ **Effective models** - 4 models built and evaluated (Part 6)
- ✅ **Proper evaluation** using appropriate metrics
- ✅ **Scaling analysis** completed
- ✅ **Clear documentation** with detailed comments throughout

### Key Takeaways

1. **Data quality matters**: Proper cleaning improves model performance
2. **Visualization reveals insights**: Patterns not obvious in raw data
3. **Multiple models needed**: Different algorithms capture different patterns
4. **Scaling is important**: Normalization helps most ML algorithms
5. **Domain knowledge helps**: Understanding education context aids interpretation

### Practical Applications

These models can be used to:
- Identify at-risk students early
- Optimize educational interventions
- Inform evidence-based policy decisions
- Predict student performance
- Evaluate program effectiveness

### Future Improvements

- Try additional models (SVM, Gradient Boosting, Neural Networks)
- Perform hyperparameter tuning using GridSearchCV
- Implement k-fold cross-validation for robust evaluation
- Analyze feature importance to identify most predictive factors
- Create a web application for real-time predictions

---

## Quick Start Guide

```bash
# 1. Clone repository
git clone https://github.com/omartabanga/machineLearning.git
cd machineLearning

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. Run Jupyter Notebook
jupyter notebook ml.ipynb

# 4. In Jupyter: Kernel → Restart & Run All

# 5. Check generated files in directory
```

All outputs (cleaned data, metrics, visualizations) will be generated automatically.

---

## Code Comments

The notebook includes comprehensive comments explaining:
- **Purpose** of each code block
- **What each step does**
- **Why it's important**
- **How to interpret results**
- **Key findings and insights**

All comments are clear, concise, and helpful for understanding the code and methodology.

---

## Contact and Support

- **Repository**: https://github.com/omartabanga/machineLearning
- **Issues**: Submit via GitHub Issues
- **Course**: Machine Learning (AIE 121), Alamein University

---

## Acknowledgments

- Alamein University Faculty of Computer Science & Engineering
- Course instructors for project guidance
- Scikit-learn and open-source community for ML tools

---

**Project Status**: Complete ✓  
**Last Updated**: December 2024  
**Version**: 1.0

---

**END OF README**
