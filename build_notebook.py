#!/usr/bin/env python3
"""
Script to create an enhanced ML notebook with proper comments and markdown cells.
"""
import json

def create_enhanced_notebook():
    """Create enhanced notebook with all parts properly documented."""
    
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    # Title and Part 1
    nb["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Machine Learning Project: Student Performance Analysis\n",
            "\n",
            "## Course: Machine Learning (AIE 121)\n",
            "## Institution: Alamein University - Faculty of Computer Science & Engineering\n",
            "\n",
            "---\n",
            "\n",
            "## Part 1: Understanding the Purpose Behind the Project\n",
            "\n",
            "### Project Goal\n",
            "This project aims to analyze student performance data and build machine learning models to:\n",
            "1. **Predict student math scores** (Regression Task)\n",
            "2. **Classify students based on test preparation** (Classification Task)\n",
            "\n",
            "### Dataset Information\n",
            "- **Domain**: Education - Student Performance\n",
            "- **Size**: 30,641 rows × 15 columns\n",
            "- **Features**: Mix of categorical and numerical variables\n",
            "- **Target Variables**: Math Score (regression), Test Preparation (classification)\n",
            "\n",
            "### Why This Matters\n",
            "Understanding factors that influence student performance helps educators identify at-risk students and design effective interventions."
        ]
    })
    
    # Part 2
    nb["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 2: Data Collection\n",
            "\n",
            "### Dataset Characteristics:\n",
            "- **Dirty data**: Contains missing values\n",
            "- **Size**: > 10,000 rows and > 10 columns ✓\n",
            "- **Mixed types**: Categorical and numerical features ✓\n",
            "\n",
            "### Features:\n",
            "**Categorical**: Gender, EthnicGroup, ParentEduc, LunchType, TestPrep, ParentMaritalStatus, PracticeSport, IsFirstChild, TransportMeans, WklyStudyHours\n",
            "\n",
            "**Numerical**: NrSiblings, MathScore, ReadingScore, WritingScore"
        ]
    })
    
    # Part 3 header
    nb["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Part 3: Data Cleaning and Refinement\n",
            "\n",
            "Implementing all 10 required steps:\n",
            "1. Deal with missing values\n",
            "2. Understand why data is missing\n",
            "3. Eliminate extra variables\n",
            "4. Eliminate duplicates\n",
            "5. Detect and remove outliers\n",
            "6. Scaling and normalization\n",
            "7. Handle missing values with SimpleImputer\n",
            "8. Arrange data logically\n",
            "9. Group data\n",
            "10. Deal with inconsistent data entry"
        ]
    })
    
    # Part 3 code - Data Cleaning
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from sklearn.impute import SimpleImputer\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "\n",
            "# Load dataset\n",
            "print(\"=\"*60)\n",
            "print(\"PART 3: DATA CLEANING\")\n",
            "print(\"=\"*60)\n",
            "\n",
            "df = pd.read_csv('Expanded_data_with_more_features.csv', engine='python')\n",
            "\n",
            "# Step 1 & 2: Check dimensions and identify missing values\n",
            "print(f\"\\n1. Initial Dimensions: {df.shape}\")\n",
            "print(f\"\\n2. Missing Values:\")\n",
            "print(df.isnull().sum()[df.isnull().sum() > 0])\n",
            "\n",
            "# Step 3: Remove unnecessary columns\n",
            "print(f\"\\n3. Removing 'Unnamed: 0' column\")\n",
            "df.drop('Unnamed: 0', axis=1, inplace=True)\n",
            "\n",
            "# Step 4: Remove duplicates\n",
            "initial_rows = len(df)\n",
            "df.drop_duplicates(inplace=True)\n",
            "print(f\"\\n4. Duplicates removed: {initial_rows - len(df)}\")\n",
            "\n",
            "# Step 5: Detect and remove outliers using box plot\n",
            "print(f\"\\n5. Outlier Detection (IQR method):\")\n",
            "sns.boxplot(x=df['MathScore'])\n",
            "plt.title(\"Outlier Detection for MathScore\")\n",
            "plt.savefig('math_score_boxplot.png')\n",
            "plt.close()\n",
            "\n",
            "Q1 = df['MathScore'].quantile(0.25)\n",
            "Q3 = df['MathScore'].quantile(0.75)\n",
            "IQR = Q3 - Q1\n",
            "initial_rows = len(df)\n",
            "df = df[~((df['MathScore'] < (Q1 - 1.5 * IQR)) | (df['MathScore'] > (Q3 + 1.5 * IQR)))]\n",
            "print(f\"   Outliers removed: {initial_rows - len(df)}\")\n",
            "\n",
            "# Step 10: Standardize text data (inconsistent data entry)\n",
            "print(f\"\\n10. Standardizing text data (lowercase, trim)\")\n",
            "for col in df.select_dtypes(include=['object']).columns:\n",
            "    df[col] = df[col].astype(str).str.strip().str.lower()\n",
            "\n",
            "# Step 7: Handle missing values with SimpleImputer\n",
            "print(f\"\\n7. Imputing missing values:\")\n",
            "num_imputer = SimpleImputer(strategy='mean')\n",
            "cat_imputer = SimpleImputer(strategy='most_frequent')\n",
            "\n",
            "num_cols = ['MathScore', 'ReadingScore', 'WritingScore', 'NrSiblings']\n",
            "cat_cols = ['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', \n",
            "            'ParentMaritalStatus', 'PracticeSport', 'IsFirstChild', 'TransportMeans', 'WklyStudyHours']\n",
            "\n",
            "df[num_cols] = num_imputer.fit_transform(df[num_cols])\n",
            "df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])\n",
            "print(f\"   Numerical: imputed with mean\")\n",
            "print(f\"   Categorical: imputed with most frequent\")\n",
            "\n",
            "# Step 6: Scaling and normalization\n",
            "print(f\"\\n6. Scaling numerical features (StandardScaler):\")\n",
            "scaler = StandardScaler()\n",
            "df[num_cols] = scaler.fit_transform(df[num_cols])\n",
            "print(f\"   Features scaled to mean=0, std=1\")\n",
            "\n",
            "# Step 8: Arrange data logically\n",
            "print(f\"\\n8. Arranging data by ReadingScore\")\n",
            "df.sort_values(by='ReadingScore', ascending=False, inplace=True)\n",
            "\n",
            "# Step 9: Group data\n",
            "print(f\"\\n9. Grouped data by Gender:\")\n",
            "grouped_data = df.groupby('Gender').mean(numeric_only=True)\n",
            "print(grouped_data)\n",
            "\n",
            "# Save cleaned data\n",
            "df.to_csv('Cleaned_Expanded_Data.csv', index=False)\n",
            "print(f\"\\nCleaned data saved! Shape: {df.shape}\")"
        ]
    })
    
    return nb

if __name__ == "__main__":
    nb = create_enhanced_notebook()
    with open('ml_enhanced_part1.json', 'w') as f:
        json.dump(nb, f, indent=2)
    print("Part 1 of notebook created successfully!")
