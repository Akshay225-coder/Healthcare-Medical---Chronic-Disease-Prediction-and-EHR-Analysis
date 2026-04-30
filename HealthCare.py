# ==============================
# 1. LOAD DATA
# ==============================
import pandas as pd

df = pd.read_csv("D:/Infotact Internship/Project 2/HealthCare/healthcare_dataset.csv")

print("🔹 First 5 Rows:")
print(df.head())


# ==============================
# 2. DATA UNDERSTANDING (EDA)
# ==============================

print("\n🔹 Data Info:")
df.info()

print("\n🔹 Statistical Summary:")
print(df.describe())

print("\n🔹 Missing Values:")
print(df.isnull().sum())


# ==============================
# 3. DATA PREPROCESSING
# ==============================

# 🔹 Clean column names
df.columns = df.columns.str.strip()

# ------------------------------
# 3.1 Handle Missing Values
# ------------------------------

# Convert to numeric
df['Glucose_Level'] = pd.to_numeric(df['Glucose_Level'], errors='coerce')

# Fill numerical columns
df['Glucose_Level'] = df['Glucose_Level'].fillna(df['Glucose_Level'].median())
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Blood_Pressure'] = df['Blood_Pressure'].fillna(df['Blood_Pressure'].median())
df['BMI'] = df['BMI'].fillna(df['BMI'].median())
df['Cholesterol'] = df['Cholesterol'].fillna(df['Cholesterol'].median())
df['Serum_Creatinine'] = df['Serum_Creatinine'].fillna(df['Serum_Creatinine'].median())

# Fill categorical columns
df['Smoking'] = df['Smoking'].fillna('Unknown')
df['Disease_Type'] = df['Disease_Type'].fillna('Unknown')

print("\n🔹 Missing Values After Handling:")
print(df.isnull().sum())


# ------------------------------
# 3.2 Encode Categorical Data
# ------------------------------
from sklearn.preprocessing import LabelEncoder

# Convert to string
df['Smoking'] = df['Smoking'].astype(str)
df['Disease_Type'] = df['Disease_Type'].astype(str)

print("\n🔹 Unique Values BEFORE Encoding:")
print("Smoking:", df['Smoking'].unique())
print("Disease_Type:", df['Disease_Type'].unique())

# Apply encoding
le_smoking = LabelEncoder()
le_disease = LabelEncoder()

df['Smoking'] = le_smoking.fit_transform(df['Smoking'])
df['Disease_Type'] = le_disease.fit_transform(df['Disease_Type'])

print("\n🔹 After Encoding:")
print(df[['Smoking', 'Disease_Type']].head())


# ==============================
# 4. REMOVE DUPLICATES
# ==============================

print("\n🔹 Shape Before Removing Duplicates:", df.shape)

df.drop_duplicates(inplace=True)

print("🔹 Shape After Removing Duplicates:", df.shape)


# ==============================
# 5. FINAL CLEAN DATA
# ==============================

print("\n🔹 Final Clean Dataset:")
print(df.head())

print("\n✅ Data Preprocessing Completed Successfully!")

#Feature Scaling

# ==============================
# FEATURE SCALING (StandardScaler)
# ==============================

from sklearn.preprocessing import StandardScaler

# Columns to scale
cols = ['Age', 'Blood_Pressure', 'Glucose_Level', 'BMI']

# 🔹 Show BEFORE scaling
print("\n🔹 Before Scaling:")
print(df[cols].head())

print("\n🔹 Mean Before Scaling:")
print(df[cols].mean())


# 🔹 Apply StandardScaler
scaler = StandardScaler()
df[cols] = scaler.fit_transform(df[cols])


# 🔹 Show AFTER scaling
print("\n🔹 After Scaling (First 5 Rows):")
print(df[cols].head())


# 🔹 Verify scaling
print("\n🔹 Mean After Scaling (should be ~0):")
print(df[cols].mean())

print("\n🔹 Std After Scaling (should be ~1):")
print(df[cols].std())


# ==============================
# FINAL DATA PREVIEW
# ==============================

print("\n🔹 Final Dataset Preview:")
print(df.head())

#🔹 STEP 6: Exploratory Data Analysis (EDA)
#1. Distribution Plots

import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(df['Glucose_Level'])
plt.show()

#2. Correlation Heatmap
import seaborn as sns
import matplotlib.pyplot as plt

# Select only numeric columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# Correlation
corr_matrix = numeric_df.corr()

# Plot
plt.figure(figsize=(10, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")
plt.show()

# 🔹 STEP 7: Feature Selection
X = df.drop('Disease_Type', axis=1)
y = df['Disease_Type']

# 🔥 Remove non-numeric columns
X = X.select_dtypes(include=['int64', 'float64'])

# 🔹 STEP 8: Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#🔹 STEP 9: Handle Class Imbalance
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

# Check
print("After SMOTE:\n", y_train.value_counts())


# ==============================
# 4. SAVE CLEAN DATASET
# ==============================

output_path = "D:/Infotact Internship/Project 2/HealthCare/clean_healthcare_dataset.csv"

df.to_csv(output_path, index=False)

print("\n✅ Clean dataset saved successfully!")
print("📁 Location:", output_path)

#🔹 STEP 10: Build Models
#1. Logistic Regression
# ==============================
# STEP 11: MODEL TRAINING
# ==============================

from sklearn.linear_model import LogisticRegression

# Create model
lr = LogisticRegression(max_iter=1000)

# Train model
lr.fit(X_train, y_train)

print("\n✅ Model Trained Successfully!")


# ==============================
# STEP 12: PREDICTIONS
# ==============================

y_pred = lr.predict(X_test)

print("\n🔹 Predictions (First 10):")
print(y_pred[:10])


# ==============================
# STEP 13: MODEL EVALUATION
# ==============================

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\n🎯 Accuracy:", accuracy)


# Confusion Matrix
print("\n🔹 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Classification Report
print("\n🔹 Classification Report:")
print(classification_report(y_test, y_pred))

#2. Random Forest

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Train model
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# Prediction
y_pred = rf.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

#🔹 STEP 11: Model Evaluation (FOCUS ON RECALL)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Train model
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# Prediction
y_pred = rf.predict(X_test)

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#🔹 STEP 12: Feature Importance (Explainability)

import pandas as pd

importance = rf.feature_importances_
features = X.columns

feature_imp = pd.Series(importance, index=features).sort_values(ascending=False)
feature_imp.plot(kind='bar')
plt.show()