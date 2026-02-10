import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
from mlp_extractor import MLPFeatureExtractor

# Load dataset
train_df = pd.read_csv('../../Experiment 6/train_selected.csv')
test_df = pd.read_csv('../../Experiment 6/test_selected.csv')
X_train = train_df.drop('LoanStatus', axis=1)
y_train = train_df['LoanStatus']
X_test = test_df.drop('LoanStatus', axis=1)
y_test = test_df['LoanStatus']

# Columns to scale
scaled_features = ["Age", "Dependents", "Experience", "AvgAnnualIncome", "LoanAmount", 
                   "LoanSeries", "LoanPeriod", "RepaymentTerm", "InstallmentAmount", 
                   "InterestRate", "CollateralAmount", "GracePeriod"]

# Scale numeric features
scaler = MinMaxScaler()
X_train_scaled_part = scaler.fit_transform(X_train[scaled_features])
X_test_scaled_part = scaler.transform(X_test[scaled_features])

X_train_scaled = X_train.copy()
X_train_scaled[scaled_features] = X_train_scaled_part

X_test_scaled = X_test.copy()
X_test_scaled[scaled_features] = X_test_scaled_part

# Extract MLP features
mlp_extractor = MLPFeatureExtractor(hidden_layer_sizes=(128,))
mlp_extractor.fit(X_train_scaled, y_train)
X_train_mlp = mlp_extractor.transform(X_train_scaled)
X_test_mlp = mlp_extractor.transform(X_test_scaled)

# Combine features
X_train_combined = np.hstack([X_train_scaled.values, X_train_mlp])
X_test_combined = np.hstack([X_test_scaled.values, X_test_mlp])

# Train XGBoost
xgb = XGBClassifier(
    n_estimators=2000, max_depth=6, learning_rate=0.1,
    subsample=1.0, colsample_bytree=1.0, gamma=0,
    objective='multi:softprob', num_class=5,
    eval_metric='mlogloss', random_state=42
)
xgb.fit(X_train_combined, y_train)

# Evaluation
y_pred = xgb.predict(X_test_combined)
y_proba = xgb.predict_proba(X_test_combined)
lb = LabelBinarizer()
lb.fit(y_train)
y_test_bin = lb.transform(y_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1:", f1_score(y_test, y_pred, average='macro'))
print("ROC AUC:", roc_auc_score(y_test_bin, y_proba, multi_class='ovr'))

# Save pipeline
pipeline = {
    'scaler': scaler,
    'mlp_extractor': mlp_extractor,
    'xgb_classifier': xgb,
    'scaled_features': scaled_features,
    'feature_names': X_train.columns.tolist(),
    'class_names': ['Pass', 'Special_mention', 'Substandard', 'Doubtful', 'Loss'],
    'X_train_raw': X_train.values  # for LIME
}
joblib.dump(pipeline, 'hybrid_model_pipeline.pkl')
