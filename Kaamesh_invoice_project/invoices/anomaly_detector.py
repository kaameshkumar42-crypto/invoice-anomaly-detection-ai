import pandas as pd
from sklearn.ensemble import IsolationForest
import numpy as np

def detect_anomalies():
    # 1. Load the data you created in Day 2
    df = pd.read_csv("invoice_data.csv")
    
    if df.empty:
        print("Error: No data found in CSV.")
        return

    # 2. Statistical Analysis (Z-Score approach)
    # Flag anything 2 standard deviations away from the mean
    mean_amt = df['Amount'].mean()
    std_amt = df['Amount'].std()
    df['is_outlier'] = df['Amount'] > (mean_amt + 2 * std_amt)

    # 3. Machine Learning (Isolation Forest)
    # We reshape the data for the model
    X = df[['Amount']].values
    model = IsolationForest(contamination=0.2) # We expect 20% of data might be 'weird'
    df['anomaly_score'] = model.fit_predict(X)
    
    # -1 means Anomaly, 1 means Normal
    df['is_anomaly'] = df['anomaly_score'] == -1
    
    # 4. Logic Validation
    # We also manually flag the 0.0 values as anomalies (Extraction Errors)
    df.loc[df['Amount'] == 0, 'is_anomaly'] = True
    df['anomaly_reason'] = "Normal"
    df.loc[df['Amount'] == 0, 'anomaly_reason'] = "OCR Extraction Error"
    df.loc[df['is_outlier'] == True, 'anomaly_reason'] = "Statistical Outlier (High Value)"

    # 5. Save the final report
    df.to_csv("final_invoice_report.csv", index=False)
    print("\n--- DAY 3: ANOMALY DETECTION COMPLETE ---")
    print(df[['File_Name', 'Amount', 'is_anomaly', 'anomaly_reason']])

if __name__ == "__main__":
    detect_anomalies()