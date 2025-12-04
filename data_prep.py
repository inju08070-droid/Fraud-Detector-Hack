import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score


FILE_PATH = 'Synthetic_Financial_datasets_log.csv'
MODEL_PATH = 'isolation_forest_model.pkl'
PREPROC_STATE_PATH = 'preprocessing_state.pkl'
CONTAMINATION = 0.001 

try:
    df = pd.read_csv(FILE_PATH)
    print(f"Данные успешно загружены. Общее количество строк: {len(df):,}")
except FileNotFoundError:
    print(f"Ошибка: Файл '{FILE_PATH}' не найден. Убедитесь, что он находится в той же папке.")
    exit()



def create_features(df):
   
 
    df['hour_of_day'] = (df['step'] - 1) % 24
    df['day_of_week'] = ((df['step'] - 1) // 24) % 7
    df['day_is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

   
    df['dest_is_merchant'] = df['nameDest'].str.startswith('M').astype(int)

   
    df['orig_balance_error'] = np.where(
        (df['type'].isin(['CASH_OUT', 'TRANSFER'])),
        df['oldbalanceOrg'] - df['amount'] - df['newbalanceOrig'],
        0
    )
   
    df['dest_balance_error'] = np.where(
        (df['type'].isin(['CASH_IN', 'TRANSFER'])),
        df['newbalanceDest'] - (df['oldbalanceDest'] + df['amount']),
        0
    )
    
    
    
  
    behavioral_stats = df.groupby(['nameOrig', 'hour_of_day']).agg(
        transaction_frequency=('step', 'count'),
        mean_amount_by_hour=('amount', 'mean')
    ).reset_index()
    
   
    df = pd.merge(df, behavioral_stats, on=['nameOrig', 'hour_of_day'], how='left')

    joblib.dump({
        'behavioral_stats': behavioral_stats,
        'feature_columns': [], 
        'threshold': 0.0 
    }, PREPROC_STATE_PATH)

    return df, behavioral_stats


df_features, behavioral_stats = create_features(df.copy()) 


df_processed = pd.get_dummies(df_features, columns=['type'], drop_first=True, prefix='type')


FEATURE_COLUMNS = [
    'amount', 'orig_balance_error', 'dest_balance_error', 'dest_is_merchant', 
    'hour_of_day', 'day_is_weekend', 'transaction_frequency', 'mean_amount_by_hour',
    'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER'
]

X = df_processed[FEATURE_COLUMNS]


print("\n--- Обучение модели Isolation Forest ---")
model = IsolationForest(
    n_estimators=100, 
    contamination=CONTAMINATION, 
    random_state=42, 
    n_jobs=-1
)

model.fit(X)
print("Модель успешно обучена.")

anomaly_scores = model.decision_function(X)


THRESHOLD = np.percentile(anomaly_scores, CONTAMINATION * 100)
print(f"Рассчитанный порог аномальности: {THRESHOLD:.4f}")


joblib.dump(model, MODEL_PATH)
print(f"Модель сохранена в '{MODEL_PATH}'")


preproc_state = joblib.load(PREPROC_STATE_PATH)
preproc_state['feature_columns'] = FEATURE_COLUMNS
preproc_state['threshold'] = THRESHOLD
joblib.dump(preproc_state, PREPROC_STATE_PATH)
print(f"Состояние препроцессора и порог сохранены в '{PREPROC_STATE_PATH}'")

print("\n--- Подготовка данных завершена. Все файлы готовы для запуска Streamlit. ---")