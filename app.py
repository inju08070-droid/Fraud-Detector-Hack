import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import time
import os
from datetime import datetime, timedelta

from firebase_helper import initialize_firebase_app, get_firestore_db, get_auth_client, sign_in_user, save_doc, load_docs

MODEL_PATH = 'isolation_forest_model.pkl'
PREPROC_STATE_PATH = 'preprocessing_state.pkl'

try:
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROC_STATE_PATH):
        st.error("**Ошибка инициализации:** Не найдены необходимые файлы модели (.pkl).")
        st.error("Пожалуйста, запустите скрипт `python data_preparation.py` в консоли, чтобы создать их.")
        st.stop()
    
    MODEL = joblib.load(MODEL_PATH)
    PREPROC_STATE = joblib.load(PREPROC_STATE_PATH)
    
    BEHAVIORAL_STATS = PREPROC_STATE['behavioral_stats']
    FEATURE_COLUMNS = PREPROC_STATE['feature_columns']
    THRESHOLD = PREPROC_STATE['threshold']
    
    st.set_page_config(page_title="FraudDetect 2.0", layout="wide")
    st.sidebar.success(f"Модель Isolation Forest (iForest) загружена!\n"
                       f"**Порог аномальности (THRESHOLD):** `{THRESHOLD:.4f}`")

except Exception as e:
    st.error(f" **Критическая ошибка при загрузке модели:** {e}")
    st.stop()


def initialize_firebase_and_auth():
    if 'db' not in st.session_state:
        try:
            app_id = globals().get('__app_id', 'default-app-id')
            firebase_config = globals().get('__firebase_config', '{}')
            initial_auth_token = globals().get('__initial_auth_token')
            
            app = initialize_firebase_app(firebase_config)
            
            auth = get_auth_client(app)
            db = get_firestore_db(app)
            
            if initial_auth_token:
                user = sign_in_user(auth, initial_auth_token)
            else:
                user = sign_in_user(auth)
            
            user_id = user.uid if user else 'anonymous_user'

            st.session_state['app_id'] = app_id
            st.session_state['db'] = db
            st.session_state['auth'] = auth
            st.session_state['user_id'] = user_id
            st.session_state['auth_ready'] = True
            
        except Exception as e:
            st.error(f"Ошибка инициализации Firebase: {e}")
            st.session_state['auth_ready'] = False
            st.session_state['db'] = None

initialize_firebase_and_auth()


COLLECTION_NAME = "simulated_transactions"

def save_transaction_to_firestore(tx_data: dict):
    if not st.session_state.get('auth_ready'):
        st.error("База данных не готова.")
        return False
    
    db = st.session_state['db']
    user_id = st.session_state['user_id']
    app_id = st.session_state['app_id']

    collection_path = f"artifacts/{app_id}/users/{user_id}/{COLLECTION_NAME}"
    
    try:
        tx_data['timestamp'] = datetime.now()
        save_doc(db, collection_path, tx_data)
        return True
    except Exception as e:
        st.error(f"Ошибка сохранения в Firestore: {e}")
        return False

def load_recent_transactions(days: int = 7) -> pd.DataFrame:
    if not st.session_state.get('auth_ready'):
        return pd.DataFrame()

    db = st.session_state['db']
    user_id = st.session_state['user_id']
    app_id = st.session_state['app_id']
    
    collection_path = f"artifacts/{app_id}/users/{user_id}/{COLLECTION_NAME}"
    
    try:
        start_date = datetime.now() - timedelta(days=days)
        
        docs = load_docs(
            db, 
            collection_path, 
            query_filters=[('timestamp', '>=', start_date)]
        )
        
        if not docs:
            return pd.DataFrame()
            
        df = pd.DataFrame(docs)
        return df.sort_values(by='timestamp', ascending=False)
        
    except Exception as e:
        st.error(f"Ошибка загрузки из Firestore: {e}")
        return pd.DataFrame()


def preprocess_new_data(new_df: pd.DataFrame) -> pd.DataFrame:
    df = new_df.copy()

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
    
    df = pd.merge(
        df,
        BEHAVIORAL_STATS,
        on=['nameOrig', 'hour_of_day'],
        how='left'
    )
    
    df[['transaction_frequency', 'mean_amount_by_hour']] = df[['transaction_frequency', 'mean_amount_by_hour']].fillna(0)

    df = pd.get_dummies(df, columns=['type'], drop_first=True, prefix='type')
    
    df = df.drop(columns=['step', 'nameOrig', 'nameDest', 'oldbalanceOrg', 'newbalanceOrig', 
                         'oldbalanceDest', 'newbalanceDest', 'isFlaggedFraud'], errors='ignore')

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    
    df = df[FEATURE_COLUMNS]
    
    return df

@st.cache_data
def create_shap_explanation(_model, X_df_processed, row_index, feature_columns):
    
    background_sample = X_df_processed.sample(min(500, len(X_df_processed)), random_state=42)
    
    explainer = shap.KernelExplainer(
        _model.decision_function, 
        background_sample.values 
    )
    
    single_sample = X_df_processed.iloc[row_index].to_frame().T
    
    shap_values = explainer.shap_values(
        single_sample.values,
        nsamples='auto' 
    )
    
    expected_value = explainer.expected_value
    
    if isinstance(expected_value, np.ndarray) and expected_value.ndim > 0:
        base_value = expected_value[0]
    else:
        base_value = float(expected_value)

    shap_explanation = shap.Explanation(
        values=shap_values[0], 
        base_values=base_value, 
        data=single_sample.values[0],
        feature_names=feature_columns
    )
    
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap_explanation, max_display=10, show=False)
    
    plt.xlabel("")
    plt.title("")
    
    plt.tight_layout()
    return fig, shap_explanation, single_sample

def generate_narrative_explanation(shap_explanation: shap.Explanation, raw_row: pd.Series) -> str:
    
    feature_map = {
        'orig_balance_error': 'Ошибка баланса Отправителя',
        'dest_balance_error': 'Ошибка баланса Получателя',
        'transaction_frequency': 'Частота транзакций',
        'mean_amount_by_hour': 'Средняя сумма за час',
        'hour_of_day': 'Время суток (Час)',
        'amount': 'Сумма транзакции',
        'type_CASH_OUT': 'Тип: CASH_OUT',
        'type_TRANSFER': 'Тип: TRANSFER',
        'dest_is_merchant': 'Получатель - Мерчант',
        'day_is_weekend': 'Выходной день',
    }

    shap_df = pd.DataFrame({
        'feature': shap_explanation.feature_names,
        'shap_value': shap_explanation.values,
        'feature_value': shap_explanation.data
    }).sort_values(by='shap_value', ascending=True) 
    
    top_negative_shap = shap_df[shap_df['shap_value'] < 0].head(3)
    
    if top_negative_shap.empty:
        return "Не удалось определить сильные факторы аномалии на основе SHAP-анализа. Возможно, транзакция является пограничной."

    narrative_parts = []
    
    for _, row in top_negative_shap.iterrows():
        feature_name = row['feature']
        shap_contribution = abs(row['shap_value'])
        
        if feature_name in ['orig_balance_error', 'dest_balance_error', 'transaction_frequency', 'amount', 'step']:
             original_value = raw_row.get(feature_name, row['feature_value'])
        elif feature_name.startswith('type_'):
             original_value = raw_row.get('type', row['feature_value'])
        else:
             original_value = row['feature_value']

        ru_name = feature_map.get(feature_name, feature_name)

        if 'balance_error' in feature_name:
            narrative_parts.append(
                f"Обнаружена **{ru_name}** в размере **{original_value:,.2f}** (вклад SHAP: {shap_contribution:,.2f}). Большая ошибка баланса является критическим признаком потенциального фрода."
            )
        elif feature_name == 'transaction_frequency':
            orig_freq = raw_row.get('transaction_frequency', 0)
            
            if orig_freq == 0:
                 narrative_parts.append(
                    f"Это **первая транзакция** данного Отправителя в этот час (**Частота: 0**). Нетипичное появление отправителя в этот период является подозрительным фактором (вклад SHAP: {shap_contribution:,.2f})."
                )
            else:
                 narrative_parts.append(
                    f"**{ru_name}** отправителя в данный час крайне высока и составляет **{orig_freq:,.0f}** транзакций. Повышенная активность указывает на использование скомпрометированного аккаунта (вклад SHAP: {shap_contribution:,.2f})."
                )

        elif feature_name == 'hour_of_day':
            hour = int(row['feature_value'])
            if hour >= 23 or hour <= 6:
                narrative_parts.append(
                    f"Транзакция совершена в нерабочее время (час **{hour}:00**). Активность в период **с 23:00 до 6:00** часто является аномальной (вклад SHAP: {shap_contribution:,.2f})."
                )
        
        elif feature_name == 'amount':
            if original_value >= 50000:
                narrative_parts.append(
                    f"**{ru_name}** (**{original_value:,.2f}**) является слишком **крупной** для данного паттерна (вклад SHAP: {shap_contribution:,.2f})."
                )
            elif original_value < 1000:
                 narrative_parts.append(
                    f"**{ru_name}** (**{original_value:,.2f}**) является **необоснованно мелкой** (**тестирующий фрод**) для данного типа транзакции (вклад SHAP: {shap_contribution:,.2f})."
                )
        
        elif feature_name.startswith('type_') and row['feature_value'] == 1:
            narrative_parts.append(
                f"Тип транзакции **{raw_row.get('type', 'TRANSFER/CASH_OUT')}** является высокорисковым и имеет сильный вклад в аномалию (вклад SHAP: {shap_contribution:,.2f})."
            )
        else:
            narrative_parts.append(
                 f"Признак **{ru_name}** со значением **{original_value}** имеет сильный вклад в аномалию (вклад SHAP: {shap_contribution:,.2f})."
            )

    
    final_narrative = (
        f"Транзакция ID **{raw_row.name}** имеет скор **{raw_row['anomaly_score']:.4f}** (ниже порога {THRESHOLD:.4f}) и классифицируется как **ПОТЕНЦИАЛЬНЫЙ ФРОД**.\n\n"
        "Ключевые факторы, влияющие на классификацию:\n\n"
        "<ul>" + "".join([f"<li>{p}</li>" for p in narrative_parts]) + "</ul>"
    )
    
    return final_narrative


def predict_7day_risk_firestore(recent_df: pd.DataFrame):
    total_count = len(recent_df)
    suspicious_df = recent_df[recent_df['anomaly_score'] < THRESHOLD]
    suspicious_count = len(suspicious_df)

    if total_count == 0:
        return 0.05, "Низкий", "Исторические данные за 7 дней отсутствуют. Базовый риск."

    batch_risk = suspicious_count / total_count
    
    base_probability = 0.05 
    max_risk_increase = 0.65 
    
    projected_risk = base_probability + (batch_risk * max_risk_increase)
    probability = min(projected_risk, 0.95)

    if probability < 0.15:
        level = "Низкий"
        message = f"За последние 7 дней ({total_count} транзакций) обнаружено мало аномалий ({suspicious_count}). Риск минимален."
    elif probability < 0.35:
        level = "Умеренный"
        message = f"Присутствует значимое количество аномалий ({suspicious_count} из {total_count}). Рекомендуется повышенный мониторинг."
    else:
        level = "Высокий"
        message = f"Обнаружена высокая концентрация фрод-активности ({suspicious_count} из {total_count}). Немедленно примите меры."

    return probability, level, message

st.markdown("""
<style>
    body, .stApp {
        background-color: #fbf0e8; 
    }
    
    .stApp h1 {
        color: #1f2937; 
        font-weight: 800;
        border-bottom: 2px solid #e0e7ff; 
        padding-bottom: 10px;
    }
    .stApp h2 {
        color: #1f2937; 
        font-weight: 700;
    }
    
    .stButton>button {
        background-color: #A3C1E8; 
        color: #1f2937; 
        border-radius: 8px; 
        padding: 10px 20px; 
        font-weight: 600;
        transition: background-color 0.2s;
        border: 1px solid #8CB9E5; 
    }
    .stButton>button:hover {
        background-color: #8CB9E5; 
    }
    
    .stAlert {
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .report-section {
        padding: 20px;
        border: 1px solid #d1d5db;
        border-radius: 8px;
        background-color: #ffffff; 
        margin-top: 20px;
    }

    .risk-prediction {
        padding: 15px;
        border-radius: 8px;
        margin-top: 15px;
        text-align: center;
        border: 1px solid #fbd38d;
        background-color: #fffaf0;
    }
    .risk-prediction h3 {
        color: #b7791f;
        margin-top: 0;
    }
    .risk-prediction .prob-value {
        font-size: 2.5em;
        font-weight: 900;
        color: #c53030;
    }
    sidebar {
    color: #fbf0e8
    border: 2px solid #e0e7ff
    }
</style>
""", unsafe_allow_html=True)

st.title("FraudDetect 2.0")
st.markdown("Сервис использует модель Isolation Forest, обученную на поведенческих паттернах клиентов, для выявления подозрительных финансовых транзакций.")
st.markdown("---")

st.sidebar.header("Введение транзакции вручную")
with st.sidebar.expander("Проверить транзакцию вручную"):
    sim_type = st.selectbox("Тип транзакции", 
                            ['CASH_OUT', 'TRANSFER', 'CASH_IN', 'PAYMENT', 'DEBIT'], 
                            key='sim_type_select')
    sim_amount = st.number_input("Сумма (amount)", min_value=100.0, value=1000.0, step=100.0, key='sim_amount_input')
    sim_old_orig = st.number_input("Первоначальный баланс отправителя (oldbalanceOrg)", min_value=0.0, value=10000.0, step=100.0, key='sim_old_orig_input')
    sim_new_orig = st.number_input("Новый баланс отправителя (newbalanceOrig)", min_value=0.0, value=9000.0, step=100.0, key='sim_new_orig_input')
    sim_old_dest = st.number_input("Первоначальный получателя (oldbalanceDest)", min_value=0.0, value=500.0, step=100.0, key='sim_old_dest_input')
    sim_new_dest = st.number_input("Новый баланс получателя (newbalanceDest)", min_value=0.0, value=1500.0, step=100.0, key='sim_new_dest_input')
    
    sim_nameOrig = st.text_input("Отправитель (nameOrig)", value="C123456789", key='sim_nameOrig_input')
    sim_nameDest = st.text_input("Получатель (nameDest)", value="C987654321", key='sim_nameDest_input')
    sim_step = st.number_input("Шаг симуляции (step)", min_value=1, value=100, step=1, key='sim_step_input')
    
    if st.button("СИМУЛИРОВАТЬ ПРОВЕРКУ", key='simulate_button'):
        sim_data = pd.DataFrame([{
            'step': sim_step,
            'type': sim_type,
            'amount': sim_amount,
            'nameOrig': sim_nameOrig,
            'oldbalanceOrg': sim_old_orig,
            'newbalanceOrig': sim_new_orig,
            'nameDest': sim_nameDest,
            'oldbalanceDest': sim_old_dest,
            'newbalanceDest': sim_new_dest,
            'isFlaggedFraud': 0 
        }])
        
        sim_processed = preprocess_new_data(sim_data)
        sim_score = MODEL.decision_function(sim_processed)[0]
        
        st.sidebar.markdown("---")
        
        tx_to_save = sim_data.iloc[0].to_dict()
        tx_to_save['anomaly_score'] = float(sim_score)
        tx_to_save['is_suspicious'] = (sim_score < THRESHOLD)
        
        save_transaction_to_firestore(tx_to_save)
        
        if sim_score < THRESHOLD:
            st.sidebar.error(f"**Подозрительно!** Скор: {sim_score:.4f} (Порог: {THRESHOLD:.4f})")
            
            st.sidebar.markdown("##### Объяснение SHAP")
            with st.sidebar.spinner("Расчет SHAP для симуляции..."):
                fig, shap_exp, single_sample_df = create_shap_explanation(MODEL, sim_processed, 0, FEATURE_COLUMNS)
                
                sim_data['anomaly_score'] = sim_score
                narrative = generate_narrative_explanation(shap_exp, sim_data.iloc[0]) 
                st.sidebar.markdown(narrative, unsafe_allow_html=True)
                
                st.sidebar.pyplot(fig)
                plt.close(fig)
        else:
            st.sidebar.success(f"**Нормально.** Скор: {sim_score:.4f}")
            st.sidebar.markdown("Транзакция соответствует историческим паттернам.")
        

st.header("Загрузка данных")

uploaded_file = st.file_uploader(
    "Загрузите CSV файл с транзакциями для **одноразового** анализа", 
    type=["csv"]
)

if uploaded_file is not None:
    new_data = pd.read_csv(uploaded_file)
    new_data = new_data.reset_index()
    total_transactions = len(new_data)
    
    st.subheader("Предварительный просмотр данных")
    st.dataframe(new_data.head())
    
    st.subheader("Анализ транзакций")
    analysis_container = st.container()
    
    with analysis_container:
        with st.spinner("Обработка, Feature Engineering и вычисление скора аномальности..."):
            time.sleep(1) 
            data_processed = preprocess_new_data(new_data)
            anomaly_scores = MODEL.decision_function(data_processed)
    
        new_data['anomaly_score'] = anomaly_scores
        new_data['is_suspicious'] = (new_data['anomaly_score'] < THRESHOLD).astype(int)
        
        suspicious_transactions = new_data[new_data['is_suspicious'] == 1]
        
        st.success(f"Анализ завершен! Обнаружено **{len(suspicious_transactions):,}** подозрительных транзакций (при пороге **{THRESHOLD:.4f}**).")

    st.markdown("---")
    
    st.header("Список, Отчетность, Прогноз")
    
    col1, col2, col3 = st.columns([1.5, 1.5, 2])
    
    with col1:
        st.subheader("Список подозрительных транзакций")
        st.write("Скачать **только подозрительные** транзакции.")
        
        if not suspicious_transactions.empty:
            csv_report = suspicious_transactions.drop(columns=['index']).to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Скачать CSV с Результатами",
                data=csv_report,
                file_name=f'suspicious_transactions_{time.strftime("%Y%m%d_%H%M%S")}.csv',
                mime='text/csv',
                type="primary"
            )
        else:
             st.info("Нет данных для скачивания.")
        
    with col2:
        st.subheader("Отчет")
        st.write("Сгенерировать объяснительный отчет для аномалий.")
        
        if st.button("Сгенерировать подробный SHAP Отчет", key='generate_shap_button'):
            if suspicious_transactions.empty:
                st.warning("Нет подозрительных транзакций для генерации отчета.")
            else:
                st.session_state['show_shap_report'] = True
    
    with col3:
        st.subheader("Прогноз Риска")
        st.write("Оценить вероятность **фрода** в ближайшие 7 дней (по истории).")
        
        if st.button("Оценить 7-дневный Риск", key='predict_7day_risk_button'):
            with st.spinner("Загрузка последних 7 дней данных из истории..."):
                recent_history = load_recent_transactions(days=7)

            if recent_history.empty:
                 st.info("В вашей истории нет симулированных транзакций за последние 7 дней. Попробуйте сначала проверить несколько транзакций вручную.")
            else:
                probability, level, message = predict_7day_risk_firestore(recent_history)
                
                color = ""
                if level == "Низкий":
                    color = "#28a745"
                elif level == "Умеренный":
                    color = "#ffc107"
                elif level == "Высокий":
                    color = "#dc3545"

                st.markdown(f"""
                    <div class="risk-prediction" style="border-color: {color};">
                        <h3>Прогноз на 7 Дней: Уровень {level}</h3>
                        <div class="prob-value" style="color: {color};">{probability:.1%}</div>
                        <p><i>{message}</i></p>
                        <p style="font-size: 0.8em; color: #6c757d;">(Оценка по {len(recent_history)} транзакциям в истории)</p>
                    </div>
                """, unsafe_allow_html=True)


    if 'show_shap_report' in st.session_state and st.session_state['show_shap_report']:
        st.markdown("---")
        st.subheader("Отчетность Подозрительных Транзакций (SHAP Explanations)")
        
        transactions_to_explain = suspicious_transactions.sort_values(by='anomaly_score', ascending=True).head(5).reset_index(drop=True)
        
        if transactions_to_explain.empty:
             st.info("Нет подозрительных транзакций для отображения SHAP.")
        else:
            for i in range(len(transactions_to_explain)):
                row = transactions_to_explain.iloc[i]
                original_row_index = row['index'] 
                
                st.markdown(f'<div class="report-section">', unsafe_allow_html=True)
                st.markdown(f"#### Транзакция №{i+1}: Скор {row['anomaly_score']:.4f}")
                
                st.code(f"""
Отправитель: {row['nameOrig']} | Получатель: {row['nameDest']}
Тип: {row['type']} | Сумма: {row['amount']:,}
Ошибка баланса отправителя: {row['oldbalanceOrg'] - row['amount'] - row['newbalanceOrig']:,}
                """)

                processed_index_list = data_processed.index[data_processed.index == original_row_index].tolist()
                
                if processed_index_list:
                    processed_index = processed_index_list[0]
                else:
                    st.error("Ошибка при сопоставлении индексов для SHAP.")
                    st.markdown('</div>', unsafe_allow_html=True)
                    continue

                with st.spinner(f"Генерация объяснения для транзакции {i+1}..."):
                    fig, shap_exp, _ = create_shap_explanation(MODEL, data_processed, processed_index, FEATURE_COLUMNS)
                
                narrative = generate_narrative_explanation(shap_exp, row)
                st.markdown("### Нарративный Отчет")
                st.markdown(narrative, unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("---")