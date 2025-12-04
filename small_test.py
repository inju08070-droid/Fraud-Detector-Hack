import pandas as pd
import os

# Имя вашего большого файла
BIG_FILE_NAME = 'Synthetic_Financial_datasets_log.csv'
# Имя файла, который будет легко загружаться в Streamlit
SMALL_FILE_NAME = 'test_sample_data.csv'
# Количество строк, которые мы хотим взять (около 50,000)
SAMPLE_SIZE = 50000 

def create_sample_file():
    """Загружает большой файл, берет случайную выборку и сохраняет ее."""
    
    print(f"--- Начинаем создание тестового файла ---")
    
    if not os.path.exists(BIG_FILE_NAME):
        print(f"Ошибка: Исходный файл '{BIG_FILE_NAME}' не найден в текущей папке.")
        print("Пожалуйста, убедитесь, что ваш CSV файл находится здесь.")
        return

    try:
        # 1. Загрузка всего файла
        print(f"Загружаем большой файл ({BIG_FILE_NAME}). Это может занять несколько секунд...")
        df_full = pd.read_csv(BIG_FILE_NAME)
        
        # 2. Проверка, что файл достаточно большой
        if len(df_full) < SAMPLE_SIZE:
            sample_df = df_full
            print(f"В файле всего {len(df_full)} строк. Используем все строки.")
        else:
            # 3. Берем случайную выборку (sample)
            print(f"Берем случайную выборку из {SAMPLE_SIZE} строк...")
            # Используем random_state=42 для воспроизводимости
            sample_df = df_full.sample(n=SAMPLE_SIZE, random_state=42)
        
        # 4. Сохраняем маленький файл
        sample_df.to_csv(SMALL_FILE_NAME, index=False)
        
        print(f"--- Успех! ---")
        print(f"Маленький тестовый файл '{SMALL_FILE_NAME}' ({len(sample_df)} строк) создан.")
        print(f"Используйте его для загрузки в Streamlit!")

    except Exception as e:
        print(f"Произошла ошибка при обработке файла: {e}")

if __name__ == "__main__":
    create_sample_file()