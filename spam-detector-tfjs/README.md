# Spam Detector + Fine-Tuning (TensorFlow/Keras + TensorFlow.js)

Двомовний (UK + EN) детектор спаму з базовим навчанням, fine-tuning та запуском у браузері через TensorFlow.js.

## Структура проєкту
- `notebooks/01_data_exploration.ipynb` — EDA та візуалізація датасету
- `notebooks/02_model_training.ipynb` — препроцесинг, навчання, fine-tuning, метрики
- `notebooks/03_model_conversion.ipynb` — експорт моделі/словника та архівування
- `data/spam_dataset.txt` — датасет (`label<TAB>text`)
- `web/` — інтерфейс (`index.html`, `css/style.css`, `js/app.js`, `model/`)

## Запуск локально
1. Перейти в папку `web`
2. Запустити `python -m http.server 8000`
3. Відкрити `http://localhost:8000`
