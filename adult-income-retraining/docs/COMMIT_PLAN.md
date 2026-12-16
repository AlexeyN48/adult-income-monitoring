# План коммитов

## Этап 2. Разбиение current

Один коммит `feat: split current into retraining and A/B datasets`.

- `adult_retraining/batches.py` — разбиение по `row_id`, два варианта возраста для каждой части и манифест.
- `adult_retraining/__main__.py`, `configs/base.yaml` — команда `prepare-batches` и доля переобучения 0,6.
- `checks/test_stage2.py` — проверки отсутствия пересечений, повторяемости и сдвига возраста.
- `README.md`, `docs/COMMIT_PLAN.md` — запуск второго этапа и план коммита.

Перед коммитом запусти `docker compose run --rm model prepare-batches` и проверки из README. CSV, модель и отчёты генерируются локально и исключены через `.gitignore`.

## Этап 3. Проверка дрейфа в Airflow

Один коммит `feat: schedule age drift checks in Airflow`.

- `dags/adult_age_drift.py` — ежедневный и ручной запуски, сравнение средних, две ветки и заявка на переобучение.
- `compose.yaml` — запуск Airflow и доступ к данным, отчётам и DAG.
- `README.md`, `docs/COMMIT_PLAN.md` — инструкция запуска и состав коммита.

Перед коммитом проверь, что ручной запуск `baseline` пропускает заявку, `age_shift` создаёт её, а повторная проверка того же пакета использует ту же заявку.

## Этап 4. PyCaret и MLflow

Один коммит `feat: train and register PyCaret staging candidate`.

- `adult_retraining/automl.py` — проверка пакета, сравнение моделей по F1 класса `>50K` и сохранение экспериментов.
- `adult_retraining/registry.py`, `adult_retraining/worker.py` — регистрация A и B и внутренний API для Airflow.
- `dags/adult_age_drift.py`, `compose.yaml`, `configs/base.yaml` — задачи обучения и регистрации, сервисы и настройки AutoML.
- `requirements.txt` — совместимая версия SQLAlchemy для Registry на SQLite.
- `README.md`, `docs/COMMIT_PLAN.md` — запуск этапа и состав коммита.

Перед коммитом проверь, что DAG с `age_shift` сохраняет результат сравнения в MLflow и создаёт B в `Staging`. Повторный запуск должен использовать ту же версию.

## Этап 5. Flask-роутер A/B

Один коммит `feat: serve and log A/B predictions with Flask`.

- `adult_retraining/router.py` — `/predict`, распределение по `user_id`, загрузка версий MLflow, `/traffic` и журнал SQLite.
- `compose.yaml` — запуск роутера.
- `README.md`, `docs/COMMIT_PLAN.md` — команды проверки и план коммита.

В проверке сравни назначение групп при 70/30 и 50/50, стадии и версии в ответах и записи таблицы `predictions`. Файл журнала генерируется локально в `reports/`.

## Этап 6. Итоги A/B-теста

Один коммит `feat: evaluate held-out A/B predictions with bootstrap`.

- `adult_retraining/ab_test.py` — прогон через Flask, сверка с журналом, F1, доверительный интервал и правило решения.
- `docs/AB_TEST_REPORT.md` — агрегированные результаты проверенного прогона и решение по Production.
- `README.md`, `docs/COMMIT_PLAN.md` — команда воспроизведения и состав коммита.

Перед коммитом проверь, что отчёт содержит результаты для всей отложенной выборки и групп с фиксированными версиями моделей. Исходные данные, журнал SQLite и локальные артефакты прогона остаются в папках, указанных в `.gitignore`.
