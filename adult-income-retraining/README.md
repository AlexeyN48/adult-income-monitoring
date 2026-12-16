# Adult Income — переобучение модели

Для домашней работы № 5 проект готовит исходные данные, модель A и отдельные выборки для переобучения и A/B-теста. Модель предсказывает, превышает ли годовой доход 50 тысяч долларов. Основная метрика — F1 класса `>50K`. Для учебного дрейфа ко всем значениям возраста текущей выборки прибавляется пять лет.

## Запуск в PowerShell

Нужны Docker Desktop с Linux-контейнерами и доступ к сети при первой сборке и загрузке датасета. Команды выполняются из корня этого проекта.

```powershell
docker compose build model
docker compose run --rm model prepare
docker compose run --rm model train
docker compose run --rm model predict configs/example_person.json
docker compose run --rm model age-shift
docker compose run --rm model prepare-batches
```

| Команда | Результат |
| --- | --- |
| `prepare` | Загружает UCI Adult или читает кеш `data/raw/adult.zip`. Удаляет полные дубли, проверяет отсутствие общих записей, сохраняет четыре CSV и `data/processed/data_manifest.json`. |
| `train` | Обучает CatBoost на train. Validation используется для ранней остановки и расчёта F1. Модель сохраняется в `models/model_a.cbm`, метрики и список признаков — в `reports/model_a.json`. |
| `predict` | Загружает сохранённую модель и читает JSON с одной записью. Возвращает вероятность высокого дохода и класс при пороге 0,5. |
| `age-shift` | Создаёт `data/processed/current_age_shift.csv` из исходного current. Меняется только age. Повторный запуск снова даёт сдвиг на пять лет. |

Модель получает 13 признаков. Пол сохранён для анализа групп. Входной JSON содержит только признаки модели. Пример включён в образ. Для прогноза по собственной записи можно сохранить JSON в `data/person.json` и передать путь `data/person.json` команде predict.

## Этап 2. Данные для переобучения и A/B-теста

`prepare-batches` читает исходный `current.csv`, сортирует записи по `row_id` и воспроизводимо делит каждый класс дохода в пропорции примерно 60/40. Seed и доля заданы в `configs/base.yaml`. Каждая запись попадает ровно в одну часть.

| Файлы в `data/processed/batches/` | Назначение |
| --- | --- |
| `retraining_baseline.csv`, `retraining_age_shift.csv` | Вход для детектора дрейфа. При подтверждённом дрейфе пакет со сдвигом пойдёт на обучение модели B. |
| `ab_test_baseline.csv`, `ab_test_age_shift.csv` | Отложенные данные для сравнения моделей A и B. |
| `manifest.json` | Количество строк и меток, параметры сдвига, контрольные суммы CSV. |

У исходного варианта и варианта со сдвигом внутри одной части совпадают `row_id`, метки дохода и все поля, кроме `age`. В варианте `age_shift` к возрасту добавлено пять лет. Доля 60/40 определяет назначение данных. Доли трафика между моделями A и B будут задаваться отдельно.

План коммитов описан в [COMMIT_PLAN.md](docs/COMMIT_PLAN.md).

## Этап 3. Проверка дрейфа в Airflow

Для запуска подготовь данные и пакеты командой `prepare-batches` из предыдущего раздела. Затем запусти Airflow.

```powershell
docker compose up -d airflow
```

DAG `adult_age_drift` запускается каждый день в 00:00 по Ташкенту. По расписанию используется `baseline`. Интерфейс доступен на [Airflow](http://127.0.0.1:8085). Логин — `admin`. Пароль можно посмотреть локально командой `docker compose exec -T airflow cat /opt/airflow/standalone_admin_password.txt`. Для ручной проверки открой DAG, нажми **Trigger DAG**, выбери `scenario` и запусти сначала `baseline`, затем `age_shift`. Те же запуски можно выполнить из PowerShell 7.

```powershell
docker compose exec -T airflow airflow dags trigger adult_age_drift --conf '{"scenario":"baseline"}'
docker compose exec -T airflow airflow dags trigger adult_age_drift --conf '{"scenario":"age_shift"}'
```

В журнале задачи `detect_age_drift` видны средние возрасты `train` и части `current` для переобучения. Airflow проверяет, превышает ли абсолютная разница 3 года. При разнице 3 года или меньше выполняется `skip_retraining`. При разнице больше 3 лет `queue_retraining` сохраняет заявку в `reports/airflow/requests/`. Имя заявки определяется контрольной суммой CSV, поэтому повторная проверка того же пакета даёт прежнюю заявку. Следующая задача передаёт эту заявку сервису PyCaret.

## Этап 4. PyCaret и MLflow

Сначала подготовь данные, модель A и пакеты по командам из начала README. Затем пересобери образ и запусти Airflow. Compose поднимет MLflow и внутренний сервис обучения вместе с ним.

```powershell
docker compose build model
docker compose up -d airflow
```

Запусти DAG `adult_age_drift` вручную с `scenario=age_shift`. После обнаружения дрейфа последовательно выполнятся задачи `queue_retraining`, `train_candidate` и `register_candidate`. Запуск с `baseline` пойдёт по ветке `skip_retraining`.

PyCaret сравнивает логистическую регрессию, случайный лес, LightGBM и градиентный бустинг sklearn на пяти стратифицированных разбиениях. Целевая метка `>50K` кодируется единицей. Для выбора используется бинарный F1 этой метки. До окончательного обучения победитель проверяется на внутренней отложенной части пакета переобучения. Затем PyCaret обучает его на всём пакете, включая эту часть. Выборка A/B остаётся отложенной.

На странице **Experiments** в [MLflow](http://127.0.0.1:5000) открой `adult-income-automl`. Строки сравнения содержат метрики и гиперпараметры алгоритмов. У запуска кандидата есть таблица `comparison.csv`, файл `best_model.pkl` и модель вместе с предобработкой. В **Models → adult-income** CatBoost A получает стадию `Production`, а кандидат B — `Staging`. Повторный запуск для того же проверенного CSV использует сохранённый результат.

MLflow хранит SQLite и артефакты в томе Compose `mlflow-store`. Локальный порт 5000 можно изменить переменной `MLFLOW_PORT`.

## Этап 5. Flask-роутер A/B

После регистрации A и B пересобери образ и запусти роутер. По умолчанию он доступен на http://127.0.0.1:8086. Порт задаётся переменной `ROUTER_PORT`.

```powershell
docker compose build model
docker compose up -d router
```

`POST /predict` принимает `user_id`, объект `features` с 13 входными признаками и необязательный `experiment_id` для отбора записей одного прогона. Полученный из `user_id` хеш определяет корзину от 0 до 9 999. При доле 70/30 первые 7 000 корзин назначаются A, при 50/50 — первые 5 000. Пока доля та же, один идентификатор попадает в одну группу. A обслуживает версию из `Production`, B — версию из `Staging`.

```powershell
$url = 'http://127.0.0.1:8086'
Invoke-RestMethod "$url/traffic"
Invoke-RestMethod "$url/traffic" -Method Put -ContentType 'application/json' -Body '{"a_percent":50}'
$features = Get-Content -Raw configs/example_person.json | ConvertFrom-Json
$body = @{ user_id = 'adult.test:3499'; experiment_id = 'demo'; features = $features } | ConvertTo-Json -Depth 4
Invoke-RestMethod "$url/predict" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$url/traffic" -Method Put -ContentType 'application/json' -Body '{"a_percent":70}'
```

Доля сохраняется после перезапуска контейнера. Ответ прогноза содержит группу, стадию, номер версии модели, вероятность и метку дохода при пороге 0,5. Таблица `predictions` в `reports/ab/router.sqlite3` хранит время и ID запроса, идентификатор пользователя, входные признаки, долю A на момент запроса, группу, стадию, версию, вероятность, метку и HTTP-статус. Журнал и активная доля хранятся в одном файле SQLite.

## Этап 6. A/B-тест на отложенных данных

В MLflow должны быть зарегистрированы A в Production и B в Staging. При работающем Flask-роутере запусти прогон.

```powershell
docker compose build model
docker compose up -d router
docker compose run --rm --entrypoint python model -m adult_retraining.ab_test
```

Команда временно выставляет 50/50 и отправляет все строки `ab_test_age_shift.csv` через `POST /predict`. После прогона восстанавливается предыдущая доля. Скрипт сверяет ответы с записями SQLite по идентификаторам запросов, затем присоединяет истинный доход по `row_id`. В каждом плече используется одна версия модели на протяжении всего прогона.

В каталоге `reports/ab/stage6-age-shift-<id>/` появляются `report.md` и `results.json`. Основной показатель в отчёте — F1 класса `>50K`. Для разницы `F1(B) − F1(A)` строится процентильный 95% интервал по 20 000 бутстрэп-повторам внутри групп. Критерий перевода B в Production — нижняя граница интервала строго выше нуля.

[Отчёт завершённого прогона](docs/AB_TEST_REPORT.md).

## Окружение

Модель A и библиотеки для следующих этапов находятся в образе Python 3.11. Прямые зависимости и ограничения совместимости указаны в `requirements.txt`. Airflow использует отдельный официальный образ, версию можно проверить вручную.

```powershell
docker compose run --rm airflow version
docker compose run --rm --entrypoint python model -m unittest discover -s checks -v
```

Для работы модели A достаточно сервиса `model`.

## Источник

Данные — [UCI Adult](https://doi.org/10.24432/C5XW20), Barry Becker и Ronny Kohavi, 1996, CC BY 4.0. Подготовка данных перенесена из учебного проекта [Adult Income Monitoring](https://github.com/AlexeyN48/adult-income-monitoring). Изменения данных включают очистку категорий, удаление дублей, разбиение выборок и отдельный сценарий сдвига возраста.
