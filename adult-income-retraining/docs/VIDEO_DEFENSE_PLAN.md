# Защита ДЗ № 5 на видео

Ориентир — 9 минут. Подготовь стенд и открой нужные вкладки до записи.

## Проверка по ТЗ

| Требование | Что проверено |
|---|---|
| Airflow и дрейф | DAG `adult_age_drift` запускается по расписанию и вручную. Без сдвига разница средних возрастов 0,485 года, при +5 лет — 5,485 года. При пороге 3 года обучение выполняется только во втором случае. |
| PyCaret и логирование | Четыре алгоритма, пять фолдов и выбор по F1 класса `>50K`. В MLflow есть метрики, гиперпараметры, таблица сравнения, `best_model.pkl` и модель с предобработкой. |
| MLflow Registry | CatBoost A — v1 в `Production`. Gradient Boosting B — v2 в `Staging`. Повторный запуск на том же пакете возвращает v2. |
| Flask и журнал | `/predict` выбирает группу по хешу `user_id`. `/traffic` меняет 70/30 и 50/50. SQLite хранит входные признаки, прогноз, группу и версию модели. |
| A/B и решение | По 3 252 строкам журнала сверены метрики, матрицы ошибок и 95% интервал разницы F1. |
| Воспроизводимость | Конфигурация Compose валидна, все шесть тестов прошли. README описывает запуск, параметры лежат в `configs/base.yaml` и `compose.yaml`. |

Для сдачи нужны запись и ссылка на отдельный публичный репозиторий. Публикация в ходе локальной проверки не подтверждена.

## Перед записью

В PowerShell запусти стенд и проверь контейнеры.

```powershell
Set-Location 'Z:\University\adult-income-retraining'
docker compose up -d airflow router
docker compose ps airflow automl mlflow router
```

Открой [Airflow](http://127.0.0.1:8085), [MLflow](http://127.0.0.1:5000), PowerShell и [отчёт A/B](AB_TEST_REPORT.md). Если стенд поднимается впервые, сначала подготовь данные и модели по [README](../README.md).

## 0:00–0:45. Задача и данные

**На экране** открой README и назови четыре звена — Airflow, PyCaret, MLflow и Flask.

> «Это учебный мониторинг модели дохода на UCI Adult. Положительный класс — доход выше 50 тысяч долларов. Я добавил пять лет к возрасту в текущих данных. Пакеты для переобучения и отложенные данные для A/B разделены по идентификаторам записей».

## 0:45–3:10. Airflow

**На экране** открой DAG `adult_age_drift`. Покажи расписание — каждый день в 00:00 по Ташкенту. В **Trigger DAG** запусти два сценария подряд или используй PowerShell 7.

```powershell
docker compose exec -T airflow airflow dags trigger adult_age_drift --conf '{"scenario":"baseline"}'
docker compose exec -T airflow airflow dags trigger adult_age_drift --conf '{"scenario":"age_shift"}'
```

1. Выбери запуск `baseline` в Grid или Graph. Открой **detect_age_drift → Logs**. Покажи `difference_years ≈ 0,485`, `threshold_years = 3` и `drift_detected = false`. На графе выполнен `skip_retraining`.
2. Переключись на запуск `age_shift`. В журнале покажи `difference_years ≈ 5,485` и `drift_detected = true`. На графе видна цепочка `queue_retraining → train_candidate → register_candidate`.
3. В журнале `register_candidate` покажи `model_version = 2` и `stage = Staging`. Первый сквозной запуск виден в истории под именем `stage4_age_shift`. Повторный запуск на том же файле использует уже сохранённую версию.

> «Airflow сравнивает средний возраст в обучающей выборке и в текущем пакете для переобучения. Без сдвига разница примерно полгода, поэтому обучение пропускается. После сдвига разница превысила три года, и пакет передаётся PyCaret».

## 3:10–4:40. MLflow

1. Открой **Experiments → adult-income-automl**. Найди прогоны четырёх алгоритмов и сравни их по `cv_f1_gt50k`. У Gradient Boosting результат **0,6441**.
2. Открой запуск `staging-candidate` и покажи **Parameters**, **Metrics** и **Artifacts**. В артефактах открой `comparison.csv` и покажи `best_model.pkl`.
3. Перейди в **Models → adult-income**. Покажи A v1 в **Production** и B v2 в **Staging**.

> «PyCaret сравнил четыре алгоритма на пяти фолдах по F1 класса выше 50 тысяч. Gradient Boosting победил среди новых кандидатов. После внутренней проверки он зарегистрирован в Staging и готов к сравнению с CatBoost A».

## 4:40–6:50. Flask и журнал

**На экране** покажи смену доли в PowerShell. Во всех демонстрационных запросах используются одни и те же признаки.

```powershell
$url = 'http://127.0.0.1:8086'
$features = Get-Content -Raw configs/example_person.json | ConvertFrom-Json
function Show-DemoPrediction([string]$Id) {
    $body = @{ user_id = $Id; experiment_id = 'demo-video'; features = $features } | ConvertTo-Json -Depth 4
    Invoke-RestMethod "$url/predict" -Method Post -ContentType 'application/json' -Body $body |
        Select-Object user_id, arm, stage, model_version, probability_gt50k, prediction
}
Invoke-RestMethod "$url/traffic" -Method Put -ContentType 'application/json' -Body '{"a_percent":70}'
Show-DemoPrediction 'adult.test:4'
Invoke-RestMethod "$url/traffic" -Method Put -ContentType 'application/json' -Body '{"a_percent":50}'
Show-DemoPrediction 'adult.test:4'
Show-DemoPrediction 'adult.test:1'
```

При 70/30 `adult.test:4` получает A v1, при 50/50 этот же запрос получает B v2. `adult.test:1` при 50/50 получает A v1. Покажи `arm`, `stage`, `model_version` и прогноз в ответе.

Выведи последние три запроса из SQLite. Поле `features_json` содержит входные данные.

```powershell
docker compose exec -T router python -c "import sqlite3; db=sqlite3.connect('reports/ab/router.sqlite3'); rows=db.execute('SELECT user_id, a_percent, arm, model_version, prediction, features_json FROM predictions WHERE experiment_id = ? ORDER BY requested_at_utc DESC LIMIT 3', ('demo-video',)); print(*rows, sep=chr(10))"
```

> «Хеш идентификатора даёт постоянную корзину. Когда я меняю долю A, меняется граница между группами. Для каждого запроса Flask записывает вход, прогноз и фактическую версию модели».

## 6:50–9:00. Итоговый A/B и решение

Запусти полный прогон заранее или отдельным фрагментом записи, чтобы в кадре было видно завершение `Scored 3252/3252`. Команда выставляет 50/50 на время теста и затем восстанавливает прежнюю долю.

```powershell
docker compose run --rm --entrypoint python model -m adult_retraining.ab_test
```

Покажи [отчёт A/B](AB_TEST_REPORT.md). При настройке 50/50 хеш распределил **1 670** записей в A и **1 582** в B.

> «На отложенных данных F1 модели A составил 0,7255, а модели B — 0,6994. Разница B минус A — минус 2,61 процентного пункта. Мы заранее договорились переводить B в Production, только если весь 95-процентный интервал разницы выше нуля. Здесь интервал от минус 7,91 до плюс 2,67 пункта и включает ноль. Преимущество B не подтверждено, поэтому A остаётся в Production, а B — в Staging».

Если спросят про дополнительные проверки из ТЗ, для **accuracy** по тому же журналу получились `p ≈ 0,367` по t-тесту Уэлча и `p ≈ 0,366` по χ² для «верно/ошибка». Они относятся к доле верных прогнозов. Для решения использован бутстрэп разницы F1. Из прикладных показателей можно показать recall и число пропущенных случаев высокого дохода. Данных о конверсии, выручке и вовлечённости в этом прогоне нет.
