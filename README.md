# ClipTrace MVP

ClipTrace загружает MP4, расшифровывает речь локальной ASR-моделью и находит
релевантные отрывки по смыслу и точным словам текстового запроса. Результат содержит
таймкоды, фрагмент расшифровки и ranking score; исходное видео воспроизводится через
HTTP Range.

ML-контур работает локально и не отправляет видео во внешний API:

```text
MP4 → faster-whisper → semantic chunks → multilingual-e5-small (ONNX)
query → dense retrieval + PostgreSQL FTS → RRF → multilingual cross-encoder (ONNX)
      → temporal NMS → top-k отрывков → HTML5-плеер
```

## Быстрый запуск

Требуется [Podman Desktop](https://podman-desktop.io/downloads/macos) с запущенной
Podman machine и установленным Compose. Все Python-зависимости зафиксированы в
`uv.lock`.

После первого запуска Podman Desktop завершите onboarding:

1. Установите Podman engine и создайте Podman machine.
2. Откройте `Settings > Resources > Compose` и нажмите `Setup`.
3. Проверьте окружение:

```bash
podman --version
podman machine list
podman compose version
```

Затем из каталога проекта выполните:

```bash
cp .env.example .env
make up
```

Compose поднимает PostgreSQL с pgvector, применяет Alembic-миграции, запускает API
и отдельный ML-worker. Откройте:

- интерфейс — <http://localhost:8000>;
- Swagger API — <http://localhost:8000/docs>.

Проверка состояния:

```bash
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
```

Остановка без удаления named volumes:

```bash
make down
```

Общие логи доступны через `make logs`, только ML-worker — через `make worker-logs`,
состояние контейнеров — через `make ps`.

При первой индексации worker скачает модели в named volume `model_cache`; первый
semantic-поиск дополнительно скачает cross-encoder. Ревизии E5,
cross-encoder и faster-whisper зафиксированы SHA, а размер Whisper задаётся alias `small`.
На Apple Silicon внутри Podman используется ARM64 CPU; Metal/MPS контейнеру не
требуется. Скорость первой обработки зависит от длины видео и ресурсов Podman machine.
Для полного удаления локальных данных явно выполните `podman compose down -v`.

Makefile использует отдельную пустую конфигурацию Compose из `.podman/config.json`.
Она не содержит credentials и не затрагивает пользовательский `~/.docker/config.json`,
в котором после удаления Docker Desktop может остаться неработающий credential helper.

### Переход с Docker Desktop

Docker Desktop и Podman machine используют разные хранилища образов и named
volumes. Старые данные не появятся в Podman автоматически. Не удаляйте прежние
Docker volumes или `Docker.raw`, пока не проверили Podman-версию. Для переноса
нужны логический `pg_dump` PostgreSQL и отдельная копия каталога uploads; если
исходный MP4 сохранился на Mac, его проще безопасно загрузить через интерфейс снова.

## Основной сценарий в интерфейсе

1. Откройте <http://localhost:8000>.
2. Перетащите MP4 в область загрузки или выберите его через диалог.
3. Дождитесь статуса «Индекс готов». Страница обновляет его автоматически.
4. Опишите момент обычной фразой, например «где обсуждают планы на следующий год».
5. Выберите один из найденных отрывков — плеер воспроизведёт только его диапазон.

Недавние загрузки остаются в списке после обновления страницы. Поддерживаются MP4
с H.264/yuv420p и AAC, размером до 500 МБ и длительностью от 1 секунды до 4 часов.

## Работа через API

Загрузка валидного H.264/yuv420p MP4 с AAC-аудиодорожкой длительностью не менее
1 секунды:

```bash
curl -i \
  -F 'title=Demo interview' \
  -F 'file=@./sample.mp4;type=video/mp4' \
  http://localhost:8000/api/v1/videos
```

Идентификатор из ответа используется во всех следующих запросах:

```bash
curl http://localhost:8000/api/v1/videos/<VIDEO_ID>

curl http://localhost:8000/api/v1/videos/<VIDEO_ID>/search-index

curl -X POST \
  -H 'Content-Type: application/json' \
  -d '{"query":"момент, где говорят о провале","limit":5}' \
  http://localhost:8000/api/v1/videos/<VIDEO_ID>/search

curl -X POST \
  http://localhost:8000/api/v1/videos/<VIDEO_ID>/search-index/reindex

curl -i \
  -H 'Range: bytes=0-1023' \
  http://localhost:8000/api/v1/videos/<VIDEO_ID>/content

curl -i -X DELETE http://localhost:8000/api/v1/videos/<VIDEO_ID>
```

До готовности индекса search возвращает `409 SEARCH_INDEX_NOT_READY`. После обработки
ответ имеет `mode="hybrid-transcript"` и содержит до запрошенного `limit` результатов
в порядке cross-encoder-релевантности. `score` — sigmoid-нормализованный ranking score,
а не откалиброванная вероятность.

## Проверки

Команды запускаются в воспроизводимом tools-контейнере. `make test` поднимает
отдельный PostgreSQL-сервис с базой `cliptrace_test` и отдельным named volume:

```bash
make migrate
make test
make lint
make typecheck
make format
```

Тесты никогда не используют рабочую базу `cliptrace`: перед очисткой fixture проверяет
и имя БД в `TEST_DATABASE_URL`, и результат `SELECT current_database()`. При любом
несовпадении suite останавливается до `TRUNCATE`. Тестовый MP4 создаётся локально через
`ffmpeg`; сеть тестам не нужна. Обычный pytest проверяет повторный application lifespan
на той же тестовой БД и upload directory. Полный рестарт контейнеров проверяется отдельно:

```bash
podman compose up -d --build
# загрузить sample.mp4 и сохранить VIDEO_ID
podman compose restart db api
curl http://localhost:8000/api/v1/videos/<VIDEO_ID>
curl http://localhost:8000/api/v1/videos/<VIDEO_ID>/content -o /dev/null
```

### Offline evaluation retrieval

Dense E5 baseline можно проверять на версионированном размеченном наборе через
Recall@k, MRR@k и nDCG@k:

```bash
make eval-retrieval
```

Команда запускает тот же ONNX E5-adapter, что используется приложением, и печатает
JSON-отчёт с агрегированными и per-query результатами. Встроенный
`eval/retrieval_smoke.json` проверяет только evaluation pipeline и **не является
оценкой качества продукта**. Формат разметки и правила интерпретации описаны в
[документации offline evaluation](docs/retrieval-evaluation.md). Текущая команда не
оценивает PostgreSQL FTS, RRF, cross-encoder, temporal NMS или новые границы chunks;
для end-to-end сравнения нужны пересобранные кандидаты и temporal qrels.

## Ручная браузерная проверка

1. Откройте интерфейс, загрузите видео и выполните поиск.
2. Дождитесь готовности индекса и выполните два разных смысловых запроса.
3. Убедитесь, что результаты содержат расшифровку и разные релевантные таймкоды.
4. Нажмите результат: воспроизведение должно начаться и остановиться на его границах.

Backend отдаёт исходное видео с HTTP byte ranges. Ограничение диапазона по времени
выполняет плеер; отдельный физически обрезанный MP4 в MVP не создаётся.

## Конфигурация и режимы

Настройки читаются из environment variables через `pydantic-settings`; полный набор
есть в `.env.example`. Невалидные лимиты, model/worker settings или CORS origins
останавливают создание приложения.

Основные ML-настройки:

- `WHISPER_MODEL=small`, `WHISPER_COMPUTE_TYPE=int8` — локальное распознавание речи;
- `WHISPER_MODEL_REVISION` фиксирует snapshot весов faster-whisper;
- `WHISPER_LANGUAGE` — необязательная фиксация языка; пустое значение включает auto-detect;
- `EMBEDDING_MODEL=intfloat/multilingual-e5-small` — 384-мерные embeddings;
- `EMBEDDING_MODEL_REVISION` фиксирует конкретную ревизию ONNX-модели;
- `RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` — локальный
  multilingual reranker; `RERANKER_ONNX_FILE=auto` выбирает quantized ARM64
  артефакт на Apple Silicon и portable FP32 на остальных CPU;
- `HYBRID_*_CANDIDATE_LIMIT`, `HYBRID_RRF_K` и
  `HYBRID_TEMPORAL_IOU_THRESHOLD` задают candidate pool, fusion и удаление
  перекрывающихся результатов;
- `ML_WORKER_LEASE_SECONDS` и `ML_WORKER_MAX_ATTEMPTS` управляют безопасным захватом job;
- `SEARCH_ENGINE=mock` можно использовать при прямом запуске для изолированной отладки.

`DATABASE_URL` из `.env.example` использует host `db` и предназначен для Compose.
Для прямого запуска с host нужен отдельный URL, например:

```bash
export DATABASE_URL='postgresql+asyncpg://cliptrace:cliptrace@localhost:5432/cliptrace'
export UPLOAD_DIR="$PWD/data/uploads"
uv sync --frozen
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --no-access-log
```

В host-режиме PostgreSQL и `ffprobe` должны быть установлены отдельно. Не смешивайте
host URL с контейнерным host `db`.

## Архитектура

- Endpoint-слой адаптирует HTTP-контракт, включая Range-заголовки, и делегирует
  ресурсную логику application services.
- `VideoService` владеет транзакционными границами загрузки и tombstone-удаления.
- `VideoRepository` отвечает только за SQLAlchemy persistence.
- `LocalStorage` владеет `.part`, UUID-based final files, `.deleting` tombstones,
  безопасным `stat/open` и потоковой выдачей.
- `MediaProbe` запускает фиксированный argv `ffprobe` без shell, ограничивает время и
  объём вывода и нормализует только необходимые поля.
- `SearchService` зависит от `FragmentSearchEngine`; hybrid-реализация объединяет
  exact cosine search E5 и PostgreSQL FTS через RRF, пересортировывает короткий пул
  cross-encoder-моделью и удаляет дубли по temporal IoU.
- `TranscriptIndexWorker` забирает jobs через `FOR UPDATE SKIP LOCKED`, обновляет lease
  heartbeat-ом и атомарно заменяет фрагменты только после успешной индексации.
- `video_search_indexes` хранит независимый от media status жизненный цикл индекса;
  `video_fragments` — таймкоды, transcript, язык и `vector(384)`; функциональный
  GIN-индекс по transcript обслуживает lexical retrieval.
- OCI-образ собирается Podman из `Containerfile`; сервисы описаны стандартным
  Compose-файлом `compose.yaml`.

Приложение не вызывает `create_all()`. Схема создаётся только Alembic-миграцией.
Readiness обращается к таблице `videos`, проверяет запись в upload directory и
исполняемость `ffprobe`.

На startup удаляются старые безопасно распознанные `.part` и orphan UUID-MP4,
а `.deleting` tombstones восстанавливаются или удаляются по состоянию БД. Файлы с
неожиданными именами и symlink не затрагиваются.

## Ограничения и граница безопасности

Поддерживается только MP4-контейнер с H.264, `yuv420p` и AAC-дорожкой. Нет
транскодирования, дедупликации, авторизации и object storage. Текущая модель ищет по
произнесённой речи: чисто визуальный момент, о котором никто не говорит, она не найдёт.
Порог «ничего не найдено» пока не калиброван на продуктовом eval-наборе, поэтому
hybrid retrieval может вернуть слабосвязанный top result. RRF, temporal IoU и размер
candidate pool — стартовые эвристики; функциональные тесты не доказывают quality uplift.

Текущий MVP не имеет authentication и предназначен для локальной разработки или
закрытого demo-окружения. Перед публичным развёртыванием обязательны аутентификация,
ownership-check каждого видео, quota/rate limiting, malware scanning, отдельное
object storage и политика удаления данных.

Лимит upload повторно контролируется во время фактического чтения файла. Перед
публичным развёртыванием тот же body limit необходимо продублировать на reverse
proxy/ingress, чтобы остановить слишком большой multipart body до disk spooling.

### Границы ответа по репликам

В режиме `SEARCH_ENGINE=semantic` можно уточнить начало и конец результата по
смыслу запроса. Для этого выполните миграцию `alembic upgrade head`, загрузите
модель командой `ollama pull qwen3:8b` на машине с Ollama и укажите в окружении
API `BOUNDARY_MODEL=qwen3:8b`. По умолчанию API подключается к
`http://127.0.0.1:11434`. Для API в контейнере задайте `BOUNDARY_OLLAMA_URL`
с адресом Ollama, доступным из контейнера. По этому адресу отправляются запрос
и текст соседних реплик. Пустая настройка модели оставляет поиск по чанкам.

Новый worker сохраняет текст и таймкоды предложений при индексации. Для ранее
загруженного видео доступна переиндексация через
`POST /api/v1/videos/{video_id}/search-index/reindex`. До переиндексации API
возвращает обычные чанки. Эталонные признаки для сравнения двух режимов —
перекрытие интервалов (temporal IoU), пропущенные и лишние секунды.
Для оценки самих границ задайте `SEARCH_RESULT_PADDING_SECONDS=0`.

Reranker выбирает места внутри выбранного видео. Перед первым вызовом селектора
сервер берёт найденный чанк и до четырёх соседних реплик с каждой стороны,
затем добавляет реплики в пределах 60 секунд до начала и после конца чанка,
пока позволяет бюджет контекста. Селектор получает только запрос и окно реплик
с таймкодами и выбирает границы по всему окну. Он может выбрать даже одну реплику
или запросить дальнейшее расширение. При полном ответе сервер берёт таймкоды и
текст от первой выбранной реплики до последней. При явном отсутствии ответа
кандидат исключается. Ранг и score основаны на поисковом чанке. При ошибке
Ollama или исчерпании общего бюджета в 30 секунд API сохраняет уже выбранные
границы и пропускает отвергнутые кандидаты. Оставшиеся места заполняются
исходными чанками с учётом временных дубликатов. При недопустимых границах
выбранного ответа или нехватке контекста кандидат сохраняет исходный интервал.
Проверяйте такие случаи по записи
`Boundary refinement fallback` в логах.

Два русскоязычных примера с ручными границами на 5 и 60 секунд можно проверить
на работающей локальной модели командой
`CLIPTRACE_LIVE_BOUNDARY_MODEL=qwen3:8b uv run pytest -q tests/test_live_answer_boundaries.py`.
Это smoke-тест. Для замера качества сравнивайте режимы на одних и тех же
пользовательских запросах с независимо размеченными таймкодами.
