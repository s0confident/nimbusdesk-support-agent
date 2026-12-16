# Профили развёртывания

## Приложение

Python 3.11/3.12, uv, Docker Compose v2. CPU 4 ядра и RAM 6–8 ГБ для приложения,
PostgreSQL/pgvector, эмбеддингов и Jaeger; доступ в интернет для первой сборки и
загрузки multilingual-e5-small. На macOS нужен запущенный Docker Desktop или Colima.
Для Linux и macOS ARM предусмотрены образы обеих архитектур; сборка подлежит smoke-проверке.

`make up` генерирует непрозрачные токены пользователей, пароль БД и межсервисный
ключ в `.runtime/runtime.json` с правами 0600. Каталог игнорируется Git и Docker.
Повторный запуск сохраняет эти значения. Не публикуйте содержимое этого файла.
Настройка окружения передаётся процессам напрямую; файл с секретами не требуется.

Все опубликованные порты привязаны к loopback. PostgreSQL доступен только в сети Compose.
HTTP-сервис предметной области на 8001 предоставляет чтение с токеном пользователя,
а запись дополнительно требует серверный ключ. Проверки экспериментов используют
отдельный capability-токен и уникальные namespace; обычные запросы не могут выбрать чужой namespace.

## Локальная LLM на отдельной GPU-машине

Ориентир: одна NVIDIA H100 80 ГБ, Qwen/Qwen3-14B BF16, 16K контекст,
до 8 последовательностей, KV-cache в пределах 85% VRAM. Это конфигурация,
а не подтверждённая гарантия скорости: реальные измерения сохраняются в results.
Веса занимают около 28 ГБ, плюс runtime и KV-cache. В JH домашний каталог ограничен,
поэтому окружение и веса находятся в /tmp. После пересоздания инстанса их нужно восстановить.

```bash
python3 -m venv /tmp/nimbusdesk-vllm
source /tmp/nimbusdesk-vllm/bin/activate
PIP_CACHE_DIR=/tmp/nimbusdesk-pip pip install -r configs/vllm-requirements.lock
export HF_HOME=/tmp/nimbusdesk-hf
export ND_MODEL=Qwen/Qwen3-14B
# Возьмите commit из model_info модели и зафиксируйте в своём manifest запуска.
export ND_MODEL_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18
python -m scripts.fetch_model configs/model-files.json /tmp/nimbusdesk-model
export ND_MODEL_PATH=/tmp/nimbusdesk-model
bash scripts/serve_jh.sh
```

Для закрытого окружения задайте HF_ENDPOINT на доступное зеркало перед скачиванием.
Если зеркало поддерживает только ветку main, используйте `--revision main` у fetch_model:
каждый файл всё равно проверяется по SHA-256 LFS либо Git blob ID зафиксированного commit.
Несовпадение останавливает запуск. Кэши vLLM, Triton, TorchInductor и CUDA направлены
в /tmp, телеметрия использования vLLM отключена. В JH с Python из Conda может потребоваться
`export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` перед запуском для совместимости sqlite/ICU.
Адрес зеркала и SSH-доступ являются настройкой конкретного окружения и не нужны
для запуска из внешнего API. Для туннеля со своей машины используйте выданные вам
адрес и jump-host: `ssh -N -L 8080:127.0.0.1:8080 -J <jump-host> <gpu-host>`.
API vLLM слушает только loopback и не публикуется в интернет.
На Linux туннель должен слушать адрес хоста, доступный из Docker (например адрес
внутреннего bridge), а не только loopback. В Colima может потребоваться ND_HOST_GATEWAY
с адресом host.lima.internal. Настройки конкретного ноутбука можно хранить в игнорируемом
.runtime/connection.json; переменные окружения имеют приоритет над ними.

В другом терминале на ноутбуке:

```bash
export ND_LLM_URL=http://host.docker.internal:8080/v1
make up
make seed
make health
make chat
```

vLLM должен поддерживать streaming, tool calling с hermes parser, usage и
parallel_tool_calls=false. Тестовым запросом проверьте вызов инструмента, а не только приветствие.

## Внешний OpenAI-совместимый API

```bash
export ND_LLM_URL=https://your-provider.example/v1
export ND_LLM_FLAVOR=openai
export ND_MODEL='<модель со streaming и tool calling>'
read -rs ND_LLM_API_KEY
export ND_LLM_API_KEY
make up
make seed
make health
```

Модель должна принимать messages/tools, stream, max_tokens, temperature, seed и
parallel_tool_calls=false; поддерживать контекст от 16K и SSE с [DONE]. Для несовместимого
провайдера нужен адаптер. Параметры конкретного vLLM chat template не отправляются в режиме openai.
LLM health проверяет доступность /models отдельно от обязательных зависимостей;
доступность генерации доказывает реальный тест. Изменение ND_MODEL записывается в manifest.

## Ограничения

Один процесс uvicorn — один admission limiter; PostgreSQL обеспечивает конфликт диалога
через атомарное обновление и lease. Масштабирование на несколько процессов требует общего
лимитера и не заявляется. После аварии выполняющийся запрос становится error по deadline;
отмена HTTP закрывает соединение с провайдером, но GPU-сервер может кратко продолжать
вычисления. Удаление локальной истории не является управлением удалённым KV-cache.

`make clean` удаляет volumes только проекта nimbusdesk-hw3 (либо явно выбранного
ND_PROJECT с префиксом nimbusdesk-). Диалоги, память, обращения, индексы и Jaeger-трассы
будут потеряны. Локальные результаты в results и исходные документы сохраняются.
`make down` сохраняет volumes. Между запусками сохраняйте .runtime: без прежних ключей
нельзя прочитать прежнюю БД новым паролем и аутентифицироваться прежними токенами.
