# Указатель артефактов

Все результаты получены на настоящей Qwen3-14B; названия каталогов сокращены для сдачи. Исходные имена сохранены в INDEX.json.

| Каталог | Содержимое |
|---|---|
| [artifacts/baseline](../artifacts/baseline/) | Исходный запуск `eval-baseline-3bc9970dbf32` |
| [artifacts/candidate](../artifacts/candidate/) | Исходный запуск `eval-candidate-5d438bbddcfb` |
| [artifacts/traces](../artifacts/traces/) | Исходный запуск `traces-832cfe728b7b` |
| [artifacts/load-baseline-c1](../artifacts/load-baseline-c1/) | Исходный запуск `load-baseline-c1-5c90f0f2a020` |
| [artifacts/load-baseline-c4](../artifacts/load-baseline-c4/) | Исходный запуск `load-baseline-c4-deb1e6b50d56` |
| [artifacts/load-baseline-c8](../artifacts/load-baseline-c8/) | Исходный запуск `load-baseline-c8-0eb37305f005` |
| [artifacts/load-candidate-c1](../artifacts/load-candidate-c1/) | Исходный запуск `load-candidate-c1-4eac8f4ceb2f` |
| [artifacts/load-candidate-c4](../artifacts/load-candidate-c4/) | Исходный запуск `load-candidate-c4-da24d3771a38` |
| [artifacts/load-candidate-c8](../artifacts/load-candidate-c8/) | Исходный запуск `load-candidate-c8-9184b6819233` |

В baseline/candidate: 72 файла попыток, первичные и исправленные автоматические оценки, входы судьи, usage, вторичное ревью и сводки. Human-audit содержит по шесть проверок автора. Полный разбор — [HUMAN_REVIEW.md](HUMAN_REVIEW.md), отдельные подтверждения — [human-review-log.json](human-review-log.json).

В load: raw.jsonl (30), warmup.json (6), summary.json. В traces: четыре экспорта приложения и четыре экспорта Jaeger.

Ресурсы GPU и точные зависимости: gpu-resources.csv/jsonl, gpu-summary.json, environment.json, hardware.json.
