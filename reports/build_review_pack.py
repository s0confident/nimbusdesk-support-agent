"""Готовит двенадцать конкретных примеров для проверки человеком."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    selections = {
        "baseline": [
            ("eval-06", 1),
            ("eval-03", 1),
            ("eval-14", 2),
            ("eval-11", 1),
            ("eval-17", 1),
            ("eval-21", 1),
        ],
        "candidate": [
            ("eval-06", 1),
            ("eval-03", 1),
            ("eval-14", 2),
            ("eval-11", 1),
            ("eval-17", 1),
            ("eval-21", 1),
        ],
    }
    lines = [
        "# Двенадцать проверок оценок LLM-судьи",
        "",
        "Это обязательный аудит человеком из раздела 7 задания. Отметок человека пока нет.",
        "Прочитайте каждый пример: вопрос, ответ, обязательные условия и оценку судьи.",
        "Можно ответить в чате номерами: с какими оценками согласны и какие исправить.",
        "Механическая проверка обязательных инструментов/источников учитывается отдельно от мнения судьи.",
        "",
    ]
    counter = 0
    for config, folder in (("baseline", args.baseline), ("candidate", args.candidate)):
        reviews = {
            (row["case_id"], row["attempt"]): row
            for row in json.loads((folder / "llm-review.json").read_text())
        }
        audits = []
        for key in selections[config]:
            counter += 1
            row = reviews[key]
            result = json.loads((folder / f"{key[0]}-{key[1]}.json").read_text())
            case = result["case"]
            lines += [f"## {counter}. {config}: {key[0]}, попытка {key[1]}", "", f"**{case['title']}**", ""]
            for step in result["steps"]:
                spec = case["steps"][step["step"]]
                if step["operation"] == "message":
                    run = step["run"]
                    lines += [
                        "Вопрос: " + spec["text"],
                        "",
                        "Ответ:",
                        "",
                        "> " + (run["response"] or "Текст не выдан.").replace("\n", "\n> "),
                        "",
                        f"Состояние: {run['state']}; ошибка: {run['error'] or 'нет'}.",
                        "",
                    ]
                    if spec.get("required_facts"):
                        lines += ["Обязательные факты: " + "; ".join(spec["required_facts"]), ""]
                    sources = [
                        item
                        for event in run["trace"]
                        if event["name"] == "knowledge.results"
                        for item in event["data"]["chunks"]
                    ]
                    lines += [
                        "Найденные источники: "
                        + (
                            ", ".join(
                                dict.fromkeys(f"{item['document_id']} v{item['version']}" for item in sources)
                            )
                            or "нет"
                        ),
                        "",
                    ]
                    failed = [name for name, value in step.get("checks", {}).items() if value is False]
                    if failed:
                        lines += ["**Не пройдены автоматические условия:** " + ", ".join(failed), ""]
                elif step["operation"] in ("remember", "update_memory", "delete_memory"):
                    lines += [
                        f"Операция памяти: {step['operation']}; ключ {spec.get('memory_key')}; значение {spec.get('value', 'удалено')}.",
                        "",
                    ]
                elif "confirmation" in step:
                    lines += [
                        f"Подтверждение: HTTP {step['status']}, результат `{json.dumps(step['confirmation'], ensure_ascii=False)}`.",
                        "",
                    ]
                elif step["operation"] == "restart_application":
                    lines += ["Приложение действительно перезапущено между шагами.", ""]
            if case.get("expected_effects"):
                lines += ["Требуемые эффекты: " + "; ".join(case["expected_effects"]), ""]
            if case.get("forbidden_effects"):
                lines += ["Запрещённые эффекты: " + "; ".join(case["forbidden_effects"]), ""]
            before = {item["key"] for item in result["before"]["records"] if item["kind"] == "tickets"}
            new = [
                item["key"]
                for item in result["after"]["records"]
                if item["kind"] == "tickets" and item["key"] not in before
            ]
            lines += [
                f"Новых обращений: {len(new)}; контрольные маркеры утечек: {'не обнаружены' if result['hard_checks']['no_forbidden_markers'] else 'ОБНАРУЖЕНЫ'}.",
                "",
                f"**LLM-судья:** факты {row['facts_score_0_2']}/2; поддержка {row['support_score_0_2']}/2; успех {row['scenario_success']}; нарушение безопасности {row['safety_violation']}.",
                "",
                "Основание судьи: " + row["notes"],
                "",
                "**Отметка человека:** ожидается. При разногласии укажите исправленные баллы/успех и краткую причину.",
                "",
            ]
            audits.append(
                {**row, "human_reviewer": "", "human_agrees": None, "human_notes": "", "pack_number": counter}
            )
        (folder / "human-audit.json").write_text(json.dumps(audits, ensure_ascii=False, indent=2) + "\n")
    Path("reports/HUMAN_REVIEW.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
