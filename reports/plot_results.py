"""Строит рисунки по сохранённым сводкам без обращений к LLM."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--loads", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = [
        json.loads((folder / "summary.json").read_text()) for folder in (args.baseline, args.candidate)
    ]
    colors = ["#4f67a6", "#24866d"]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )

    def save(figure: plt.Figure, name: str) -> None:
        figure.tight_layout()
        figure.savefig(args.output / (name + ".png"), dpi=170)
        figure.savefig(args.output / (name + ".svg"))
        plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, row in enumerate(summaries):
        value = row["recall_at_5"]["value"]
        axes[0].bar(index, value * 100, color=colors[index])
        axes[0].text(
            index,
            value * 100 + 2,
            f"{row['recall_at_5']['numerator']}/{row['recall_at_5']['denominator']}",
            ha="center",
        )
        tokens = (row["known_input_tokens"] + row["known_output_tokens"]) / row["requests"]
        axes[1].bar(index, tokens, color=colors[index])
        axes[1].text(index, tokens * 1.02, f"{tokens:,.0f}", ha="center")
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Baseline", "Candidate"],
        ylim=(0, 112),
        title="Все обязательные источники в первом top-5",
        ylabel="Доля вопросов, %",
    )
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Baseline", "Candidate"],
        title="Известные токены на запрос",
        ylabel="Вход + выход; неизвестный usage исключён",
    )
    save(figure, "retrieval-and-tokens")

    figure, axis = plt.subplots(figsize=(9, 4))
    x = np.arange(4)
    for index, row in enumerate(summaries):
        values = [
            row[metric][quantile]
            for metric in ("ttft_seconds", "duration_seconds")
            for quantile in ("p50", "p95")
        ]
        axis.bar(x + (index - 0.5) * 0.35, values, 0.35, color=colors[index], label=row["config"])
    axis.set(
        xticks=x,
        xticklabels=["TTFT p50", "TTFT p95", "E2E p50", "E2E p95"],
        ylabel="Секунды",
        title="Запросы оценочных сценариев",
    )
    axis.legend()
    save(figure, "latency")

    loads = [json.loads((folder / "summary.json").read_text()) for folder in args.loads]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, config in enumerate(("baseline", "candidate")):
        rows = sorted((row for row in loads if row["config"] == config), key=lambda row: row["concurrency"])
        if not rows:
            continue
        axes[0].plot(
            [row["concurrency"] for row in rows],
            [row["e2e_seconds"]["p95"] for row in rows],
            "o-",
            color=colors[index],
            label=config,
        )
        axes[1].plot(
            [row["concurrency"] for row in rows],
            [row["success_rate"] * 100 for row in rows],
            "o-",
            color=colors[index],
            label=config,
        )
    axes[0].set(
        xlabel="Параллелизм", ylabel="E2E p95, с", xticks=[1, 4, 8], title="По 30 запросов после прогрева"
    )
    axes[1].set(
        xlabel="Параллелизм",
        ylabel="Успешные запросы, %",
        xticks=[1, 4, 8],
        ylim=(0, 105),
        title="Успех = completed, не оценка качества",
    )
    axes[0].legend()
    axes[1].legend()
    save(figure, "load")


if __name__ == "__main__":
    main()
