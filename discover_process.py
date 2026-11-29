from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

SEPARATOR = " > "
HERE = Path(__file__).resolve().parent


def load_events(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")

    df["EventIndex"] = pd.to_numeric(df["EventIndex"], errors="raise")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="raise")

    df = df.sort_values(["ProcessInstanceId", "EventIndex"], kind="stable")
    return df


def check_data(df: pd.DataFrame) -> None:
    assert df["EventId"].is_unique, "EventId должен быть уникальным"
    assert not df.duplicated(["ProcessInstanceId", "EventIndex"]).any(), \
        "Внутри заявки EventIndex не должен повторяться"

    # EventIndex должен идти подряд: 1, 2, 3, ...
    for pid, group in df.groupby("ProcessInstanceId"):
        expected = list(range(1, len(group) + 1))
        assert group["EventIndex"].tolist() == expected, \
            f"EventIndex идёт не подряд в заявке {pid}"

    assert df.groupby("ActivityName")["ActivityId"].nunique().max() == 1, \
        "Одно название активности связано с несколькими ActivityId"


def build_routes(df: pd.DataFrame) -> pd.Series:
    return df.groupby("ProcessInstanceId")["ActivityName"].apply(list)


def build_variants(routes: pd.Series) -> pd.DataFrame:
    route_strings = routes.apply(lambda activities: SEPARATOR.join(activities))
    counts = route_strings.value_counts()
    total = len(routes)

    variants = pd.DataFrame({
        "Variant": [f"V{i}" for i in range(1, len(counts) + 1)],
        "Route": counts.index,
        "NumberOfCases": counts.values,
        "Share": [round(int(n) / total, 3) for n in counts.values],
    })

    assert int(variants["NumberOfCases"].sum()) == total
    return variants


def build_transitions(routes: pd.Series) -> pd.DataFrame:
    counter = Counter()
    for activities in routes:
        counter.update(zip(activities, activities[1:]))

    rows = [
        {"SourceActivity": source, "TargetActivity": target, "Count": count}
        for (source, target), count in counter.items()
    ]
    transitions = pd.DataFrame(rows)
    transitions = transitions.sort_values(["SourceActivity", "TargetActivity"])
    return transitions.reset_index(drop=True)


def build_summary(df: pd.DataFrame, routes: pd.Series,
                  variants: pd.DataFrame, transitions: pd.DataFrame) -> dict:
    first_events = df.groupby("ProcessInstanceId").first()
    last_events = df.groupby("ProcessInstanceId").last()

    activity_counts = {str(k): int(v) for k, v in df["ActivityName"].value_counts().items()}
    start_counts = {str(k): int(v) for k, v in first_events["ActivityName"].value_counts().items()}
    end_counts = {str(k): int(v) for k, v in last_events["ActivityName"].value_counts().items()}
    end_results = {str(k): int(v) for k, v in last_events["Result"].value_counts().items()}

    action_results = (
        df[df["EventType"] == "task_completed"]
        .groupby(["ActivityName", "Result"])
        .size()
        .unstack(fill_value=0)
    )
    action_results = {
        str(activity): {str(result): int(count) for result, count in row.items()}
        for activity, row in action_results.iterrows()
    }

    returns = df[df["Result"] == "return"].groupby("ProcessInstanceId").size()
    return_distribution = {str(k): int(v) for k, v in returns.value_counts().sort_index().items()}

    final_result = last_events["Result"]
    amount = df.groupby("ProcessInstanceId")["Amount"].first()
    has_extra = df[df["ActivityName"] == "Дополнительное согласование"]["ProcessInstanceId"].unique()
    fulfilled_ids = final_result[final_result == "fulfilled"].index

    extra_fulfilled = [pid for pid in fulfilled_ids if pid in has_extra]
    no_extra_fulfilled = [pid for pid in fulfilled_ids if pid not in has_extra]

    extra_amounts = amount.loc[extra_fulfilled]
    no_extra_amounts = amount.loc[no_extra_fulfilled]

    route_strings = routes.apply(lambda activities: SEPARATOR.join(activities))
    examples = {}
    for route in variants["Route"]:
        examples[str(route)] = route_strings[route_strings == route].index[:2].tolist()

    summary = {
        "events": int(len(df)),
        "processes": int(len(routes)),
        "activity_counts": activity_counts,
        "start_activities": start_counts,
        "end_activities": end_counts,
        "end_results": end_results,
        "action_results": action_results,
        "transitions": [
            {
                "source": str(row.SourceActivity),
                "target": str(row.TargetActivity),
                "count": int(row.Count),
            }
            for row in transitions.itertuples()
        ],
        "variants": [
            {
                "Variant": str(row.Variant),
                "Route": str(row.Route),
                "NumberOfCases": int(row.NumberOfCases),
                "Share": float(row.Share),
            }
            for row in variants.itertuples()
        ],
        "variant_examples": examples,
        "returns": {
            "return_events": int((df["Result"] == "return").sum()),
            "cases_with_returns": int(len(returns)),
            "distribution_returns_per_case": return_distribution,
            "max_returns_per_case": int(returns.max()) if len(returns) else 0,
        },
        "additional_approval": {
            "fulfilled_with_extra": int(len(extra_fulfilled)),
            "fulfilled_without_extra": int(len(no_extra_fulfilled)),
            "min_amount_with_extra": float(extra_amounts.min()) if len(extra_amounts) else None,
            "max_amount_without_extra": float(no_extra_amounts.max()) if len(no_extra_amounts) else None,
            "note": "Граница около 150000 наблюдена по данным; точный внутренний порог не доказан.",
        },
    }
    return summary


def write_text_summary(summary: dict, path: Path) -> None:
    """Сохранить короткую текстовую сводку для отчёта."""
    lines = []
    lines.append(f"Событий: {summary['events']}")
    lines.append(f"Заявок: {summary['processes']}")
    lines.append(f"Полных вариантов: {len(summary['variants'])}")
    lines.append(f"Непосредственных переходов: {len(summary['transitions'])}")
    lines.append("")

    lines.append("Начала:")
    for name, count in summary["start_activities"].items():
        lines.append(f"  {name}: {count}")
    lines.append("")

    lines.append("Окончания:")
    for name, count in summary["end_activities"].items():
        lines.append(f"  {name}: {count}")
    lines.append("")

    lines.append("Варианты:")
    for variant in summary["variants"]:
        lines.append(f"  {variant['Variant']}: {variant['NumberOfCases']} заявок, доля {variant['Share']}")
        lines.append(f"    {variant['Route']}")
    lines.append("")

    lines.append("Переходы:")
    for transition in summary["transitions"]:
        lines.append(f"  {transition['source']} -> {transition['target']}: {transition['count']}")
    lines.append("")

    returns = summary["returns"]
    lines.append(f"Возвратов всего: {returns['return_events']}")
    lines.append(f"Заявок с возвратами: {returns['cases_with_returns']}")
    lines.append(f"Распределение возвратов: {returns['distribution_returns_per_case']}")
    lines.append("")

    extra = summary["additional_approval"]
    lines.append(f"Успешных с доп. согласованием: {extra['fulfilled_with_extra']}")
    lines.append(f"Успешных без доп. согласования: {extra['fulfilled_without_extra']}")
    lines.append(f"Мин. сумма с доп. согласованием: {extra['min_amount_with_extra']}")
    lines.append(f"Макс. сумма без доп. согласования: {extra['max_amount_without_extra']}")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Простой анализ журнала событий")
    parser.add_argument("--input", type=Path, default=HERE / "data" / "1_students.csv")
    parser.add_argument("--outdir", type=Path, default=HERE)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    df = load_events(args.input)
    check_data(df)

    routes = build_routes(df)
    variants = build_variants(routes)
    transitions = build_transitions(routes)
    summary = build_summary(df, routes, variants, transitions)

    variants.to_csv(args.outdir / "variants.csv", index=False, encoding="utf-8")
    transitions[["SourceActivity", "TargetActivity"]].to_csv(
        args.outdir / "student_transitions.csv", index=False, encoding="utf-8"
    )

    (args.outdir / "process_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_text_summary(summary, args.outdir / "analysis_summary.txt")

    print(f"Заявок: {summary['processes']}")
    print(f"Событий: {summary['events']}")
    print(f"Вариантов: {len(summary['variants'])}")
    print(f"Переходов: {len(summary['transitions'])}")
    print("Сохранены: variants.csv, student_transitions.csv, process_metrics.json, analysis_summary.txt")


if __name__ == "__main__":
    main()
