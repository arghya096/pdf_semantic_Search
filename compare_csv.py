
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_percent(value):
    """Convert values such as '12.5%' into 12.5."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(match.group()) if match else np.nan


def parse_memory_mb(value):
    """Extract container memory usage from values such as '120MiB / 3GiB'."""
    if pd.isna(value):
        return np.nan

    match = re.search(
        r"([\d.]+)\s*(B|KiB|MiB|GiB|KB|MB|GB)",
        str(value),
        re.IGNORECASE
    )

    if not match:
        return np.nan

    amount = float(match.group(1))
    unit = match.group(2).upper()

    factors = {
        "B": 1 / (1024 ** 2),
        "KIB": 1 / 1024,
        "MIB": 1,
        "GIB": 1024,
        "KB": 1000 / (1024 ** 2),
        "MB": 1000 ** 2 / (1024 ** 2),
        "GB": 1000 ** 3 / (1024 ** 2),
    }

    return amount * factors[unit]


def load_data(ingestion_file, resource_file):
    ingestion = pd.read_csv(ingestion_file)
    resources = pd.read_csv(resource_file)

    required_ingestion = {
        "filename", "start_timestamp", "end_timestamp",
        "duration_seconds", "ingestion_status"
    }

    required_resources = {
        "timestamp", "container", "cpu_percent", "memory_usage",
        "memory_percent"
    }

    missing = required_ingestion - set(ingestion.columns)
    if missing:
        raise ValueError(f"Missing ingestion columns: {missing}")

    missing = required_resources - set(resources.columns)
    if missing:
        raise ValueError(f"Missing resource columns: {missing}")

    # Convert ingestion timestamps to local wall-clock time.
    # Resource monitor timestamps are also local wall-clock time.
    local_tz = pd.Timestamp.now().tz
    if local_tz is None:
        from datetime import datetime
        local_tz = datetime.now().astimezone().tzinfo

    for col in ["start_timestamp", "end_timestamp"]:
        ingestion[col] = (
            pd.to_datetime(ingestion[col], utc=True, errors="coerce")
            .dt.tz_convert(local_tz)
            .dt.tz_localize(None)
        )

    resources["timestamp"] = pd.to_datetime(
        resources["timestamp"], errors="coerce"
    )

    ingestion["duration_seconds"] = pd.to_numeric(
        ingestion["duration_seconds"], errors="coerce"
    )

    resources["cpu_pct"] = resources["cpu_percent"].apply(parse_percent)
    resources["memory_pct"] = resources["memory_percent"].apply(parse_percent)
    resources["memory_mb"] = resources["memory_usage"].apply(parse_memory_mb)

    ingestion = ingestion.dropna(
        subset=["start_timestamp", "end_timestamp"]
    ).sort_values("start_timestamp").reset_index(drop=True)

    resources = resources.dropna(
        subset=["timestamp"]
    ).sort_values("timestamp").reset_index(drop=True)

    ingestion["pdf_number"] = np.arange(1, len(ingestion) + 1)

    return ingestion, resources


def build_timeline(ingestion, resources):
    """Associate each resource sample with the current ingestion progress."""
    rows = []

    starts = ingestion["start_timestamp"].tolist()
    ends = ingestion["end_timestamp"].tolist()

    for _, sample in resources.iterrows():
        timestamp = sample["timestamp"]

        completed = sum(end <= timestamp for end in ends)

        active_pdf = None
        for i, (start, end) in enumerate(zip(starts, ends)):
            if start <= timestamp <= end:
                active_pdf = i + 1
                break

        current_count = completed + (1 if active_pdf else 0)

        rows.append({
            **sample.to_dict(),
            "pdfs_completed": completed,
            "pdf_in_progress": active_pdf,
            "pdfs_in_progress_or_completed": current_count
        })

    return pd.DataFrame(rows)


def build_per_pdf_metrics(ingestion, resources):
    """Calculate resource statistics during each PDF's ingestion window."""
    rows = []

    for _, pdf in ingestion.iterrows():
        samples = resources[
            (resources["timestamp"] >= pdf["start_timestamp"]) &
            (resources["timestamp"] <= pdf["end_timestamp"])
        ]

        rows.append({
            "pdf_number": pdf["pdf_number"],
            "filename": pdf["filename"],
            "ingestion_status": pdf["ingestion_status"],
            "duration_seconds": pdf["duration_seconds"],
            "resource_samples": len(samples),
            "avg_cpu_pct": samples["cpu_pct"].mean(),
            "peak_cpu_pct": samples["cpu_pct"].max(),
            "avg_memory_pct": samples["memory_pct"].mean(),
            "peak_memory_pct": samples["memory_pct"].max(),
            "avg_memory_mb": samples["memory_mb"].mean(),
            "peak_memory_mb": samples["memory_mb"].max()
        })

    return pd.DataFrame(rows)


def create_charts(timeline, per_pdf, output_dir):
    # Only show app/container resource rows that have valid CPU measurements.
    plot_data = timeline.dropna(
        subset=["cpu_pct", "memory_pct"]
    ).copy()

    if plot_data.empty:
        print("No usable resource samples found. Skipping charts.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 13))

    # 1. CPU vs PDF count
    axes[0].plot(
        plot_data["pdfs_in_progress_or_completed"],
        plot_data["cpu_pct"],
        marker=".",
        linewidth=1
    )
    axes[0].set_title("Container CPU Usage vs Number of PDFs")
    axes[0].set_xlabel("PDFs in progress or completed")
    axes[0].set_ylabel("CPU usage (%)")
    axes[0].grid(True, alpha=0.3)

    # 2. Memory vs PDF count
    axes[1].plot(
        plot_data["pdfs_in_progress_or_completed"],
        plot_data["memory_pct"],
        marker=".",
        linewidth=1,
        label="Memory (%)"
    )
    axes[1].set_title("Container Memory Usage vs Number of PDFs")
    axes[1].set_xlabel("PDFs in progress or completed")
    axes[1].set_ylabel("Memory usage (%)")
    axes[1].grid(True, alpha=0.3)

    # 3. Ingestion duration vs PDF number
    if not per_pdf.empty:
        axes[2].plot(
            per_pdf["pdf_number"],
            per_pdf["duration_seconds"],
            marker="o",
            linewidth=1
        )
    axes[2].set_title("Individual PDF Ingestion Duration")
    axes[2].set_xlabel("PDF number")
    axes[2].set_ylabel("Duration (seconds)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = output_dir / "loadtest_comparison.png"
    plt.savefig(chart_path, dpi=160)
    plt.close()

    print(f"Chart saved: {chart_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare PDF ingestion and Docker resource usage."
    )
    parser.add_argument("--ingestion", default="ingestion_results.csv")
    parser.add_argument("--resources", default="docker_stats.csv")
    parser.add_argument("--output", default="loadtest_analysis")

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    ingestion, resources = load_data(
        args.ingestion, args.resources
    )

    timeline = build_timeline(ingestion, resources)
    per_pdf = build_per_pdf_metrics(ingestion, resources)

    timeline.to_csv(
        output_dir / "combined_resource_timeline.csv", index=False
    )

    per_pdf.to_csv(
        output_dir / "per_pdf_metrics.csv", index=False
    )

    create_charts(timeline, per_pdf, output_dir)

    print("\n===== LOAD TEST SUMMARY =====")
    print(f"PDFs ingested: {len(ingestion)}")
    print(f"Resource samples: {len(resources)}")

    print("\nIngestion duration:")
    print(ingestion["duration_seconds"].describe())

    print("\nResource usage:")
    print(f"Average CPU: {resources['cpu_pct'].mean():.2f}%")
    print(f"Peak CPU:    {resources['cpu_pct'].max():.2f}%")
    print(f"Average memory: {resources['memory_pct'].mean():.2f}%")
    print(f"Peak memory:    {resources['memory_pct'].max():.2f}%")

    print(f"\nAll output files are in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
