#!/usr/bin/env python3
"""
Generate plots from benchmark results.

Reads results/Audio_<N>/summary.csv for the CPU sweep and, when present,
results/GPU_Results/summary.csv for the Metal results.
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def opt_label(level):
    """3 -> '-O3'. The CSV stores 'O3'; formatting it raw produced '-OO3'."""
    return f"-O{level}"


def load_cpu_data(results_dir):
    """Load every Audio_<N>/summary.csv into one frame."""
    frames = []

    for audio_dir in sorted(results_dir.glob('Audio_*')):
        summary_csv = audio_dir / 'summary.csv'
        if not summary_csv.exists():
            continue

        suffix = audio_dir.name.replace('Audio_', '')
        if not suffix.isdigit():
            continue

        df = pd.read_csv(summary_csv)
        if df.empty:
            print(f"  note: {summary_csv.relative_to(results_dir)} has no rows, skipping")
            continue

        df['SampleSize'] = int(suffix)
        frames.append(df)

    if not frames:
        raise ValueError("No non-empty summary.csv files found in results/Audio_*")

    combined = pd.concat(frames, ignore_index=True)

    # OptLevel arrives as the string 'O0'..'O3'; keep it numeric so that
    # max()/sorting are numeric rather than lexicographic.
    combined['OptLevel'] = (
        combined['OptLevel'].astype(str).str.lstrip('Oo').astype(int)
    )
    return combined


def load_gpu_data(results_dir):
    summary_csv = results_dir / 'GPU_Results' / 'summary.csv'
    if not summary_csv.exists():
        return None
    df = pd.read_csv(summary_csv)
    return df if not df.empty else None


def baseline_for(data):
    """Single-thread time for a subset, or None when it wasn't measured."""
    row = data[data['Threads'] == 1]['AvgMs']
    return float(row.values[0]) if len(row) else None


def plot_time_vs_threads(df, output_dir):
    """Execution time vs thread count, one panel per optimization level."""
    opt_levels = sorted(df['OptLevel'].unique())
    sample_sizes = sorted(df['SampleSize'].unique())

    # Grid sized to the data instead of a hardcoded 2x2.
    cols = min(2, len(opt_levels))
    rows = math.ceil(len(opt_levels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows), squeeze=False)
    flat = axes.flatten()

    for idx, opt_level in enumerate(opt_levels):
        ax = flat[idx]
        subset = df[df['OptLevel'] == opt_level]

        for n in sample_sizes:
            data = subset[subset['SampleSize'] == n].sort_values('Threads')
            if data.empty:
                continue
            ax.plot(data['Threads'], data['AvgMs'], marker='o', label=f'N={n:,}')

        ax.set_xlabel('Number of Threads')
        ax.set_ylabel('Average Time (ms)')
        ax.set_title(f'Optimization Level {opt_label(opt_level)}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

    for ax in flat[len(opt_levels):]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_dir / 'time_vs_threads_all.png', dpi=300)
    print(f"Saved: {output_dir / 'time_vs_threads_all.png'}")
    plt.close()


def plot_speedup_vs_threads(df, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))

    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]

    for n in sorted(df['SampleSize'].unique()):
        data = subset[subset['SampleSize'] == n].sort_values('Threads')
        baseline = baseline_for(data)
        if baseline is None:
            continue
        ax.plot(data['Threads'], baseline / data['AvgMs'],
                marker='o', linewidth=2, label=f'N={n:,}')

    max_threads = df['Threads'].max()
    ax.plot([1, max_threads], [1, max_threads], 'k--', alpha=0.5,
            linewidth=2, label='Ideal (linear)')

    ax.set_xlabel('Number of Threads', fontsize=12)
    ax.set_ylabel('Speedup', fontsize=12)
    ax.set_title(f'Speedup vs Threads ({opt_label(best_opt)}, different input sizes)',
                 fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'speedup_vs_threads.png', dpi=300)
    print(f"Saved: {output_dir / 'speedup_vs_threads.png'}")
    plt.close()


def plot_efficiency_vs_threads(df, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))

    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]

    for n in sorted(df['SampleSize'].unique()):
        data = subset[subset['SampleSize'] == n].sort_values('Threads')
        baseline = baseline_for(data)
        if baseline is None:
            continue
        efficiency = (baseline / data['AvgMs']) / data['Threads'] * 100
        ax.plot(data['Threads'], efficiency, marker='o', linewidth=2, label=f'N={n:,}')

    ax.axhline(100, color='k', linestyle='--', alpha=0.5, linewidth=2, label='Ideal (100%)')
    ax.set_xlabel('Number of Threads', fontsize=12)
    ax.set_ylabel('Parallel Efficiency (%)', fontsize=12)
    ax.set_title(f'Parallel Efficiency vs Threads ({opt_label(best_opt)})', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'efficiency_vs_threads.png', dpi=300)
    print(f"Saved: {output_dir / 'efficiency_vs_threads.png'}")
    plt.close()


def plot_time_vs_N(df, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))

    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]

    for threads in sorted(df['Threads'].unique()):
        data = subset[subset['Threads'] == threads].sort_values('SampleSize')
        if data.empty:
            continue
        ax.plot(data['SampleSize'], data['AvgMs'], marker='o',
                linewidth=2, label=f'{threads} thread(s)')

    ax.set_xlabel('Sample Size (N)', fontsize=12)
    ax.set_ylabel('Average Time (ms)', fontsize=12)
    ax.set_title(f'Execution Time vs Input Size ({opt_label(best_opt)})', fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig(output_dir / 'time_vs_N.png', dpi=300)
    print(f"Saved: {output_dir / 'time_vs_N.png'}")
    plt.close()


def plot_opt_level_comparison(df, output_dir):
    max_n = df['SampleSize'].max()
    thread_options = sorted(df['Threads'].unique())
    mid_threads = thread_options[len(thread_options) // 2]

    subset = df[(df['SampleSize'] == max_n) & (df['Threads'] == mid_threads)].sort_values('OptLevel')
    if subset.empty:
        print("  note: no data for the optimization-level comparison, skipping")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels = [opt_label(level) for level in subset['OptLevel']]
    ax.bar(labels, subset['AvgMs'], color=colors[:len(subset)])

    ax.set_xlabel('Optimization Level', fontsize=12)
    ax.set_ylabel('Average Time (ms)', fontsize=12)
    ax.set_title(f'Optimization Level Comparison\n(N={max_n:,}, {mid_threads} threads)',
                 fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'opt_level_comparison.png', dpi=300)
    print(f"Saved: {output_dir / 'opt_level_comparison.png'}")
    plt.close()


def plot_scaling_analysis(df, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]
    sample_sizes = sorted(df['SampleSize'].unique())
    thread_counts = sorted(df['Threads'].unique())[1:]  # baseline is 1 thread

    x = np.arange(len(sample_sizes))
    width = 0.8 / max(len(thread_counts), 1)

    for idx, threads in enumerate(thread_counts):
        speedups, positions = [], []
        for pos, n in zip(x, sample_sizes):
            data = subset[subset['SampleSize'] == n]
            baseline = baseline_for(data)
            row = data[data['Threads'] == threads]['AvgMs']
            if baseline is None or row.empty:
                continue
            speedups.append(baseline / float(row.values[0]))
            positions.append(pos + idx * width)
        ax1.bar(positions, speedups, width, label=f'{threads} threads')

    ax1.set_xlabel('Input Size', fontsize=12)
    ax1.set_ylabel('Speedup', fontsize=12)
    ax1.set_title('Speedup by Input Size and Thread Count', fontsize=14)
    ax1.set_xticks(x + width * len(thread_counts) / 2)
    ax1.set_xticklabels([f'{n:,}' for n in sample_sizes], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, axis='y', alpha=0.3)
    ax1.axhline(1, color='k', linestyle='--', alpha=0.3)

    for threads in thread_counts:
        reductions, sizes = [], []
        for n in sample_sizes:
            data = subset[subset['SampleSize'] == n]
            baseline = baseline_for(data)
            row = data[data['Threads'] == threads]['AvgMs']
            if baseline is None or row.empty:
                continue
            reductions.append((1 - float(row.values[0]) / baseline) * 100)
            sizes.append(n)
        ax2.plot(sizes, reductions, marker='o', linewidth=2, label=f'{threads} threads')

    ax2.set_xlabel('Sample Size (N)', fontsize=12)
    ax2.set_ylabel('Time Reduction (%)', fontsize=12)
    ax2.set_title('Performance Improvement with Parallelization', fontsize=14)
    ax2.set_xscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'scaling_analysis.png', dpi=300)
    print(f"Saved: {output_dir / 'scaling_analysis.png'}")
    plt.close()


def plot_gpu_vs_cpu(df, gpu_df, output_dir):
    """GPU vs best CPU configuration. Skipped when no GPU data was collected."""
    best_opt = df['OptLevel'].max()
    max_threads = df['Threads'].max()
    cpu = (df[(df['OptLevel'] == best_opt) & (df['Threads'] == max_threads)]
           .sort_values('SampleSize'))
    gpu = gpu_df.sort_values('N')

    shared = sorted(set(cpu['SampleSize']) & set(gpu['N']))
    if not shared:
        print("  note: no overlapping sizes between CPU and GPU results, skipping")
        return

    cpu_ms = [float(cpu[cpu['SampleSize'] == n]['AvgMs'].values[0]) for n in shared]
    gpu_ms = [float(gpu[gpu['N'] == n]['AvgMs'].values[0]) for n in shared]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.plot(shared, cpu_ms, marker='o', linewidth=2,
             label=f'CPU ({opt_label(best_opt)}, {max_threads} threads)')
    ax1.plot(shared, gpu_ms, marker='s', linewidth=2, label='GPU (Metal)')
    ax1.set_xlabel('Sample Size (N)', fontsize=12)
    ax1.set_ylabel('Average Time (ms)', fontsize=12)
    ax1.set_title('GPU vs CPU Execution Time', fontsize=14)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3, which='both')

    speedup = [c / g if g > 0 else float('nan') for c, g in zip(cpu_ms, gpu_ms)]
    ax2.plot(shared, speedup, marker='o', linewidth=2, color='#2ca02c')
    ax2.axhline(1, color='k', linestyle='--', alpha=0.5, label='Parity')
    ax2.set_xlabel('Sample Size (N)', fontsize=12)
    ax2.set_ylabel('CPU time / GPU time', fontsize=12)
    ax2.set_title('GPU Speedup over CPU', fontsize=14)
    ax2.set_xscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'gpu_vs_cpu.png', dpi=300)
    print(f"Saved: {output_dir / 'gpu_vs_cpu.png'}")
    plt.close()


def main():
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('results')

    if not results_dir.exists():
        print(f"Error: {results_dir} not found.")
        sys.exit(1)

    output_dir = results_dir / 'plots'
    output_dir.mkdir(exist_ok=True)

    print(f"Loading data from {results_dir}/Audio_*...")
    df = load_cpu_data(results_dir)
    gpu_df = load_gpu_data(results_dir)

    print(f"\nFound {len(df)} measurements across {df['SampleSize'].nunique()} input sizes")
    print(f"Sample sizes: {sorted(df['SampleSize'].unique())}")
    print(f"GPU results: {'yes' if gpu_df is not None else 'none found'}")
    print(f"\nGenerating plots in {output_dir}/...")

    plot_time_vs_threads(df, output_dir)
    plot_speedup_vs_threads(df, output_dir)
    plot_efficiency_vs_threads(df, output_dir)
    plot_time_vs_N(df, output_dir)
    plot_opt_level_comparison(df, output_dir)
    plot_scaling_analysis(df, output_dir)
    if gpu_df is not None:
        plot_gpu_vs_cpu(df, gpu_df, output_dir)

    print(f"\n✓ All plots generated in {output_dir}/")


if __name__ == '__main__':
    main()
