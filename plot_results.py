#!/usr/bin/env python3
"""
Generate plots from benchmark results across all sample sizes.
Reads all summary.csv files from results/Audio_N/ directories.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path

def load_all_data(results_dir):
    """Load all summary.csv files from Audio_N directories."""
    all_data = []
    
    for audio_dir in sorted(results_dir.glob('Audio_*')):
        summary_csv = audio_dir / 'summary.csv'
        if not summary_csv.exists():
            continue
        
        # Extract N from directory name
        n = int(audio_dir.name.replace('Audio_', ''))
        
        # Read summary
        df = pd.read_csv(summary_csv)
        df['SampleSize'] = n
        all_data.append(df)
    
    if not all_data:
        raise ValueError("No summary.csv files found in results/Audio_* directories")
    
    combined = pd.concat(all_data, ignore_index=True)
    return combined

def plot_time_vs_threads(df, output_dir):
    """Plot execution time vs threads for each N and opt level."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    opt_levels = sorted(df['OptLevel'].unique())
    sample_sizes = sorted(df['SampleSize'].unique())
    
    for idx, opt_level in enumerate(opt_levels):
        ax = axes[idx]
        subset = df[df['OptLevel'] == opt_level]
        
        for n in sample_sizes:
            data = subset[subset['SampleSize'] == n].sort_values('Threads')
            ax.plot(data['Threads'], data['AvgMs'], marker='o', label=f'N={n:,}')
        
        ax.set_xlabel('Number of Threads')
        ax.set_ylabel('Average Time (ms)')
        ax.set_title(f'Optimization Level -O{opt_level}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_vs_threads_all.png', dpi=300)
    print(f"Saved: {output_dir / 'time_vs_threads_all.png'}")
    plt.close()

def plot_speedup_vs_threads(df, output_dir):
    """Plot speedup vs threads for each N at best opt level."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Use O3 as reference
    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]
    sample_sizes = sorted(df['SampleSize'].unique())
    
    for n in sample_sizes:
        data = subset[subset['SampleSize'] == n].sort_values('Threads')
        baseline = data[data['Threads'] == 1]['AvgMs'].values[0]
        speedup = baseline / data['AvgMs']
        ax.plot(data['Threads'], speedup, marker='o', linewidth=2, label=f'N={n:,}')
    
    # Ideal speedup
    max_threads = df['Threads'].max()
    ax.plot([1, max_threads], [1, max_threads], 'k--', alpha=0.5, linewidth=2, label='Ideal (linear)')
    
    ax.set_xlabel('Number of Threads', fontsize=12)
    ax.set_ylabel('Speedup', fontsize=12)
    ax.set_title(f'Speedup vs Threads (-O{best_opt}, different input sizes)', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'speedup_vs_threads.png', dpi=300)
    print(f"Saved: {output_dir / 'speedup_vs_threads.png'}")
    plt.close()

def plot_efficiency_vs_threads(df, output_dir):
    """Plot parallel efficiency vs threads for different N."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]
    sample_sizes = sorted(df['SampleSize'].unique())
    
    for n in sample_sizes:
        data = subset[subset['SampleSize'] == n].sort_values('Threads')
        baseline = data[data['Threads'] == 1]['AvgMs'].values[0]
        speedup = baseline / data['AvgMs']
        efficiency = speedup / data['Threads'] * 100
        ax.plot(data['Threads'], efficiency, marker='o', linewidth=2, label=f'N={n:,}')
    
    ax.axhline(100, color='k', linestyle='--', alpha=0.5, linewidth=2, label='Ideal (100%)')
    ax.set_xlabel('Number of Threads', fontsize=12)
    ax.set_ylabel('Parallel Efficiency (%)', fontsize=12)
    ax.set_title(f'Parallel Efficiency vs Threads (-O{best_opt})', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'efficiency_vs_threads.png', dpi=300)
    print(f"Saved: {output_dir / 'efficiency_vs_threads.png'}")
    plt.close()

def plot_time_vs_N(df, output_dir):
    """Plot execution time vs N for different thread counts at best opt."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]
    thread_counts = sorted(df['Threads'].unique())
    
    for threads in thread_counts:
        data = subset[subset['Threads'] == threads].sort_values('SampleSize')
        ax.plot(data['SampleSize'], data['AvgMs'], marker='o', linewidth=2, label=f'{threads} thread(s)')
    
    ax.set_xlabel('Sample Size (N)', fontsize=12)
    ax.set_ylabel('Average Time (ms)', fontsize=12)
    ax.set_title(f'Execution Time vs Input Size (-O{best_opt})', fontsize=14)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_vs_N.png', dpi=300)
    print(f"Saved: {output_dir / 'time_vs_N.png'}")
    plt.close()

def plot_opt_level_comparison(df, output_dir):
    """Compare optimization levels for specific N and thread count."""
    # Pick largest N and middle thread count
    max_n = df['SampleSize'].max()
    mid_threads = sorted(df['Threads'].unique())[len(df['Threads'].unique()) // 2]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    subset = df[(df['SampleSize'] == max_n) & (df['Threads'] == mid_threads)].sort_values('OptLevel')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    ax.bar(subset['OptLevel'].astype(str), subset['AvgMs'], color=colors[:len(subset)])
    
    ax.set_xlabel('Optimization Level', fontsize=12)
    ax.set_ylabel('Average Time (ms)', fontsize=12)
    ax.set_title(f'Optimization Level Comparison\n(N={max_n:,}, {mid_threads} threads)', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'opt_level_comparison.png', dpi=300)
    print(f"Saved: {output_dir / 'opt_level_comparison.png'}")
    plt.close()

def plot_scaling_analysis(df, output_dir):
    """Show how algorithm scales with N and threads."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    best_opt = df['OptLevel'].max()
    subset = df[df['OptLevel'] == best_opt]
    
    # Left: Speedup for each N
    sample_sizes = sorted(df['SampleSize'].unique())
    x = np.arange(len(sample_sizes))
    width = 0.15
    
    thread_counts = sorted(df['Threads'].unique())[1:]  # Skip 1 thread (baseline)
    for idx, threads in enumerate(thread_counts):
        speedups = []
        for n in sample_sizes:
            data = subset[subset['SampleSize'] == n]
            baseline = data[data['Threads'] == 1]['AvgMs'].values[0]
            threaded = data[data['Threads'] == threads]['AvgMs'].values[0]
            speedups.append(baseline / threaded)
        
        ax1.bar(x + idx * width, speedups, width, label=f'{threads} threads')
    
    ax1.set_xlabel('Input Size', fontsize=12)
    ax1.set_ylabel('Speedup', fontsize=12)
    ax1.set_title('Speedup by Input Size and Thread Count', fontsize=14)
    ax1.set_xticks(x + width * len(thread_counts) / 2)
    ax1.set_xticklabels([f'{n:,}' for n in sample_sizes], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, axis='y', alpha=0.3)
    ax1.axhline(1, color='k', linestyle='--', alpha=0.3)
    
    # Right: Time reduction percentage
    for threads in thread_counts:
        reductions = []
        for n in sample_sizes:
            data = subset[subset['SampleSize'] == n]
            baseline = data[data['Threads'] == 1]['AvgMs'].values[0]
            threaded = data[data['Threads'] == threads]['AvgMs'].values[0]
            reduction = (1 - threaded / baseline) * 100
            reductions.append(reduction)
        
        ax2.plot(sample_sizes, reductions, marker='o', linewidth=2, label=f'{threads} threads')
    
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

def main():
    if len(sys.argv) < 2:
        results_dir = Path('results')
    else:
        results_dir = Path(sys.argv[1])
    
    if not results_dir.exists():
        print(f"Error: {results_dir} not found.")
        sys.exit(1)
    
    output_dir = results_dir / 'plots'
    output_dir.mkdir(exist_ok=True)
    
    print(f"Loading data from {results_dir}/Audio_*...")
    df = load_all_data(results_dir)
    
    print(f"\nFound {len(df)} measurements across {len(df['SampleSize'].unique())} input sizes")
    print(f"Sample sizes: {sorted(df['SampleSize'].unique())}")
    print(f"\nGenerating plots in {output_dir}/...")
    
    plot_time_vs_threads(df, output_dir)
    plot_speedup_vs_threads(df, output_dir)
    plot_efficiency_vs_threads(df, output_dir)
    plot_time_vs_N(df, output_dir)
    plot_opt_level_comparison(df, output_dir)
    plot_scaling_analysis(df, output_dir)
    
    print(f"\n✓ All plots generated successfully in {output_dir}/")

if __name__ == '__main__':
    main()
