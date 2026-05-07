"""
Flash Drought SEM Analysis Code

This code performs Structural Equation Modeling (SEM) analysis to investigate
the driving mechanisms of flash droughts across different climatic zones in China.

Authors: Zhang Mengrou & Fu Jing
Journal: Geophysical Research Letters

Usage:
1. Place standardized CSV files in a folder named 'data' (same directory as this script)
2. CSV files must contain columns: RZSM, VPD, T2M, TP, PET, SSR, SP
3. Data should be standardized (mean=0, std=1) before running
4. Run: python SEM_analysis.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import warnings
import semopy

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "SEM_results")

# Four climatic zones
CLIMATIC_ZONES = ["Arid", "SemiArid", "SemiHumid", "Humid"]

# File naming convention: {zone}_standardized.csv
# Example: Arid_standardized.csv, SemiArid_standardized.csv, etc.

# Variable display names
VAR_NAMES = {
    'T2M': 'T', 'TP': 'P', 'VPD': 'VPD', 'PET': 'PET',
    'SSR': 'SSR', 'SP': 'SP', 'RZSM': 'SM'
}


# ============================================================================
# FUNCTIONS
# ============================================================================

def load_data(zone):
    """Load standardized data for a climatic zone"""
    input_file = os.path.join(DATA_DIR, f"{zone}_standardized.csv")

    try:
        data = pd.read_csv(input_file)
        print(f"Loaded: {input_file}, shape: {data.shape}")

        required_vars = ['RZSM', 'VPD', 'T2M', 'TP', 'PET', 'SSR', 'SP']
        missing = [v for v in required_vars if v not in data.columns]

        if missing:
            print(f"Missing variables: {missing}")
            return None
        return data
    except Exception as e:
        print(f"Error loading {zone}: {e}")
        return None


def effects_decomposition(parameters):
    """Calculate direct, indirect, and total effects"""
    paths = {}
    for _, row in parameters.iterrows():
        if row['op'] == '~':
            key = f"{row['lval']}~{row['rval']}"
            paths[key] = {
                'est': row['Estimate'],
                'pval': row['p-value'],
                'sig': row['p-value'] < 0.05 if not pd.isna(row['p-value']) else False
            }

    X_vars = ['VPD', 'T2M', 'TP', 'PET', 'SSR', 'SP']
    target = 'RZSM'
    results = []

    for var in X_vars:
        # Direct effect
        direct_key = f'{target}~{var}'
        direct = paths.get(direct_key, {}).get('est', 0.0)
        direct_sig = paths.get(direct_key, {}).get('sig', False)

        # Indirect effect
        indirect = 0.0
        for med in X_vars:
            if med != var:
                path1 = f'{med}~{var}'
                path2 = f'{target}~{med}'
                if path1 in paths and path2 in paths:
                    indirect += paths[path1]['est'] * paths[path2]['est']

        total = direct + indirect

        results.append({
            'Variable': var,
            'Direct': direct,
            'Direct_sig': direct_sig,
            'Indirect': indirect,
            'Total': total
        })

    return pd.DataFrame(results)


def run_sem(data, zone):
    """Run SEM analysis for a zone"""
    vars_list = ['VPD', 'T2M', 'TP', 'PET', 'SSR', 'SP']
    target = 'RZSM'

    data_clean = data[vars_list + [target]].dropna()
    if len(data_clean) < 50:
        print(f"Insufficient data for {zone}")
        return None

    print(f"{zone}: n={len(data_clean)}")

    model_spec = """
        RZSM ~ VPD + T2M + TP + PET + SSR + SP
        PET ~ SSR + T2M + VPD
        T2M ~ SSR
        VPD ~ T2M + SSR
        SP ~ T2M + TP
        TP ~~ SSR
    """

    try:
        model = semopy.Model(model_spec)
        model.fit(data_clean)
        params = model.inspect()

        # Calculate R²
        y_pred = model.predict(data_clean)
        y_true = data_clean[target]
        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)

        effects = effects_decomposition(params)

        return {'r2': r2, 'n': len(data_clean), 'effects': effects, 'zone': zone}
    except Exception as e:
        print(f"SEM failed for {zone}: {e}")
        return None


def plot_effects(effects_df, zone, output_dir):
    """Save effect decomposition plot"""
    fig, ax = plt.subplots(figsize=(10, 6))

    vars_plot = effects_df['Variable']
    direct = effects_df['Direct']
    indirect = effects_df['Indirect']
    total = effects_df['Total']

    x = np.arange(len(vars_plot))
    width = 0.25

    ax.bar(x - width, direct, width, label='Direct', color='#FF6B6B', alpha=0.8)
    ax.bar(x, indirect, width, label='Indirect', color='#4ECDC4', alpha=0.8)
    ax.bar(x + width, total, width, label='Total', color='#45B7D1', alpha=0.8)

    ax.set_xlabel('Variable', fontsize=12)
    ax.set_ylabel('Effect Size', fontsize=12)
    ax.set_title(f'{zone}', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([VAR_NAMES.get(v, v) for v in vars_plot])
    ax.legend()
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_file = os.path.join(output_dir, f'{zone}_effects.png')
    plt.savefig(out_file, dpi=300, facecolor='white')
    plt.close()
    print(f"Saved: {out_file}")


def plot_comparison(all_results, output_dir):
    """Create four-panel comparison figure"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    zones_order = ["Arid", "SemiArid", "SemiHumid", "Humid"]

    for idx, zone in enumerate(zones_order):
        ax = axes[idx // 2, idx % 2]

        if zone in all_results:
            df = all_results[zone]['effects']
            direct = df['Direct']
            indirect = df['Indirect']
            vars_plot = df['Variable']

            x = np.arange(len(vars_plot))
            width = 0.35

            ax.bar(x - width / 2, direct, width, label='Direct', color='#FF6B6B', alpha=0.8)
            ax.bar(x + width / 2, indirect, width, label='Indirect', color='#4ECDC4', alpha=0.8)

            ax.set_title(f'{zone} (R²={all_results[zone]["r2"]:.3f})', fontsize=12, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([VAR_NAMES.get(v, v) for v in vars_plot], rotation=45)
            ax.axhline(y=0, color='black', linewidth=0.5)
            ax.grid(True, alpha=0.3)
            if idx == 0:
                ax.legend()
        else:
            ax.text(0.5, 0.5, f'{zone}: No data', ha='center', va='center')
            ax.set_title(zone)

    plt.tight_layout()
    out_file = os.path.join(output_dir, 'Four_Zones_Comparison.png')
    plt.savefig(out_file, dpi=300, facecolor='white')
    plt.close()
    print(f"Saved: {out_file}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("SEM Analysis: Flash Droughts Across Climatic Zones")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(DATA_DIR):
        print(f"\nERROR: Data folder not found: {DATA_DIR}")
        print("Create a folder named 'data' and place your CSV files there.")
        print("Files should be named: Arid_standardized.csv, SemiArid_standardized.csv, etc.")
        return

    all_results = {}

    for zone in CLIMATIC_ZONES:
        print(f"\n--- {zone} ---")
        data = load_data(zone)
        if data is not None:
            result = run_sem(data, zone)
            if result:
                all_results[zone] = result
                plot_effects(result['effects'], zone, OUTPUT_DIR)

                # Print summary
                print(f"  R² = {result['r2']:.4f}")
                for _, row in result['effects'].iterrows():
                    print(
                        f"  {row['Variable']}: Total={row['Total']:.3f} (Direct={row['Direct']:.3f}, Indirect={row['Indirect']:.3f})")

    # Create comparison figure
    if len(all_results) > 0:
        plot_comparison(all_results, OUTPUT_DIR)

        # Save summary table
        summary_data = []
        for zone, res in all_results.items():
            for _, row in res['effects'].iterrows():
                summary_data.append({
                    'Zone': zone,
                    'Variable': row['Variable'],
                    'Direct': row['Direct'],
                    'Indirect': row['Indirect'],
                    'Total': row['Total'],
                    'R2': res['r2'],
                    'N': res['n']
                })

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(os.path.join(OUTPUT_DIR, 'Summary_All_Zones.csv'), index=False)
        print(f"\nSummary saved: {os.path.join(OUTPUT_DIR, 'Summary_All_Zones.csv')}")

    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()