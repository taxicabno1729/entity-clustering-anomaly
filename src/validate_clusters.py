#!/usr/bin/env python3
"""
Validate entity clustering anomaly data quality.

Checks:
- No null wallet addresses
- Anomaly scores in range 0-100
- Unique wallet addresses
- Cluster sizes > 0
"""

import argparse
import pandas as pd


def validate(df: pd.DataFrame) -> dict:
    """Run data-quality validation on cluster data."""
    results = {"total": len(df), "passed": 0, "failed": [], "notes": []}

    # Score range 0-100
    if "anomaly_score" in df.columns:
        out_of_range = ((df["anomaly_score"] < 0) | (df["anomaly_score"] > 100)).sum()
        if out_of_range > 0:
            results["failed"].append(f"{out_of_range} rows have anomaly_score outside [0,100]")
        else:
            results["passed"] += 1

    # No null wallet addresses
    if "wallet_address" in df.columns:
        null_wallets = df["wallet_address"].isna().sum()
        if null_wallets > 0:
            results["failed"].append(f"{null_wallets} rows have null wallet_address")
        else:
            results["passed"] += 1

    # Unique wallet addresses
    if "wallet_address" in df.columns:
        if df["wallet_address"].nunique() != len(df):
            results["failed"].append("Duplicate wallet_address values found")
        else:
            results["passed"] += 1

    # Cluster size > 0
    if "cluster_size" in df.columns:
        zero_clusters = (df["cluster_size"] <= 0).sum()
        if zero_clusters > 0:
            results["failed"].append(f"{zero_clusters} rows have cluster_size <= 0")
        else:
            results["passed"] += 1

    return results


def main():
    parser = argparse.ArgumentParser(description="Validate clustering anomaly data")
    parser.add_argument("--clusters", required=True, help="Path to clusters CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.clusters)
    results = validate(df)

    print(f"Total entities: {results['total']}")
    print(f"Passed checks: {results['passed']}")
    if results["failed"]:
        print("Failed checks:")
        for f in results["failed"]:
            print(f"  - {f}")
    else:
        print("All checks passed!")


if __name__ == "__main__":
    main()