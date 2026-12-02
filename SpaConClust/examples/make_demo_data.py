"""Generate a small synthetic input for the SpaConClust command-line demo."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output AnnData file with an .h5ad extension")
    args = parser.parse_args()
    if args.output.suffix != ".h5ad":
        parser.error("Use a filename ending in .h5ad.")
    if args.output.exists():
        parser.error("Output already exists. Choose a new filename.")

    rng = np.random.default_rng(42)
    x, y = np.meshgrid(np.arange(10), np.arange(10))
    coords = np.column_stack((x.ravel(), y.ravel()))
    domains = (coords[:, 0] >= 5) + 2 * (coords[:, 1] >= 5)
    n_genes = 200
    rates = rng.uniform(0.8, 5, size=(len(domains), n_genes))
    for domain in range(4):
        rates[domains == domain, domain * 25:(domain + 1) * 25] += 4

    obs = pd.DataFrame(
        {"ground_truth": pd.Categorical([f"domain_{domain}" for domain in domains])},
        index=[f"spot_{i:03d}" for i in range(len(domains))],
    )
    var = pd.DataFrame(index=[f"gene_{i:03d}" for i in range(n_genes)])
    data = ad.AnnData(
        rng.poisson(rates).astype(np.float32),
        obs=obs,
        var=var,
        obsm={"spatial": coords.astype(np.float32)},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
