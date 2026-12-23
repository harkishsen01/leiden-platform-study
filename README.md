# Leiden clustering across operating systems

With the same input and the same integer `random_state`, `sc.tl.leiden(flavor="igraph")` in Scanpy 1.13.0 gives different clusters on Windows than on Linux and macOS. Scanpy feeds igraph random bits from `numpy.random.RandomState.tomaxint()`, whose range follows the C `long` type: 32 bits on Windows, 64 bits elsewhere. The issue is reported as [scverse/scanpy#4614](https://github.com/scverse/scanpy/issues/4614).

This repository runs the same clustering natively on four GitHub-hosted platforms and compares the labels.

## What the workflow does

1. The `graphs` job, on Linux, preprocesses three public datasets (PBMC 3k, Paul et al. 2015 and Scanpy's reduced PBMC 68k) and saves each neighbour graph.
2. The `cluster` job runs on Linux x86, Linux Arm, macOS Arm and Windows x86. It runs Leiden with 30 seeds at resolutions 0.5, 1.0 and 2.0 on three graphs and with two random sources.
   - Graphs: `shared` (the saved graph, so only the random stream can differ), `native` (computed on that platform) and `native_r4` (native, edge weights rounded to four decimals).
   - Random sources: `stock` (Scanpy's bridge) and `portable` (a source built on Python's `random.Random`, the same on every platform).
   - On Linux x86 it also clusters with the Windows stream emulated, to check the emulation against native Windows.
   - It then installs Scanpy at commit `1dd3478`, which contains the fix from [scverse/scanpy#4618](https://github.com/scverse/scanpy/pull/4618), and clusters the shared graphs again with Scanpy's own random source.
3. The `compare` job compares every platform with Linux x86 and writes `SUMMARY.md`, `summary.csv` and `summary.json`. The summary also appears on the workflow run's page.

## Running it

Push to `main`, or open the Actions tab, choose "Leiden across platforms" and click "Run workflow". A run takes roughly 10 to 20 minutes. Download the `summary` artifact for the tables and raw labels.

To run one platform locally:

```
pip install -r requirements.txt
python study/run_platform.py build-graphs --out graphs.npz
python study/run_platform.py cluster --graphs graphs.npz --tag local --out results-local.npz
```

## Expected outcome

With the shared graph, the stock source should differ between Windows and the other platforms and the portable source should agree everywhere. With the fixed Scanpy, Windows should match Linux and Linux should match its own results from Scanpy 1.13.0. The native graphs show whether floating-point differences between platforms also change the labels.

## Emulation sweep

The `emulation` folder holds the single-machine experiments behind the paper's tables and figure. They run on Linux and emulate the Windows random stream.

- `sweep.py` clusters PBMC 3k with 30 seeds at three resolutions on the Linux and the emulated Windows stream, compares marker genes for ten seeds, and clusters synthetic data. It writes `sweep_results.json`.
- `seedctl.py` compares two seeds on Linux, as a control. It writes `seed_control.json`. Run it from the `emulation` folder, because it reuses helpers from `sweep.py`.
- `make_figure.py` draws `fig_moved.pdf` from the two result files.

The result files from the paper's runs are included.

## Licence

MIT. Datasets are downloaded from their public sources by Scanpy and are not redistributed here.
