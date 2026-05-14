# MetabolomicsEngine

Pure Python plasma metabolomics pipeline.

## Features
- Differential metabolites (Mann-Whitney + BH FDR)
- PCA score plots
- PLS-DA 5-fold CV (NIPALS, pure NumPy)
- KEGG pathway enrichment (hypergeometric)
- Volcano plots and heatmaps

## Usage
```bash
pip install numpy scipy pandas matplotlib scikit-learn
python metabolomics_engine.py
```

## Results (120 samples, 200 metabolites)
- 33 significant metabolites (FDR<0.05)
- Top: Cysteine (log2FC=+2.29)
- PLS-DA CV accuracy: 100%
