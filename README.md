# Teaching an AI to Smell

This project trains a small graph neural network to predict how a molecule smells. You give it a SMILES string, and it returns odor words such as `vanilla`, `mint`, or `sulfurous`.

The model is OpenPOM, a community version of the Principal Odor Map. It was trained on 4,983 molecules with 138 odor labels.

## Results from the 5-epoch run

| Split | Size |
| --- | --- |
| Train | 3,955 |
| Validation | 522 |
| Test | 506 |

| Metric | Score |
| --- | --- |
| Validation ROC-AUC after epoch 5 | 0.821 |
| Test ROC-AUC | 0.806 |

The full OpenPOM ensemble target is about 0.887. This notebook is the first working GPU run, not the final trained model.

![Training curve](figures/training_curve.png)

## Example predictions

Vanillin already looks close to its real smell: sweet, spicy, phenolic, vanilla.

![Vanillin prediction](figures/vanillin_prediction.png)

Butyric acid and ethanol still show noise after only 5 epochs.

![Butyric acid prediction](figures/butyric_acid_prediction.png)

![Ethanol prediction](figures/ethanol_prediction.png)

## Smell gallery

These are catalog smell words for a few familiar molecules.

![Smell gallery](figures/smell_gallery.png)

## Odor map

The plot below uses 256-D odor embeddings, projected to 2D with UMAP and colored by smell family.

![Odor map](figures/odor_map.png)

Vanillin sits near other vanilla-like molecules.

![Vanillin neighbors](figures/vanillin_panel.png)

## How to run it

1. Open `odo.ipynb` in Google Colab.
2. Choose a GPU runtime.
3. Upload `dgl-2.4.0.th24.cu121-py312_0.tar.bz2` to `/content/`.
4. Run the notebook from top to bottom.

The notebook clones [OpenPOM](https://github.com/ARY2260/openpom), trains `MPNNPOMModel`, and plots predictions.

## Files

| File | What it is |
| --- | --- |
| `odo.ipynb` | Training notebook with saved results |
| `figures/` | Plots used on this page |
| `openpom_project_summary.md` | Notes from getting the Colab GPU stack working |

## Limits

The model predicts odor quality for single molecules. It does not predict strength or mixtures. The labels come from fragrance and flavor catalogs, so they are noisy.
