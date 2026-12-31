# Teaching an AI to Smell (OpenPOM) — Project Summary & Roadmap

*Focus: Molecular odor-prediction model only (excluding the BME688 gas sensor hardware track).*

---

## 1. What We Did So Far

### Environment Setup & Troubleshooting (Google Colab, Python 3.12)
We hit and resolved several real-world dependency issues before getting a clean GPU stack running:

1. **PyTorch / `transformers` import crash (`NameError: name 'nn' is not defined`)**
   - Initially pinning `torch==2.2.1` conflicted with Colab's pre-installed `transformers >= 5.0.0`, which expects `torch >= 2.4`. When `transformers` disabled PyTorch, `transformers/integrations/accelerate.py` still evaluated `list[nn.Module]` at import time.
   - Resolved initially by pinning `transformers<4.53.0`, and later permanently bypassed by upgrading to `torch==2.4.0`.

2. **PyTorch / `torchao` mismatch (`AttributeError: needs_fixed_stride_order`)**
   - Colab's pre-installed `torchao` used `torch._C.Tag.needs_fixed_stride_order`, which did not exist in PyTorch 2.2.1.
   - Removed it with `!pip uninstall -y torchao` (not needed by `dgl`, `deepchem`, or `openpom`).

3. **DGL CPU-only build & `data.dgl.ai` outage**
   - `!pip install dgl==2.1.0` installed a CPU-only wheel from PyPI, causing `Device API cuda is not enabled` on `g.to("cuda")`.
   - Attempting to install from `data.dgl.ai` failed with DNS `NameResolutionError` because the `dgl.ai` domain registration expired in November 2026.

4. **Working GPU Fix via Anaconda (`dglteam`)**
   - Downloaded `dgl-2.4.0.th24.cu121-py312_0.tar.bz2` (281.09 MB, `linux-64`, Python 3.12, PyTorch 2.4, CUDA 12.1) from the `dglteam/dgl` channel on Anaconda.org.
   - Installed matching PyTorch: `torch==2.4.0` from `https://download.pytorch.org/whl/cu121` with `numpy<2`.
   - Extracted the conda tarball into Colab's `/usr/local/lib/python3.12/dist-packages/` and copied `lib/lib*` (specifically `libdgl.so`) into `/usr/local/lib/python3.12/dist-packages/dgl/` after hitting `RuntimeError: Cannot find the files` for `libdgl.so`.
   - **Verified working stack:**
     ```text
     PyTorch: 2.4.0+cu121 | DGL: 2.4.0+cu121 | CUDA available: True
     CPU ok: 3
     GPU ok: cuda:0
     ```

### Repository, Data Prep & Code Fixes
1. Cloned `https://github.com/ARY2260/openpom.git`.
2. Loaded `openpom/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv` (**4,983 molecules, 138 odor labels**) using `GraphFeaturizer`.
3. Fixed two compatibility issues in the starter code:
   - Imported `IterativeStratifiedSplitter` from `openpom.utils.data_utils` (not `openpom.utils.splitters`).
   - Removed `seed=1` from `splitter.train_valid_test_split(...)` because newer `scikit-learn` raises `ValueError` when `random_state` is set while `shuffle=False`.
4. **Generated 80/10/10 stratified split:**
   - Train: **3,955** molecules
   - Validation: **522** molecules
   - Test: **506** molecules
5. Computed class-imbalance ratios (`get_class_imbalance_ratio(train_ds)`) so rare odor words receive appropriate loss weight.

### First Model Run & Smoke-Test Predictions
- Trained `MPNNPOMModel` on GPU (`cuda:0`) for the initial **5-epoch smoke test** (`batch_size=128`, `num_step_message_passing=5`, `readout_type="set2set"`, `ffn_hidden_list=[392, 392]`, `ffn_embeddings=256`, `ffn_dropout_p=0.12`, `ExponentialDecay` LR).
- Built an inline Colab plotting helper (`predict_smell(smiles, top_k=10)`) to replace the desktop-only `predict_odors.py` GUI.
- **Observed early outputs (after just 5 epochs):**
  - **Vanillin (`COc1cc(C=O)ccc1O`):** Top predictions were `sweet` (~0.75), `spicy` (~0.62), `phenolic` (~0.61), `vanilla` (~0.58), `fruity`, `creamy`, `balsamic`, `powdery`, `caramellic`, and `almond` — already strongly aligned with vanillin's real smell profile.
  - **Ethanol (`CCO`):** Correctly ranked `ethereal` (`0.604`), `fruity` (`0.489`), `pungent` (`0.468`), and `sweet` (`0.460`) near the top, while still assigning noisy probability to unrelated terms like `sulfurous` (`0.482`), `onion` (`0.437`), and `cheesy` (`0.403`) — a clear sign of under-training at 5 epochs.

---

## 2. What the Initial Proposal Says (Excluding the Gas Sensor)

Based on *“Teaching an AI to smell: how it works and how to build it”* by Hari (`@harixganesh`):

### Core Concept
- Inspired by the 2023 *Science* paper from Google Research and the Monell Chemical Senses Center (**Principal Odor Map / POM**).
- Instead of simulating ~400 human smell receptors, the model maps a molecule's chemical structure directly to smell descriptors (words such as `fruity`, `mint`, `smoky`, or `fishy`).
- Uses **OpenPOM**, a free community implementation built on DeepChem.

### How the Model Works
1. **SMILES to Graph:** Molecules are written as SMILES strings (e.g., ethanol = `CCO`) and converted into graphs where atoms are nodes (with features like element, degree/bonds, charge, ring membership) and bonds are edges.
2. **Multi-Label Targets:** Each molecule carries binary labels (`1`/`0`) across **138 odor words** compiled from fragrance and flavor catalogs (multiple words per molecule, with real-world label noise).
3. **Message Passing Neural Network (MPNN):** Runs **5 rounds** of message passing so each atom aggregates information from neighboring atoms up to 5 bonds away, then pools atom representations into a single molecular vector.
4. **Principal Odor Map & Output Layer:** Passes through feed-forward layers where the penultimate **256-number layer** is the Principal Odor Map (similar-smelling molecules land close together) and the final layer outputs **138 scores** (one per odor word).
5. **Training & Evaluation:**
   - Scored using **ROC-AUC** averaged across the 138 words (`0.5` = random guess, `1.0` = perfect).
   - Reference benchmark from the 2023 paper: on ~400 new molecules rated by ≥15 trained panelists, the model was closer to the panel average than a typical single panelist **53%** of the time.
   - Reference OpenPOM target: **~0.88–0.89 ROC-AUC** with full training + a 10-model ensemble.

### Known Limitations Highlighted in the Proposal
- Predicts **odor quality** (what it smells like), not **odor intensity** (how strong it is).
- Predicts for **single molecules only**, not complex mixtures.
- No pre-trained weights ship inside the OpenPOM repo — you train them yourself.
- Severe **class imbalance** (e.g., `fruity` appears in 1,902 molecules vs. `smoky` in 72), requiring iterative stratified splitting and class-weighted loss.

### Recommended Reading Order from the Proposal
1. Google Research: *Learning to Smell*
2. DeepChem: *The Basic Tools of the Deep Life Sciences*
3. OpenPOM GitHub repository (`README`, dataset, `examples/mpnn_pom_train.ipynb`)
4. *A principal odor map unifies diverse tasks in olfactory perception* (2023 *Science* paper)

---

## 3. Proposed Improvements & Next Steps

Here is a prioritized roadmap to take this from a 5-epoch prototype to a complete, well-evaluated project:

### Priority 1: Full Training & Reliable Checkpointing
- **Mount Google Drive** and set `model_dir` to Drive so a Colab timeout never deletes hours of training.
- **Scale from 5 epochs to 100–150 epochs** (matching the paper's setup), tracking `best_val_auc` at every epoch and keeping the best validation checkpoint rather than just the final epoch.
- **Log training curves** (loss, `train_auc`, `val_auc`) so you can spot overfitting early (e.g., if `train_auc` keeps rising while `val_auc` plateaus or drops).

### Priority 2: 10-Model Ensemble (Biggest Accuracy Jump)
- The proposal explicitly recommends training an **ensemble of 10 models** (or 5-fold CV × multiple seeds) and averaging predicted probabilities across all models.
- This directly reduces noise on tricky/simple molecules like ethanol (`CCO`) and is the main step required to approach OpenPOM's **~0.887 ROC-AUC** benchmark.

### Priority 3: Reproducible Splits & Better Evaluation
- **Save split indices to Drive** (or patch/use `shuffle=True` with a fixed `random_state` in `IterativeStratifiedSplitter`) so every model run and hyperparameter test uses the exact same train/valid/test molecules.
- **Go beyond mean ROC-AUC:**
  - Compute **per-descriptor ROC-AUC** and compare common odors (e.g., `fruity`, `sweet`) vs. rare odors (e.g., `smoky`).
  - Add **precision-recall / PR-AUC** (more informative than ROC-AUC on heavily imbalanced labels).
  - Run a **sanity-check benchmark** on ~10–15 iconic molecules (vanillin, ethanol, butyric acid, limonene, menthol, eugenol, benzaldehyde, etc.) comparing predicted vs. known smell words before and after full training.

### Priority 4: Explore & Visualize the 256-D Principal Odor Map (POM)
- Extract the **256-dimensional penultimate embeddings** for the test set.
- Project them to 2D using **PCA** or **UMAP** and color-code points by odor family (`fruity`, `sweet`, `floral`, `sulfurous`, `mint`, `woody`).
- Add a **"find similar-smelling molecules" lookup** using cosine similarity in the 256-D POM space: given any SMILES, return the closest molecules in the 4,983-molecule dataset.

### Priority 5: Better Demo & Usability
- **Upgrade `predict_smell()` in Colab:**
  - Render the **2D chemical structure** side-by-side with the horizontal odor bar chart using `RDKit`.
  - Allow entering either a **SMILES string** or a **common chemical name** (resolved via PubChem API or a small lookup dictionary).
  - Add probability calibration or top-K / thresholded display so users can distinguish confident predictions from weak guesses.
- **Publishable interactive app (optional):** Export the trained ensemble weights and wrap them in a lightweight **Gradio** or **Streamlit** app (or Hugging Face Space) so anyone can test molecules without running Colab.

### Priority 6: Clean, Reproducible Setup Documentation
- Consolidate the exact Colab setup cell (including the `torch==2.4.0+cu121`, `numpy<2`, `dgl-2.4.0.th24.cu121-py312_0.tar.bz2`, and `libdgl.so` copy commands) at the top of the notebook so the project stays reproducible even while `data.dgl.ai` is offline.
