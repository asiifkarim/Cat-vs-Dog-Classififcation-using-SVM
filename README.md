
# Cats vs Dogs — SVM Classification (HOG features)

This repository contains a Jupyter notebook that trains and evaluates SVM classifiers (Linear, RBF, Polynomial) on a transformed Cats vs Dogs dataset using HOG features and flattened pixels as baselines.

**Contents**
- `cats_vs_dogs_svm.ipynb`: Jupyter notebook with data preparation, HOG extraction, model training, evaluation, and visualizations.
- `best_svm_model.pkl`: Saved best model (RBF) — created after running the notebook.
- `hog_scaler.pkl`: Saved StandardScaler for HOG features.
- `cats_vs_dogs_svm_output.html`: Exported HTML version of the executed notebook (if generated).

**Dataset**
- Source: `abhinavnayak/catsvdogs-transformed` (Kaggle). The notebook downloads and extracts the dataset into a local `dogs-vs-cats/train/{cats,dogs}` structure when run.
- In this session the dataset was placed at `C:\Users\asifk\Downloads\dogs-vs-cats\train`.

**Quick setup**
1. Create a Python 3.8+ environment and activate it.
2. Install required packages:

```bash
python -m pip install --upgrade pip
python -m pip install opencv-python scikit-image scikit-learn matplotlib seaborn numpy tqdm kagglehub joblib nbformat nbconvert
```

3. (Optional) If you prefer Kaggle API instead of `kagglehub`, configure `~/.kaggle/kaggle.json` and set `USE_KAGGLE_API = True` in the notebook.

**Run the notebook**
- Open `cats_vs_dogs_svm.ipynb` in JupyterLab / Jupyter Notebook / VS Code and run cells from top to bottom. The notebook includes a one-time install cell for dependencies and automatic dataset download logic.

**Outputs to capture for assignment**
- Key printed summaries (accuracy, precision, recall, F1) appear in the model evaluation cells.
- Visualizations (sample images, HOG images, confusion matrices, example predictions) are produced as inline figures — take screenshots of those cells for submission.
- Export a shareable HTML for screenshotting:

```bash
# from the project folder
python -m pip install nbformat nbconvert
python -c "import nbformat; from nbconvert import HTMLExporter; nb=nbformat.read('cats_vs_dogs_svm.ipynb', as_version=4); body,_=HTMLExporter().from_notebook_node(nb); open('cats_vs_dogs_svm_output.html','w',encoding='utf-8').write(body)"
```

**Notes & tips**
- The notebook uses HOG features (recommended) and raw pixel flattening (baseline). HOG performed better in this run.
- If images fail to load due to font or glyph warnings in plots, the results are still valid — these are harmless matplotlib font warnings.

**Contact / Issues**
- If you want me to generate ready-to-upload screenshots or push this README into a Git repo and commit it, tell me and I will do it.
