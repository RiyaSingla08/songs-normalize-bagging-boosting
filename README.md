# Songs Normalize: Bagging, Boosting & Outlier Detection

A Data Mining project analyzing the **Songs Normalize** (Spotify) dataset using ensemble learning techniques — Bagging, Boosting (AdaBoost & Gradient Boosting), and Z-score based outlier detection.

Submitted for **Data Mining-II**, Shyama Prasad Mukherji College (For Women), University of Delhi.

**Group:**
- Riya — 22/1475
- Alankriti Jain — 22/1070
- Manasvi Arora — 22/1507
- Archi Aggarwal — 22/1715

## About the Project

Ensemble learning combines multiple models to produce better predictive performance than any single model alone. This project explores two major ensemble techniques:

- **Bagging (Bootstrap Aggregating):** Trains multiple models on different random subsets of the data and averages their predictions to reduce variance and prevent overfitting. Implemented here with and without replacement, using `BaggingRegressor`.
- **Boosting:** Builds models sequentially, where each new model tries to correct the errors of the previous one, producing a strong classifier from several weak ones. Implemented here using **AdaBoost** (with `GridSearchCV` for hyperparameter tuning) and **Gradient Boosting**.

The project also covers **outlier detection and handling** using Z-scores — identifying, removing, and capping extreme values, with before/after visualizations (boxplots, histograms, scatter plots).

## Dataset

This project uses the [**Songs Normalize**](https://www.kaggle.com/datasets/danialsharifrazi/songs-normalize) dataset from Kaggle — a collection of ~2000 Spotify tracks with audio features like danceability, energy, tempo, loudness, popularity, and genre.

The dataset is **not included** in this repo. To run the notebook:

1. Download `songs_normalize.csv` from [Kaggle](https://www.kaggle.com/datasets/danialsharifrazi/songs-normalize).
2. Place it inside a `data/` folder in the project root, so the path is `data/songs_normalize.csv`.

## Project Structure

```
.
├── DataMiningProject.ipynb   # Main notebook: full analysis and models
├── data/                     # Place songs_normalize.csv here (not tracked in git)
├── requirements.txt          # Python dependencies
└── README.md
```

## What the Notebook Does

1. **Data Loading & Cleaning** — loads the CSV, checks for nulls and duplicates, drops duplicates.
2. **Exploratory Analysis** — `.info()`, `.describe()`, distribution checks.
3. **Preprocessing** — encodes the `explicit` column, selects features/target, splits into train/test sets, scales features.
4. **Boosting**
   - AdaBoost with `GridSearchCV` for tuning `n_estimators` and `learning_rate`, evaluated with accuracy and a classification report.
   - Gradient Boosting Classifier, evaluated the same way.
5. **Bagging**
   - `BaggingRegressor` with and without bootstrap replacement, compared using Mean Squared Error (MSE), with bar charts and scatter plots of predicted vs. actual values.
6. **Outlier Detection**
   - Z-score based detection across key features (danceability, energy, tempo, etc.).
   - Visualized with boxplots, histograms, and scatter plots before and after outlier removal/capping.

## Setup & Usage

```bash
# Clone the repo
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# Install dependencies
pip install -r requirements.txt

# Add the dataset (see "Dataset" section above), then launch the notebook
jupyter notebook DataMiningProject.ipynb
```

## Tech Stack

- **Data manipulation:** pandas, numpy
- **Visualization:** matplotlib, seaborn, plotly
- **Machine learning:** scikit-learn (AdaBoost, Gradient Boosting, Bagging), scipy

## References

- [Challenges of Outlier Detection in Data Mining — GeeksforGeeks](https://www.geeksforgeeks.org/challenges-of-outlier-detection-in-data-mining/)
- [Bagging in Machine Learning — Simplilearn](https://www.simplilearn.com/tutorials/machine-learning-tutorial/bagging-in-machine-learning)
- [What is Bagging? — IBM](https://www.ibm.com/topics/bagging)
- [Boosting in Machine Learning: Boosting and AdaBoost — GeeksforGeeks](https://www.geeksforgeeks.org/boosting-in-machine-learning-boosting-and-adaboost/)
- [Bagging vs Boosting in Machine Learning — GeeksforGeeks](https://www.geeksforgeeks.org/bagging-vs-boosting-in-machine-learning/)
