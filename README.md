# Amazon Reviews Analysis

This project explores Amazon review polarity data with Apache Spark. It contains two complementary analyses: a supervised sentiment classifier and an unsupervised review-clustering workflow. The notebooks are the primary way to run the project; matching Python source exports are included for browsing and code review.

## Project structure

```text
amazon-reviews-analysis/
├── README.md
└── notebooks/
    ├── review_clustering.ipynb
    ├── review_clustering.py
    ├── sentiment_analysis.ipynb
    └── sentiment_analysis.py
```

Each `.py` file contains the code cells from its matching notebook, without saved cell outputs. The notebooks are designed for Google Colab and include interactive notebook-specific steps.

## Analyses

### Sentiment analysis

`notebooks/sentiment_analysis.ipynb` cleans and tokenizes review text, explores label and word distributions, and trains a Spark ML pipeline using `CountVectorizer`, TF-IDF (`IDF`), and logistic regression. It evaluates predictions with a confusion matrix, accuracy, F-measure, precision, recall, and false-positive rate.

### Review clustering

`notebooks/review_clustering.ipynb` cleans and tokenizes review text, creates bag-of-words features, and applies K-means clustering to a sample of the reviews. It compares several cluster counts with an elbow plot and examines cluster sizes, frequent terms, and example reviews.

## Data

Both notebooks download the Amazon Reviews Polarity dataset through KaggleHub (`kritanjalijain/amazon-reviews`). The dataset is not stored in this repository. The notebooks expect `train.csv` and `test.csv`; Kaggle access may require an authenticated Kaggle account/API token.

The source labels are converted from `1` and `2` to `0` and `1` respectively, so `0` represents a negative review and `1` a positive review.

## Running the notebooks

1. Open a notebook from `notebooks/` in Google Colab.
2. Set up Kaggle authentication if prompted, then run the notebook cells in order.
3. Ensure the runtime has enough memory for Spark and the downloaded dataset.

The notebooks install or import the following Python packages: `pandas`, `numpy`, `seaborn`, `matplotlib`, `scikit-learn`, `pyspark`, `kagglehub`, `wordcloud`, and `transformers`. Some imports are retained from the original notebook even when not used in every analysis.

Both notebooks configure Spark with 100 GB of driver and executor memory. That setting may exceed the available memory on Colab or a local machine; adjust the Spark configuration in the notebook to match your runtime before running it.

## Notes

- The clustering notebook samples 10,000 reviews for the K-means workflow.
- The `.py` files are source exports, not standalone command-line programs; use the notebooks for the Colab upload and interactive visualization steps.
- Dataset access and runtime availability depend on Kaggle and the selected notebook environment.
