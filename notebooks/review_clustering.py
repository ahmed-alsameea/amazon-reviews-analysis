"""Python source export for `review_clustering.ipynb`.

The original notebook is the primary, Colab-oriented entry point.
"""


# %% Code cell 1
# In a notebook, install dependencies with: %pip install pandas numpy seaborn matplotlib scikit-learn pyspark kagglehub wordcloud


# %% Code cell 2
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, lower, concat, lit, slice, rpad, when, size, array_repeat, explode, col, count, struct, array, concat_ws
from pyspark.sql.types import ArrayType, IntegerType, DoubleType
import kagglehub
import os
from pyspark.ml.feature import Tokenizer, StopWordsRemover, RegexTokenizer, VectorAssembler
from transformers import BertTokenizerFast
from pyspark.sql.functions import pandas_udf
from pyspark.sql.functions import length
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from pyspark.ml.feature import CountVectorizer, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark import SparkContext
from pyspark.mllib.evaluation import MulticlassMetrics
from sklearn.metrics import ConfusionMatrixDisplay
from google.colab import files


# %% Code cell 3
files.upload()
os.makedirs("~/.kaggle")
os.rename("/content/kaggle.json", "~/.kaggle/kaggle.json")
path = kagglehub.dataset_download("kritanjalijain/amazon-reviews")


# %% Code cell 4
print(path)


# %% Code cell 5
#Initialize Spark session
spark = SparkSession.builder.appName("AmazonReviewPolarity") \
    .config("spark.driver.memory", "100g") \
    .config("spark.executor.memory", "100g") \
    .config("spark.executor.cores", "4") \
    .config("spark.dynamicAllocation.enabled", "true") \
    .config("spark.shuffle.spill", "true") \
    .config("spark.sql.shuffle.partitions", "200") \
    .getOrCreate()
print("Apache Spark Initialized Successfully!")


# %% Code cell 6
# Read data
train_df = spark.read.csv(f"{path}/train.csv", header=False, inferSchema=True)
test_df = spark.read.csv(f"{path}/test.csv", header=False, inferSchema=True)


# %% Code cell 7
#Rename columns
train_df_columns, test_df_columns = train_df.columns, test_df.columns

train_df = train_df.withColumnRenamed("_c0", "label") \
                   .withColumnRenamed("_c1", "title") \
                   .withColumnRenamed("_c2", "body")

test_df = test_df.withColumnRenamed("_c0", "label") \
                 .withColumnRenamed("_c1", "title") \
                 .withColumnRenamed("_c2", "body")


# %% Code cell 8
# Show 5 instances of data
train_df.show(5, truncate=100)
test_df.show(5, truncate=100)


# %% Code cell 9
# Drop NA values in Data
train_df = train_df.dropna().dropDuplicates() \
             .withColumn("title", trim(col("title"))) \
             .withColumn("body", trim(col("body")))
test_df = test_df.dropna().dropDuplicates() \
             .withColumn("title", trim(col("title"))) \
             .withColumn("body", trim(col("body")))


# %% Code cell 10
train_df_try = train_df
test_df_try = test_df


# %% Code cell 11
# Perform initial data cleaning
train_df_cleaned = train_df.dropna().dropDuplicates() \
    .withColumn("title", trim(col("title"))) \
    .withColumn("body", trim(col("body")))


# %% Code cell 12
# Repartition the cleaned training DataFrame
train_partitioned_df = train_df_cleaned.repartition(5)


# %% Code cell 13
# Find number of records in each partition
train_partition_sizes = train_partitioned_df.rdd.glom().map(len).collect()


# %% Code cell 14
# Plot the number of instances in each partition

print("\nTraining Data Distribution Across Partitions:")
print(train_partition_sizes)

plt.figure(figsize=(8, 5))
sns.barplot(x=list(range(1, len(train_partition_sizes) + 1)),
            y=train_partition_sizes, palette='coolwarm')
plt.xlabel("Partition Number")
plt.ylabel("Number of Records")
plt.title("Training Data Distribution Across Partitions")
plt.show()


# %% Code cell 15
# Replace classes of 1 and 2 with 0 and 1 for easier interpretation
train_df = train_df.withColumn("label", when(col("label") == 1, 0).otherwise(1))
test_df = test_df.withColumn("label", when(col("label") == 1, 0).otherwise(1))
train_df.select("label").distinct().show()
test_df.select("label").distinct().show()


# %% Code cell 16
# Print first 5 rows to confirm the change
train_df.show(5, truncate=50)
test_df.show(5, truncate=100)


# %% Code cell 17
# Make all words small letter for making tokenization better in later part
train_df = train_df.withColumn("title_lower", lower(col("title"))) \
    .withColumn("body_lower", lower(col("body")))

test_df = test_df.withColumn("title_lower", lower(col("title"))) \
    .withColumn("body_lower", lower(col("body")))


# %% Code cell 18
# Tokenize the title
tokenizer_title = RegexTokenizer(inputCol="title_lower", outputCol="title_tokens", pattern="\\W+")
train_df = tokenizer_title.transform(train_df)
test_df = tokenizer_title.transform(test_df)


# %% Code cell 19
# Tokenize the body

tokenizer_body = RegexTokenizer(inputCol="body_lower", outputCol="body_tokens", pattern="\\W+")
train_df = tokenizer_body.transform(train_df)
test_df = tokenizer_body.transform(test_df)


# %% Code cell 20
# Remove stop words from title
stop_words_remover_title = StopWordsRemover(inputCol="title_tokens", outputCol="title_clean")
train_df = stop_words_remover_title.transform(train_df)
test_df = stop_words_remover_title.transform(test_df)


# %% Code cell 21
# Remove stop words from body
stop_words_remover_body = StopWordsRemover(inputCol="body_tokens", outputCol="body_clean")
train_df = stop_words_remover_body.transform(train_df)
test_df = stop_words_remover_body.transform(test_df)


# %% Code cell 22
train_df.show(5, truncate=100)
test_df.show(5, truncate=100)


# %% Code cell 23
# convert text to bag-of-words
from pyspark.ml.feature import CountVectorizer

count_vect_body = CountVectorizer(inputCol="body_clean", outputCol="body_bow")
cv_model = count_vect_body.fit(train_df)
bow_df = cv_model.transform(train_df)


# %% Code cell 24
bow_df.select("body", "body_clean" ,"body_bow").show(5, truncate=False)


# %% Code cell 25
# show most frequent word
vocab = cv_model.vocabulary
print("First 10 terms (by frequency):", vocab[:10])
print("Vocabulary size:", len(vocab))


# %% Code cell 26
# Take a small sample
from pyspark.sql import functions as F
df_small = bow_df.orderBy(F.rand(seed=42)).limit(10000)


# %% Code cell 27
## KMeans model for multiple k to collect SSE for elbow method
from pyspark.ml.clustering import KMeans
k_values = range(4,17,4)
SSE_results = []

for k in k_values:
    kmeans = KMeans(
        k=k,
        initMode="k-means||",
        maxIter=20,
        tol=1e-3,
        seed=2,
        featuresCol="body_bow"
    )
    model = kmeans.fit(df_small)
    SSE = model.summary.trainingCost
    SSE_results.append(SSE)
    print(f"k={k}: SSE = {SSE}")


# %% Code cell 28
#Elbow method to choose optimal k
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), SSE_results, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Sum of Squared Errors (SSE)")
plt.title("Elbow Method")
plt.show()


# %% Code cell 29
# Train k means model with optimal k
from pyspark.ml.clustering import KMeans

kmeans = KMeans(
    k=12,
    initMode="k-means||",
    seed=99,
    featuresCol="body_bow"
)

model = kmeans.fit(df_small)


# %% Code cell 30
# Get cluster centers and labels
cluster_centers = model.clusterCenters()

clustered_df = model.transform(df_small)

labels = clustered_df.select("prediction").rdd.flatMap(lambda x: x).collect()


# %% Code cell 31
# Show sample predictions
clustered_df.select("body_clean", "prediction").show(5)


# %% Code cell 32
# count the number of documents per cluster
from pyspark.sql.functions import count

cluster_counts = clustered_df.groupBy("prediction").agg(count("body").alias("count"))

cluster_counts.orderBy("prediction").show()


# %% Code cell 33
# Show top terms per cluster
index_to_word = {i: word for i, word in enumerate(vocab)}

print("Top terms per cluster:")
for i, center in enumerate(cluster_centers):
    print(f"Cluster {i}:", end='')

    top_indices = np.argsort(center)[::-1][:10]
    for ind in top_indices:
        term = index_to_word.get(ind, "???")
        print(f' {term}', end='')
    print()


# %% Code cell 34
# Plot cluster distribution
cluster_counts_pd = cluster_counts.toPandas()

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.bar(cluster_counts_pd["prediction"], cluster_counts_pd["count"], alpha=0.6)
plt.title('KMeans Cluster Point Distribution')
plt.xlabel("Cluster number")
plt.ylabel("Number of points")
plt.xticks(cluster_counts_pd["prediction"])
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()


# %% Code cell 35
# Show one sample reviews per cluster
cluster_ids = [row['prediction'] for row in clustered_df.select("prediction").distinct().collect()]

print("Sample reviews per cluster:\n" + "="*40)
for cluster_id in cluster_ids:
    print(f"A review assigned to cluster {cluster_id}")
    print("-" * 70)

    sample_review = clustered_df.filter(col("prediction") == cluster_id).select("body").limit(1).collect()

    if sample_review:
        print(sample_review[0]["body"])
    else:
        print("No review found in this cluster.")

    print("\n" + "_" * 70)


# %% Code cell 36
# examine specific cluster samples
cluster_7_reviews = clustered_df.filter(col("prediction") == 7).select("body").orderBy(F.rand()).limit(3)

print("Sample reviews from Cluster 7:")
cluster_7_reviews.show(truncate=False)
