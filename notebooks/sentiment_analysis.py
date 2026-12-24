"""Python source export for `sentiment_analysis.ipynb`.

The original notebook is the primary, Colab-oriented entry point.
"""


# %% Code cell 1
# In a notebook, install dependencies with: %pip install pandas numpy seaborn matplotlib scikit-learn pyspark kagglehub wordcloud


# %% Code cell 2
#Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, lower, concat, lit, slice, rpad, when, size, array_repeat, explode, col, count, struct, array, concat_ws
from pyspark.sql.types import ArrayType, IntegerType, DoubleType
import kagglehub
import os
from pyspark.ml.feature import Tokenizer, StopWordsRemover, RegexTokenizer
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
files.upload() # Upload kaggle.json manually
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
# Exploratory Data Analysis (EDA)

# Sample some data for word cloud
data = train_df.select("title_clean", "body_clean", "label",'body_tokens').sample(0.01).toPandas()


# %% Code cell 24
# Label Distribution
label_counts = train_df.groupBy("label").count().toPandas()
plt.figure(figsize=(8, 5))
sns.barplot(x='label', y='count', data=label_counts)
plt.title('Distribution of Review Labels')
plt.xlabel('Label (0=Negative, 1=Positive)')
plt.ylabel('Count')
plt.show()


# %% Code cell 25
# Combine all tokens into a single list
all_tokens = [token for tokens in data['body_clean'] for token in tokens]

# Count the frequency of tokens
token_counts = Counter(all_tokens)

# Get the top 20 most common tokens
common_tokens = token_counts.most_common(20)  # Limiting to top 20

# Separate tokens and their frequencies
tokens, frequencies = zip(*common_tokens)

# Create a bar plot for the most frequent tokens
plt.figure(figsize=(12, 6))
sns.barplot(x=list(frequencies), y=list(tokens), palette='husl')  # Changed palette
plt.title('Top 20 Most Common Tokens in Reviews', fontsize=16)
plt.xlabel('Frequency', fontsize=14)
plt.ylabel('Tokens', fontsize=14)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.grid(False)
plt.show()


# %% Code cell 26
positive_tokens = [token for tokens in data[data['label'] == 1]['body_clean'] for token in tokens]
negative_tokens = [token for tokens in data[data['label'] == 0]['body_clean'] for token in tokens]

# Get top N words
top_n = 20
positive_counts = Counter(positive_tokens).most_common(top_n)
negative_counts = Counter(negative_tokens).most_common(top_n)

# Convert to DataFrames
positive_words = pd.DataFrame(positive_counts, columns=['word', 'count'])
negative_words = pd.DataFrame(negative_counts, columns=['word', 'count'])

# Create the visualization (same as above)
plt.figure(figsize=(16, 8))

plt.subplot(1, 2, 1)
sns.barplot(x='count', y='word', data=positive_words, palette='mako')
plt.title(f'Top {top_n} Words in Positive Reviews')

plt.subplot(1, 2, 2)
sns.barplot(x='count', y='word', data=negative_words, palette='rocket')
plt.title(f'Top {top_n} Words in Negative Reviews')

plt.tight_layout()
plt.show()


# %% Code cell 27
# Positive reviews word cloud
positive_text = ' '.join(data[data['label'] == 1]['title_clean'].astype(str)) + ' ' + ' '.join(data[data['label'] == 1]['body_clean'].astype(str))
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(positive_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Frequent Words in Positive Reviews')
plt.show()

# Negative reviews word cloud
negative_text = ' '.join(data[data['label'] == 0]['title_clean'].astype(str)) + ' ' + ' '.join(data[data['label'] == 0]['body_clean'].astype(str))
wordcloud = WordCloud(width=800, height=400, background_color='black').generate(negative_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Frequent Words in Negative Reviews')
plt.show()


# %% Code cell 28
# Machine Learning Model (Logistic Regression)

# Create a pipeline with TF-IDF and Logistic Regression
cv = CountVectorizer(inputCol="body_clean", outputCol="raw_features", vocabSize=5000)
idf = IDF(inputCol="raw_features", outputCol="features")
lr = LogisticRegression(featuresCol="features", labelCol="label")

pipeline = Pipeline(stages=[cv, idf, lr])

# Train the model
model = pipeline.fit(train_df)

# Make predictions
predictions = model.transform(test_df)

# Show some predictions
predictions.select("title", "body", "label", "prediction", "probability").show(5, truncate=50)


# %% Code cell 29
predictions = predictions.withColumn("prediction", predictions["prediction"].cast(DoubleType()))
predictions = predictions.withColumn("label", predictions["label"].cast(DoubleType()))
predictions = predictions.withColumn("pred_label", struct("prediction", "label"))
metrics = MulticlassMetrics(predictions.select("pred_label").rdd.flatMap(lambda x:x))


# %% Code cell 30
#Display confusion matrix
ConfusionMatrixDisplay(
    metrics.confusionMatrix().toArray(),
    display_labels = ["Negative", "Positive"]
).plot(values_format=",.0f")
plt.title("Confusion Matrix for The Prediction of Review Type\nUsing Logistic Regression")
plt.show()


# %% Code cell 31
print(f'''
Accuracy = {metrics.accuracy}
F-Measure = {metrics.fMeasure(1.0)}
Precision = {metrics.precision(1.0)}
Recall (Sensitivity) = {metrics.recall(1.0)}
False Positive Rate (1-Specificity) = {metrics.falsePositiveRate(1.0)}
''')
