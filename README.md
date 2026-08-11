# Amazon Review Sentiment Analysis

## Project Overview

This project applies natural language processing (NLP) techniques to Amazon
product reviews to analyse customer sentiment.

The reviews are processed using spaCy and spaCyTextBlob to calculate polarity
and subjectivity scores. These scores are then used to classify reviews as
Positive, Negative, or Neutral.

The project also demonstrates semantic similarity between product reviews
using spaCy's document similarity functionality.

## Objectives

The main objectives of this project are to:

- Process and clean customer review text for NLP analysis.
- Analyse the polarity and subjectivity of Amazon product reviews.
- Classify reviews as Positive, Negative, or Neutral based on their polarity
  scores.
- Extract meaningful tokens from review text by removing stop words,
  punctuation, and whitespace.
- Demonstrate semantic similarity between two product reviews.

## Dataset

The project uses the **Datafiniti Amazon Consumer Reviews** dataset, which
contains consumer reviews of Amazon products.

The analysis focuses primarily on the `reviews.text` column containing the
written customer reviews.

The dataset is available on Kaggle:

[Datafiniti Amazon Consumer Reviews](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products)

## Technologies Used

- Python
- Pandas
- spaCy
- spaCyTextBlob

## Methodology

### 1. Data Loading

The Amazon reviews dataset is loaded into a Pandas DataFrame using
`pandas.read_csv()`.

### 2. Data Preprocessing

The review text is prepared for analysis by:

- Removing reviews with missing text.
- Converting review values to strings.
- Removing leading and trailing whitespace.
- Removing reviews that are empty after cleaning.

### 3. NLP Processing

A spaCy English language model (`en_core_web_md`) is used to process the
review text.

spaCyTextBlob is added to the pipeline to calculate sentiment polarity and
subjectivity scores.

### 4. Sentiment Classification

Each review receives a polarity score ranging from negative to positive.

The polarity score is converted into one of three sentiment categories:

| Sentiment | Condition |
|-----------|-----------|
| Positive | Polarity > 0.1 |
| Neutral | -0.1 ≤ Polarity ≤ 0.1 |
| Negative | Polarity < -0.1 |

### 5. Token Processing

Stop words, punctuation, and whitespace are removed from processed reviews.
The remaining tokens are converted to lowercase and retained for inspection.

### 6. Review Similarity

The project also compares two reviews using spaCy's document similarity
functionality to demonstrate semantic similarity between review texts.

## Results

The sentiment analysis was demonstrated on a sample of 10 Amazon product
reviews. The sample contained:

| Sentiment | Number of Reviews |
|-----------|------------------:|
| Positive  | 7 |
| Negative  | 2 |
| Neutral   | 1 |

This indicates that the majority of reviews in the sample were classified as
positive, with 70% of the sampled reviews receiving a positive sentiment
classification.

The project also demonstrated semantic similarity between two reviews. The
first two reviews produced a similarity score of **0.952**, indicating a high
level of semantic similarity according to spaCy's document similarity
measure.
