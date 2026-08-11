import pandas as pd
import spacy
from spacytextblob.spacytextblob import SpacyTextBlob

#-------------------------------Constants-------------------------------

DATA_FILE_PATH = "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv"
SPACY_MODEL = "en_core_web_md"
REVIEW_COLUMN = "reviews.text"

# Polarity thresholds used to classify reviews as positive,
# negative, or neutral
POSITIVE_THRESHOLD = 0.1
NEGATIVE_THRESHOLD = -0.1


def load_dataset(file_path):
    """
    Load the Amazon product reviews dataset from a CSV file.

    Parameters:
        file_path : str
        Path to the dataset CSV file.

    Returns:
        pandas.DataFrame
        The raw dataset as loaded from disk.
    """
    dataframe = pd.read_csv(file_path)
    return dataframe


def load_spacy_pipeline(model_name=SPACY_MODEL):
    """
    Load a spaCy language model and attach the spacytextblob component
    for sentiment analysis.

    Parameters:
        model_name : str
        Name of the spaCy model to load.

    Returns:
        spacy.lang.en.English
        A spaCy pipeline with sentiment analysis enabled.
    """
    nlp = spacy.load(model_name)
    nlp.add_pipe("spacytextblob")
    return nlp


def preprocess_reviews(dataframe, column_name=REVIEW_COLUMN):
    """
    Prepare the review text for sentiment analysis by removing missing 
    and empty reviews and trimming whitespace.

    Parameters:
        dataframe : pandas.DataFrame
            The full dataset.
        column_name : str
            Name of the column containing the review text.

    Returns:
        pandas.DataFrame
        A copy of the dataset containing only rows with valid, cleaned
        review text.
    """
    # Remove rows with missing review text
    clean_dataframe = dataframe.dropna(subset=[column_name]).copy()

    # Cast to string and strip surrounding whitespace
    clean_dataframe[column_name] = (
        clean_dataframe[column_name].astype(str).str.strip()
    )

    # Drop any reviews that became empty strings after cleaning
    clean_dataframe = clean_dataframe[clean_dataframe[column_name] != ""]

    return clean_dataframe.reset_index(drop=True)


def remove_stop_words(doc):
    """
    Extract meaningful tokens from a spaCy Doc by removing stop words, 
    punctuation, and whitespace.

    Parameters:
        doc : spacy.tokens.Doc
        A processed spaCy document.

    Returns:
        list of str
        The remaining meaningful tokens, lower-cased.
    """
    filtered_tokens = [
        token.text.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space
    ]
    return filtered_tokens


def classify_polarity(polarity_score):
    """
    Classify a polarity score as Positive, Negative, or Neutral.

    Parameters:
        polarity_score : float
        A value between -1 (very negative) and 1 (very positive).

    Returns:
        str
        Sentiment label: "Positive", "Negative", or "Neutral".
    """
    if polarity_score > POSITIVE_THRESHOLD:
        return "Positive"
    if polarity_score < NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


def analyse_sentiment(review_text, nlp):
    """
    Analyse the sentiment of a product review.

    Parameters:
        review_text : str
        The text of a product review.

        nlp : spacy.lang.en.English
        The spaCy pipeline with spaCyTextBlob enabled.

    Returns:
        dict
        A dictionary containing the meaningful tokens, polarity score,
        subjectivity score, and sentiment label.
    """
    doc = nlp(review_text)

    # Keep the filtered (stop-word-free) tokens for readability/inspection.
    meaningful_tokens = remove_stop_words(doc)

    # TextBlob (via spacytextblob) provides polarity and subjectivity.
    polarity_score = doc._.blob.polarity
    subjectivity_score = doc._.blob.subjectivity
    sentiment_label = classify_polarity(polarity_score)

    return {
        "tokens": meaningful_tokens, 
        "polarity": round(polarity_score, 3), 
        "subjectivity": round(subjectivity_score, 3), 
        "sentiment": sentiment_label,
    }


def compare_review_similarity(review_a, review_b, nlp):
    """
    Compare the semantic similarity of two product reviews.

    Parameters:
        review_a : str
        The first product review.

        review_b : str
        The second product review.

        nlp : spacy.lang.en.English
        The spaCy pipeline used to process the reviews.
 
    Returns
        float
        A similarity score indicating how semantically similar the two 
        reviews are.
    """
    doc_a = nlp(review_a)
    doc_b = nlp(review_b)

    return doc_a.similarity(doc_b)


def print_analysis_result(review_text, result, max_chars=120):
    """
    Display a review's sentiment analysis results.
 
    Parameters:
        review_text : str
        The original product review.

        result : dict
        Results returned by `analyse_sentiment()`.

        max_chars : int
        Maximum number of review characters to display.
    """
    display_text = (
        review_text[:max_chars] + "..."
        if len(review_text) > max_chars
        else review_text
    )
 
    print(f"Review:       {display_text}")
    print(f"Sentiment:    {result['sentiment']}")
    print(f"Polarity:     {result['polarity']}")
    print(f"Subjectivity: {result['subjectivity']}")
    print(f"Key tokens:   {result['tokens'][:10]}")
    print("-" * 70)


#---------------Run the full sentiment analysis workflow----------------

def main():
    """Run the sentiment analysis workflow."""

    # Load spaCy pipeline
    nlp = load_spacy_pipeline()

    # Load dataset and preprocess dataset
    raw_dataframe = load_dataset(DATA_FILE_PATH)
    clean_dataframe = preprocess_reviews(raw_dataframe)

    # Extract review text
    reviews_data = clean_dataframe[REVIEW_COLUMN]

    #------Test the sentiment analysis function on a sample of reviews------

    sample_size = 10
    sample_reviews = reviews_data.head(sample_size)

    print(f"\nAnalysing a sample of {sample_size} reviews:\n")

    sentiment_counts = {"Positive": 0, "Negative": 0, "Neutral": 0}

    for review_text in sample_reviews:
        result = analyse_sentiment(review_text, nlp)
        print_analysis_result(review_text, result)
        sentiment_counts[result["sentiment"]] += 1

    #------------Summarise sentiment distribution for the sample------------

    print("\nSentiment summary for sample reviews:")
    for label, count in sentiment_counts.items():
        print(f"{label}: {count} review(s)")

    #---------Demonstrate similarity comparison between two reviews---------

    review_a = reviews_data.iloc[0]
    review_b = reviews_data.iloc[1]

    similarity_score = compare_review_similarity(
        review_a, 
        review_b, 
        nlp
    )

    print("\nSimilarity comparison between review 0 and review 1:")
    print(f"Review 0: {review_a[:100]}")
    print(f"Review 1: {review_b[:100]}")
    print(f"Similarity score: {round(similarity_score, 3)}")

if __name__ == "__main__":
    main()
