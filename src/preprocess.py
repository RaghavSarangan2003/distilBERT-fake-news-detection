"""
Script for preprocessing data and visualizing them
"""

from sklearn.model_selection import train_test_split
import config
import matplotlib.pyplot as plt
import seaborn as sns
import re


def visualize_before_preprocessing(raw_dataframe):
    """
    :param raw_dataframe: The raw dataframe of the csv dataset.
    :functionality: Visualises the class distribution (as count plot), missing values (as bar chart) and
    missing values (as histogram) of the raw dataset.
    """
    raw_dataframe["news_length"] = (raw_dataframe["title"] + " " + raw_dataframe["text"]).str.split().str.len()

    # Creating figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Class distribution
    sns.countplot(x="label", data=raw_dataframe, ax=axes[0, 0])
    axes[0, 0].set_title("Class Distribution (Before Preprocessing)")
    axes[0, 0].set_xticklabels(["Fake", "Real"])

    # Missing values
    missing = raw_dataframe[["title", "text", "label"]].isnull().sum()
    sns.barplot(x=missing.index, y=missing.values, ax=axes[0, 1])
    axes[0, 1].set_title("Missing Values per Column")

    # Text length histogram
    sns.histplot(raw_dataframe["news_length"], bins=50, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title("News Length Distribution (Words)")
    axes[1, 0].set_xlabel("Number of Words")

    axes[1, 1].remove()  # remove unused subplot

    plt.tight_layout()
    plt.show()

def visualize_after_preprocessing(preprocessed_dataframe):
    """
    :param preprocessed_dataframe: The raw dataframe of the csv dataset.
    :functionality: Visualises the class distribution (as count plot), missing values (as bar chart) and
    missing values (as histogram) of the raw dataset.
    """
    preprocessed_dataframe["news_length"] = (preprocessed_dataframe["title"] + " " + preprocessed_dataframe["text"]).str.split().str.len()

    # Creating figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Class distribution
    sns.countplot(x="label", data=preprocessed_dataframe, ax=axes[0, 0])
    axes[0, 0].set_title("Class Distribution (After Preprocessing)")
    axes[0, 0].set_xticklabels(["Fake", "Real"])

    # Missing values
    missing = preprocessed_dataframe[["title", "text", "label"]].isnull().sum()
    sns.barplot(x=missing.index, y=missing.values, ax=axes[0, 1])
    axes[0, 1].set_title("Missing Values per Column")

    # Text length histogram
    sns.histplot(preprocessed_dataframe["news_length"], bins=50, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title("News Length Distribution (Words)")
    axes[1, 0].set_xlabel("Number of Words")

    axes[1, 1].remove()  # remove unused subplot

    plt.tight_layout()
    plt.show()

def remove_html(text):
    """
    :param text: text of the article.
    :return: text of the article with HTML tags removed.
    """
    return re.sub(r"<.*?>", " ", text)

def remove_urls(text):
    """
    :param text: text of the article.
    :return: text of the article with URLs removed.
    """
    return re.sub(r"http\S+|www\S+", " ", text)

def normalize_whitespace(text):
    """
    :param text: text of the article.
    :return: text of the artile with whitespaces removed.
    """
    return re.sub(r"\s+", " ", text).strip()

def clean_text(text):
    """
    :param text: text of the article
    :return: cleaned text of the article with HTML tags, URLs, and whitespaces removed.
    """
    if not isinstance(text, str):
        return ""
    text = remove_html(text)
    text = remove_urls(text)
    text = normalize_whitespace(text)
    return text


def preprocess_dataframe(df):
    """
    :param df: the dataframe of the original (raw) csv file.
    :return: cleaned dataframe irrelevant columns, rows with empty data and very short articles (< 30 words) removed.
    """
    # Drop irrelevant index column safely
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # Drop rows with missing title, text, or label
    df = df.dropna(subset=["title", "text", "label"])

    # Clean title and text
    df["title"] = df["title"].apply(clean_text)
    df["text"] = df["text"].apply(clean_text)

    # Compute combined news length (title + text)
    df["news_length"] = (df["title"] + " " + df["text"]).str.split().str.len()

    # Remove very short articles
    before = len(df)
    df = df[df["news_length"] >= 30]
    after = len(df)
    print(f"Removed {before - after} articles shorter than 30 words")

    # Reset index to avoid misalignment
    df = df.reset_index(drop=True)

    # Drop helper column
    df = df.drop(columns=["news_length"])

    return df

def split_and_save(df, output_dir):
    """
    :param df: preprocessed dataframe.
    :param output_dir: output directory for the saving train.csv, val.csv and test.csv.
    :return:
    """
    # First split: Train (80%), Temp (20%)
    train_df, temp_df = train_test_split(
        df,
        test_size = 0.2,
        stratify = df['label'],
        random_state = 42
    )

    # Second split: Validation (10%), Test (10%)
    val_df, test_df = train_test_split(
        temp_df,
        test_size = 0.5,
        stratify = temp_df['label'],
        random_state = 42
    )

    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    val_df.to_csv(f"{output_dir}/val.csv", index=False)
    test_df.to_csv(f"{output_dir}/test.csv", index=False)

    print("Dataset split completed")
    print(f"Train: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test: {len(test_df)}")

def combine_text(df):
    """
    :param df: preprocessed dataframe.
    :return: dataframe with text in the format required by BERT.
    """
    df = df.copy()

    # Ensure text columns are strings
    df["title"] = df["title"].astype(str)
    df["text"] = df["text"].astype(str)

    # Combine
    df["text"] = df["title"] + " [SEP] " + df["text"]

    # Drop any rows that somehow became empty
    df = df.dropna(subset=["text", "label"])

    # Final columns
    df = df[["text", "label"]]

    return df

def prepare_dataset_for_tokenization(train_csv_path, validation_csv_path):
    """
    :param train_csv_path: path to train.csv.
    :param validation_csv_path: path to validation.csv.
    :return: dataframe for training and dataframe for validation.
    """


    preprocessed_train_df = config.csv_to_dataframe(train_csv_path)
    preprocessed_val_df = config.csv_to_dataframe(validation_csv_path)

    train_df = combine_text(preprocessed_train_df)
    val_df = combine_text(preprocessed_val_df)

    assert train_df["text"].apply(lambda x: isinstance(x, str)).all()
    assert val_df["text"].apply(lambda x: isinstance(x, str)).all()

    return train_df, val_df

def check_and_remove_duplicates(df):
    """
    :param df: preprocessed dataframe.
    :return: dataframe with duplicate texts removed.
    """
    print("Total rows before duplicate removal:", len(df))

    dup_text_only = df.duplicated(subset=["text"]).sum()
    print("Duplicate articles based on text:", dup_text_only)

    before = len(df)
    df = df.drop_duplicates(subset=["text"])
    after = len(df)

    print(f"Removed {before - after} duplicate articles")
    print("Total rows after duplicate removal:", after)

    return df



def preprocess_dataset(raw_csv_path, dataset_path):
    """
    :param raw_csv_path: path to the original (raw) csv file.
    :param dataset_path: path to store the train, validation and test csv.
    :functionality: main function for preprocessing.py.
    """
    df = config.csv_to_dataframe(raw_csv_path)

    visualize_before_preprocessing(df)

    preprocessed_df_initial = preprocess_dataframe(df)

    preprocessed_df_final = check_and_remove_duplicates(preprocessed_df_initial)
    visualize_after_preprocessing(preprocessed_df_final)


    split_and_save(preprocessed_df_final, dataset_path)


if __name__ == "__main__":
    preprocess_dataset(config.raw_csv_path, config.PROCESSED_DATA_DIR)


