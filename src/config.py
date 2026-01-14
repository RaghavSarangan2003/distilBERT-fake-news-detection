"""
Configuration script for paths and helper functions.
Modify this for hardcoding paths or add helper functions and use them by importing this script.
"""

from pathlib import Path
import pandas as pd

# Base directory (project root)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
MODEL_PATH = BASE_DIR / "best_model"
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
raw_csv_path = RAW_DATA_DIR / "news.csv"
train_csv_path = PROCESSED_DATA_DIR / "train.csv"
validation_csv_path = PROCESSED_DATA_DIR / "val.csv"
test_csv_path = PROCESSED_DATA_DIR / "test.csv"

# Hyper-parameters

BATCH_SIZE_train = 8
BATCH_SIZE_test = 8
EPOCHS = 3

# Helper functions

def csv_to_dataframe(path):
    return pd.read_csv(path)
