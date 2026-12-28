import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "results", "models")
LOG_DIR = os.path.join(BASE_DIR, "results", "logs")

RANDOM_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1

K_BEST = 30

NSL_TRAIN = os.path.join(DATA_RAW, "KDDTrain+.txt")
NSL_TEST = os.path.join(DATA_RAW, "KDDTest+.txt")