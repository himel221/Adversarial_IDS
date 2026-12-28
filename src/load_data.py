import pandas as pd
import os
from config import NSL_TRAIN, NSL_TEST

NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

def load_nsl_kdd(train_path=NSL_TRAIN, test_path=NSL_TEST):
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file not found: {test_path}")

    train_df = pd.read_csv(train_path, names=NSL_COLUMNS, header=None)
    test_df = pd.read_csv(test_path, names=NSL_COLUMNS, header=None)

    train_df["split"] = "train"
    test_df["split"] = "test"
    return train_df, test_df

def make_binary_label(df):
    df = df.copy()
    df["is_attack"] = (df["label"].str.lower() != "normal").astype(int)
    return df

if __name__ == "__main__":
    tr, te = load_nsl_kdd()
    print("Train shape:", tr.shape)
    print("Test shape:", te.shape)
    tr = make_binary_label(tr)
    print("\nAttack vs Normal (train):")
    print(tr["is_attack"].value_counts())