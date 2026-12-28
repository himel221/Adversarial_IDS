import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from config import *
from load_data import load_nsl_kdd, make_binary_label

CAT_COLS = ["protocol_type", "service", "flag"]
DROP_COLS = ["label", "difficulty", "split", "is_attack"] + CAT_COLS

def encode_categoricals(train_df, test_df, cat_cols=CAT_COLS):
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    combined = pd.get_dummies(combined, columns=cat_cols, dtype=np.float32)
    train_enc = combined[combined["split"] == "train"].copy()
    test_enc = combined[combined["split"] == "test"].copy()
    train_enc.drop(columns=["split"], inplace=True)
    test_enc.drop(columns=["split"], inplace=True)
    return train_enc, test_enc

def get_feature_cols(df):
    drop = set(DROP_COLS) | {"split"}
    return [c for c in df.columns if c not in drop and c not in ("is_attack",)]

def clean_numeric(df):
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    return df

def preprocess_pipeline():
    print("[1/6] Loading NSL-KDD...")
    tr_df, te_df = load_nsl_kdd()
    tr_df = make_binary_label(tr_df)
    te_df = make_binary_label(te_df)

    print("[2/6] Encoding categoricals (one-hot)...")
    tr_df, te_df = encode_categoricals(tr_df, te_df)

    print("[3/6] Cleaning numeric...")
    tr_df = clean_numeric(tr_df)
    te_df = clean_numeric(te_df)

    feature_cols = get_feature_cols(tr_df)
    print(f"     Total features: {len(feature_cols)}")

    X_train_full = tr_df[feature_cols].values
    y_train_full = tr_df["is_attack"].values
    X_test = te_df[feature_cols].values
    y_test = te_df["is_attack"].values

    print("[4/6] Train/Val/Test split (stratified)...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VAL_SIZE, stratify=y_train_full, random_state=RANDOM_SEED
    )

    print("[5/6] Scaling (StandardScaler)...")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print("[6/6] Feature selection (f_classif) + SMOTE...")
    selector = SelectKBest(f_classif, k=min(K_BEST, X_tr.shape[1]))
    X_tr = selector.fit_transform(X_tr, y_tr)
    X_val = selector.transform(X_val)
    X_test = selector.transform(X_test)

    sm = SMOTE(random_state=RANDOM_SEED)
    X_tr_bal, y_tr_bal = sm.fit_resample(X_tr, y_tr)

    print(f"     Train (after SMOTE): {X_tr_bal.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    os.makedirs(DATA_PROC, exist_ok=True)
    np.savez(
        os.path.join(DATA_PROC, "nslkdd_splits.npz"),
        X_train=X_tr_bal, y_train=y_tr_bal,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )
    joblib.dump(scaler, os.path.join(DATA_PROC, "nslkdd_scaler.pkl"))
    joblib.dump(selector, os.path.join(DATA_PROC, "nslkdd_selector.pkl"))
    joblib.dump(feature_cols, os.path.join(DATA_PROC, "nslkdd_features.pkl"))

    meta = {
        "feature_cols": feature_cols,
        "n_features_after_select": int(selector.get_support().sum()),
        "selected_mask": selector.get_support().tolist(),
    }
    joblib.dump(meta, os.path.join(DATA_PROC, "nslkdd_meta.pkl"))
    print("\n✅ Preprocessing complete. Files saved to data/processed/")
    return X_tr_bal, y_tr_bal, X_val, y_val, X_test, y_test

if __name__ == "__main__":
    preprocess_pipeline()