import pandas as pd


def load_and_clean_data(csv_path: str = "European_Bank.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [col.strip().replace(" ", "") for col in df.columns]
    return df


def add_features(df_in: pd.DataFrame) -> pd.DataFrame:
    d = df_in.copy()
    drop_cols = [c for c in ["CustomerId", "Surname", "Year"] if c in d.columns]
    d = d.drop(columns=drop_cols)

    d["Balance_to_Salary"] = d["Balance"] / (d["EstimatedSalary"] + 1.0)
    d["Product_Density"] = d["NumOfProducts"] / (d["Tenure"] + 1.0)
    d["Engagement_Product"] = d["IsActiveMember"] * d["NumOfProducts"]
    d["Age_Tenure_Ratio"] = d["Tenure"] / (d["Age"] + 1.0)
    d["Age_x_Tenure"] = d["Age"] * d["Tenure"]
    d["Zero_Balance_Flag"] = (d["Balance"] == 0).astype(int)
    return d


def split_features_target(clean_df: pd.DataFrame):
    X = clean_df.drop(columns=["Exited"])
    y = clean_df["Exited"]
    cat_cols = ["Geography", "Gender"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return X, y, num_cols, cat_cols
