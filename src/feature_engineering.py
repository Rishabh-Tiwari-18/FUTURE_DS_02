from sklearn.preprocessing import LabelEncoder

def encode_features(df):

    df_ml = df.copy()

    label_encoders = {}

    for col in df_ml.columns:

        if df_ml[col].dtype == "object":

            le = LabelEncoder()

            df_ml[col] = le.fit_transform(df_ml[col])

            label_encoders[col] = le

    return df_ml, label_encoders