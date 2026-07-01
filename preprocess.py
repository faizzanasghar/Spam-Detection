import pandas as pd
from preprocess_utils import preprocess

print("Loading raw spam.csv dataset...")
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

print("Cleaning duplicates...")
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print("Applying NLP preprocessing (stemming + stopwords removal)...")
df["text_clean"] = df["text"].apply(preprocess)

# Save processed dataframe
df.to_csv("spam_processed.csv", index=False)
print("Preprocessing complete! Saved to spam_processed.csv")
