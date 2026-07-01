import os
import re
import string
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud

# Create plots folder
os.makedirs("plots", exist_ok=True)

# Load data
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# Define Colors
HAM_COLOR = "#60a5fa"
SPAM_COLOR = "#f87171"

# 1. Class Distribution Plot
counts = df["label"].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Class Distribution", fontsize=15, fontweight="bold")
axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%", colors=[HAM_COLOR, SPAM_COLOR], startangle=90)
axes[0].set_title("Ham vs Spam Proportion")
axes[1].bar(counts.index, counts.values, color=[HAM_COLOR, SPAM_COLOR], width=0.5)
for i, val in enumerate(counts.values):
    axes[1].text(i, val + 30, str(val), ha="center", fontweight="bold")
axes[1].set_title("Message Counts")
axes[1].set_ylabel("Count")
plt.tight_layout()
plt.savefig("plots/01_class_distribution.png", dpi=150)
plt.close()

# 2. Length Distributions
df["num_chars"] = df["text"].apply(len)
df["num_words"] = df["text"].apply(lambda x: len(x.split()))
df["num_sentences"] = df["text"].apply(lambda x: len([s for s in x.split(".") if s.strip()]))
df["num_excl"] = df["text"].apply(lambda x: x.count("!"))
df["num_upper"] = df["text"].apply(lambda x: sum(1 for c in x if c.isupper()))
df["has_url"] = df["text"].apply(lambda x: int(bool(re.search(r"http\S+|www\S+", x))))
df["has_number"] = df["text"].apply(lambda x: int(bool(re.search(r"\d", x))))

spam_df = df[df["label"] == "spam"]
ham_df = df[df["label"] == "ham"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Message Length Distributions by Class", fontsize=15, fontweight="bold")
for ax, col, title in zip(axes, ["num_chars", "num_words", "num_sentences"], ["Character Count", "Word Count", "Sentence Count"]):
    ax.hist(ham_df[col], bins=40, alpha=0.75, color=HAM_COLOR, label="Ham", density=True)
    ax.hist(spam_df[col], bins=40, alpha=0.75, color=SPAM_COLOR, label="Spam", density=True)
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend()
plt.tight_layout()
plt.savefig("plots/02_length_distributions.png", dpi=150)
plt.close()

# 3. WordClouds
spam_text = " ".join(spam_df["text"])
ham_text = " ".join(ham_df["text"])

wordcloud_spam = WordCloud(width=800, height=400, background_color="white", colormap="Reds").generate(spam_text)
wordcloud_spam.to_file("plots/03_spam_wordcloud.png")

wordcloud_ham = WordCloud(width=800, height=400, background_color="white", colormap="Blues").generate(ham_text)
wordcloud_ham.to_file("plots/04_ham_wordcloud.png")

# 4. Top Words Plot
FILLER = {"to", "a", "i", "you", "the", "is", "in", "it", "of", "and", "for", "my", "me", "on", "have", "ur", "u", "will", "be", "at", "or", "are", "from", "your", "can", "that", "this", "we", "do", "not", "if", "up", "an", "all", "but", "so", "just", "now"}
def get_top_words(text_series, n=20):
    all_text = " ".join(text_series).lower()
    all_text = all_text.translate(str.maketrans("", "", string.punctuation))
    counter = Counter(w for w in all_text.split() if w not in FILLER and len(w) > 1)
    return counter.most_common(n)

spam_words = get_top_words(spam_df["text"])
ham_words = get_top_words(ham_df["text"])

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Top 20 Words per Class", fontsize=15, fontweight="bold")
for ax, word_counts, color, title in zip(axes, [spam_words, ham_words], [SPAM_COLOR, HAM_COLOR], ["Spam — Top Words", "Ham — Top Words"]):
    words, counts = zip(*word_counts)
    ax.barh(words[::-1], counts[::-1], color=color)
    ax.set_title(title)
    ax.set_xlabel("Frequency")
plt.tight_layout()
plt.savefig("plots/05_top_words.png", dpi=150)
plt.close()

# 5. Correlation Heatmap
corr_cols = ["label_num", "num_chars", "num_words", "num_sentences", "num_excl", "num_upper", "has_url", "has_number"]
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.5, square=True)
ax.set_title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/06_correlation_heatmap.png", dpi=150)
plt.close()

print("EDA completed! Plots saved in plots/ directory.")
