# -*- coding: utf-8 -*-
# Snappfood — مقایسه مدل: خام → حذف علائم → نرمال → استمینگ → لماتایز → اصلاح املایی

import re
import pandas as pd
from hazm import Normalizer, word_tokenize, stopwords_list, Stemmer, Lemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import difflib
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ---------------------------
# 1) بارگذاری داده
# ---------------------------

DATA_PATH = r"C:\Users\abdol\OneDrive\Desktop\python\Deep learning\Deep 04\Snappfood - Sentiment Analysis.csv"

df = pd.read_csv(DATA_PATH, sep="\t", engine="python", on_bad_lines="skip")

# اگر فقط یک ستون خوانده شده باشد، آن را با split جدا می‌کنیم
if len(df.columns) == 1:
    df = df[df.columns[0]].str.split("\t", expand=True)

# فقط سه ستون اول را نگه می‌داریم و نامگذاری می‌کنیم
df = df.iloc[:, :3]
df.columns = ["comment", "sentiment", "sentiment_id"]

df = df.dropna(subset=["comment"]).reset_index(drop=True)

print(df.head())
print("Shape:", df.shape)

# ---------------------------
# 2) ابزارهای پیش‌پردازش
# ---------------------------

normalizer = Normalizer()
stopwords = set(stopwords_list())
stemmer = Stemmer()
lemmatizer = Lemmatizer()

def reduce_repeated_chars(text):
    return re.sub(r"(.)\1{2,}", r"\1\1", text)

def remove_punctuations(text):
    text = re.sub(r"[^آ-یa-zA-Z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def simple_normalize(text):
    text = normalizer.normalize(str(text)).lower()
    text = re.sub(r"http\S+|www\S+|\S+@\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def tokenize(text):
    return word_tokenize(text)

def remove_stopwords_tokens(tokens):
    return [t for t in tokens if t not in stopwords and len(t) > 1]

def stem_tokens(tokens):
    return [stemmer.stem(t) for t in tokens]

def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(t) for t in tokens]

# ---------------------------
# 3) ساخت واژگان برای اصلاح املایی
# ---------------------------

def build_vocab(texts):
    vocab = set()
    for t in texts:
        toks = tokenize(simple_normalize(t))
        for token in toks:
            if len(token) > 1:
                vocab.add(token)
    return sorted(vocab)

print("Building vocabulary...")
vocab = build_vocab(df["comment"].astype(str).tolist())
print("VOCAB SIZE =", len(vocab))

def simple_spell_correct_token(token, vocab, cutoff=0.8):
    if token in vocab:
        return token
    matches = difflib.get_close_matches(token, vocab, n=1, cutoff=cutoff)
    return matches[0] if matches else token

def spell_correct_tokens(tokens):
    return [simple_spell_correct_token(t, vocab) for t in tokens]

# ---------------------------
# 4) حالت‌های مختلف پیش‌پردازش متن
# ---------------------------

def preprocess_raw(text):
    return str(text)

def preprocess_no_punct(text):
    return remove_punctuations(str(text))

def preprocess_normalized(text):
    t = simple_normalize(text)
    t = remove_punctuations(t)
    t = reduce_repeated_chars(t)
    tokens = tokenize(t)
    tokens = remove_stopwords_tokens(tokens)
    return " ".join(tokens)

def preprocess_stemmed(text):
    t = preprocess_normalized(text)
    tokens = stem_tokens(t.split())
    return " ".join(tokens)

def preprocess_lemmatized(text):
    t = preprocess_normalized(text)
    tokens = lemmatize_tokens(t.split())
    return " ".join(tokens)

def preprocess_spell(text):
    t = preprocess_normalized(text)
    tokens = spell_correct_tokens(t.split())
    return " ".join(tokens)

# ---------------------------
# 5) آموزش مدل روی هر حالت
# ---------------------------

modes = {
    "raw": preprocess_raw,
    "no_punct": preprocess_no_punct,
    "normalized": preprocess_normalized,
    "stemmed": preprocess_stemmed,
    "lemmatized": preprocess_lemmatized,
    "spell_corrected": preprocess_spell,
}

results = []

for name, func in modes.items():
    print("\n==============================")
    print("MODE:", name)
    print("==============================")

    df[f"text_{name}"] = df["comment"].astype(str).apply(func)

    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df[f"text_{name}"])
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=600)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print("Accuracy:", acc)
    print(classification_report(y_test, preds))

    results.append((name, acc))

# ---------------------------
# 6) مقایسه و نمودار
# ---------------------------

results_df = pd.DataFrame(results, columns=["mode", "accuracy"]).sort_values("accuracy", ascending=False)
print("\n\nFINAL RESULTS:\n", results_df)

plt.barh(results_df["mode"], results_df["accuracy"])
plt.title("Accuracy Comparison")
plt.xlim(0, 1)
plt.show()
