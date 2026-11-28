"""Evaluate the trained ANN chatbot.

Run from the project root, after train.py:
    python evaluate.py          # quick: score the saved model on the held-out test split
    python evaluate.py --cv     # slower: 5-fold cross-validation (a more trustworthy number)

Outputs: accuracy, per-intent scores, wrong predictions, confidence-threshold table,
a comparison with simple baseline models, and reports/confusion_matrix.png.
"""
import os, sys, json, pickle
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # save plots without opening windows
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from keras.callbacks import EarlyStopping
from keras.layers import Dense, Dropout, Input
from keras.models import Sequential, load_model
from keras.utils import set_random_seed, to_categorical
from preprocess import clean

THRESHOLD = 0.70            # same value as chatbot.py
lines = []                  # everything printed is also saved to reports/


def out(text=""):
    print(text)
    lines.append(text)


# ---------- data (same loading and split as train.py) ----------
with open("intents.json", encoding="utf-8") as f:
    data = json.load(f)
X, y = [], []
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(clean(pattern))
        y.append(intent["tag"])

BASELINES = [("Naive Bayes", MultinomialNB()),
             ("Linear SVM", LinearSVC()),
             ("Logistic Regression", LogisticRegression(max_iter=1000))]


def test_split_report():
    model = load_model("model/chatbot_model.keras")
    with open("model/vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    with open("model/labels.pkl", "rb") as f:
        le = pickle.load(f)
    classes = list(le.classes_)
    if set(classes) != set(y):
        sys.exit("intents.json has changed since the model was trained. Run train.py first.")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)       # identical to train.py
    probs = model.predict(vec.transform(X_te).toarray(), verbose=0)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    true = le.transform(y_te)
    n = len(classes)

    out(f"Test set: {len(X_te)} sentences, {n} intents")
    out(f"ANN test accuracy: {(pred == true).mean():.2%}")
    out("(The same split also picked the early-stopping point, so run --cv for an unbiased number.)\n")

    out("Per-intent scores (precision = how often a predicted intent is right,")
    out("recall = how many of its real questions were found):")
    out(classification_report(true, pred, labels=range(n), target_names=classes, zero_division=0))

    # ---- confusion matrix image ----
    cm = confusion_matrix(true, pred, labels=range(n))
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Reds")
    ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(classes)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title("Confusion matrix (test split)")
    fig.colorbar(im)
    fig.tight_layout()
    os.makedirs("reports", exist_ok=True)
    fig.savefig("reports/confusion_matrix.png", dpi=150)
    plt.close(fig)
    out("Saved reports/confusion_matrix.png\n")

    # ---- wrong predictions ----
    out("Wrong predictions:")
    wrong = [i for i in range(len(true)) if pred[i] != true[i]]
    for i in wrong:
        out(f"  {X_te[i]!r}: true={classes[true[i]]}, predicted={classes[pred[i]]} ({conf[i]:.2f})")
    if not wrong:
        out("  none")
    out("")

    # ---- confidence threshold trade-off ----
    out("Confidence threshold: how many questions get answered, and how often correctly")
    out("  threshold  answered  accuracy-when-answered")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        answered = conf >= t
        acc = (pred[answered] == true[answered]).mean() if answered.any() else float("nan")
        mark = "  <- chatbot.py" if abs(t - THRESHOLD) < 1e-9 else ""
        out(f"  {t:>8.2f}  {answered.mean():>7.0%}  {acc:>20.2%}{mark}")
    out("")

    # ---- baselines on the same split ----
    out("Comparison on the same train/test split (TF-IDF features):")
    out(f"  {'ANN (this project)':<22}{(pred == true).mean():.2%}")
    bvec = TfidfVectorizer()
    A = bvec.fit_transform(X_tr)
    B = bvec.transform(X_te)
    for name, clf in BASELINES:
        clf.fit(A, y_tr)
        out(f"  {name:<22}{clf.score(B, y_te):.2%}")


def build_model(n_in, n_out):
    model = Sequential([
        Input(shape=(n_in,)),
        Dense(128, activation="relu"), Dropout(0.5),
        Dense(64, activation="relu"), Dropout(0.5),
        Dense(n_out, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def cross_validate():
    set_random_seed(42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    Xa, ya = np.array(X), np.array(y)
    le = LabelEncoder().fit(ya)
    n = len(le.classes_)

    out("5-fold cross-validation (every sentence is tested exactly once)")
    out("Early stopping uses a separate validation slice, so the test fold stays untouched.\n")
    ann_scores = []
    for k, (tr, te) in enumerate(skf.split(Xa, ya), 1):
        X_a, X_v, y_a, y_v = train_test_split(
            Xa[tr], ya[tr], test_size=0.15, stratify=ya[tr], random_state=42)
        v = TfidfVectorizer()
        A = v.fit_transform(X_a).toarray()
        V = v.transform(X_v).toarray()
        T = v.transform(Xa[te]).toarray()
        model = build_model(A.shape[1], n)
        model.fit(A, to_categorical(le.transform(y_a), n),
                  validation_data=(V, to_categorical(le.transform(y_v), n)),
                  epochs=200, batch_size=8, verbose=0,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=20,
                                           restore_best_weights=True)])
        acc = (model.predict(T, verbose=0).argmax(axis=1) == le.transform(ya[te])).mean()
        ann_scores.append(acc)
        out(f"  ANN fold {k}: {acc:.2%}")
    out(f"\n{'ANN (this project)':<22}{np.mean(ann_scores):.2%} +/- {np.std(ann_scores):.2%}")
    for name, clf in BASELINES:
        s = cross_val_score(make_pipeline(TfidfVectorizer(), clf), X, y, cv=skf)
        out(f"{name:<22}{s.mean():.2%} +/- {s.std():.2%}")


if __name__ == "__main__":
    cv_mode = "--cv" in sys.argv
    cross_validate() if cv_mode else test_split_report()
    os.makedirs("reports", exist_ok=True)
    report = "reports/evaluation_cv.txt" if cv_mode else "reports/evaluation.txt"
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved {report}")