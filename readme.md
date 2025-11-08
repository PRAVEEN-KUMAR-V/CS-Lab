###Python NLTK Tutorial 
```python
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download necessary resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# Sample text
text = """Artificial Intelligence and Machine Learning are transforming industries across the world.
They help automate tasks, improve decision-making, and create innovative solutions for complex problems."""

# Tokenization
word_tokens = word_tokenize(text)
sent_tokens = sent_tokenize(text)

print("Word Tokens:", word_tokens)
print("Sentence Tokens:", sent_tokens)

# Stopword Removal
stop_words = set(stopwords.words('english'))
filtered_words = [w for w in word_tokens if w.lower() not in stop_words]
print("Filtered Words:", filtered_words)

# Stemming
stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(w) for w in filtered_words]
print("Stemmed Words:", stemmed_words)

# Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(w) for w in filtered_words]
print("Lemmatized Words:", lemmatized_words)

# Part-of-Speech Tagging
pos_tags = nltk.pos_tag(filtered_words)
print("POS Tags:", pos_tags)

```

----------------

Word Preprocessing 
```python
import nltk
import string
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

text = """Artificial Intelligence is the future of technology.
Natural Language Processing helps computers understand human emotions and meaning."""

# Sentence Tokenization
sentences = sent_tokenize(text)
print("Sentence Tokenization:\n", sentences)

# Word Tokenization
words = word_tokenize(text)
print("\nWord Tokenization:\n", words)

# Lowercasing & Removing Punctuation
words_lower = [word.lower() for word in words if word.isalpha()]
print("\nAfter Lowercasing and Punctuation Removal:\n", words_lower)

# POS Tagging
pos_tags = nltk.pos_tag(words_lower)
print("\nPart of Speech Tagging:\n", pos_tags)
```

---------------------
 
Structured NLP Pipeline 
```python
import nltk
from nltk import word_tokenize, pos_tag, ne_chunk
from nltk.tree import Tree

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')

sentence = """Elon Musk founded SpaceX in 2002 in California.
He is also the CEO of Tesla Motors and the owner of X (formerly Twitter)."""

tokens = word_tokenize(sentence)
pos_tags = pos_tag(tokens)
print("POS Tags:\n", pos_tags)

# Named Entity Recognition
ner_tree = ne_chunk(pos_tags)
print("\nNamed Entities:")
for subtree in ner_tree:
    if isinstance(subtree, Tree):
        entity_name = " ".join([token for token, pos in subtree.leaves()])
        entity_type = subtree.label()
        print(f"{entity_name} ({entity_type})")


```
-----------------------

Pattern Recognition
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

**********

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
iris = load_iris()
X = iris.data[:, :2]  # Use first two features (sepal length & width) for visualization
y = iris.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# --- Visualization Section ---
h = 0.02  # Mesh step size
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3)

# Plot training points
scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', s=60)
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Pattern Recognition in Iris Dataset using KNN')
plt.legend(handles=scatter.legend_elements()[0],
           labels=iris.target_names,
           title="Classes")
plt.show()

```
-----------------
 
Senment Analysis – Supervised Learning 
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Dataset
data = {
    'text': ['I love this movie', 'This product is terrible'],
    'label': ['positive', 'negative']
}

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['text'])
y = data['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluation
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
print("Confusion Matrix:\n", confusion_matrix(y_test, model.predict(X_test)))

# Custom Prediction
sentences = ["I really enjoyed this movie"]
custom_vectors = vectorizer.transform(sentences)
predictions = model.predict(custom_vectors)
print("\nCustom Sentence Sentiment Classification:")
for s, p in zip(sentences, predictions):
    print(f"'{s}' → {p}")

```
----------------------

HealthCare Application
```python
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Download dataset from Kaggle
path = kagglehub.dataset_download("johnsmith88/heart-disease-dataset")
print("Path to dataset files:", path)

# Load data
df = pd.read_csv(f"{path}/heart.csv")

# Split features and labels
X = df.drop('target', axis=1)
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nAccuracy:", acc)
print("Confusion Matrix:\n", cm)

# Visualization
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Heart Disease Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
```
