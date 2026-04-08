import nltk
import heapq
import re

# Download required data (run once)
nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

# 🔹 Input text
text = input("Enter your text:\n")

# 🔹 Preprocessing
text = re.sub(r'\s+', ' ', text)  # remove extra spaces

# 🔹 Tokenize sentences
sentences = sent_tokenize(text)

# 🔹 Word frequency
word_frequencies = {}
stop_words = set(stopwords.words('english'))

for word in word_tokenize(text.lower()):
    if word.isalnum() and word not in stop_words:
        word_frequencies[word] = word_frequencies.get(word, 0) + 1

# 🔹 Normalize frequencies
max_freq = max(word_frequencies.values())
for word in word_frequencies:
    word_frequencies[word] /= max_freq

# 🔹 Sentence scoring
sentence_scores = {}
for sent in sentences:
    for word in word_tokenize(sent.lower()):
        if word in word_frequencies:
            sentence_scores[sent] = sentence_scores.get(sent, 0) + word_frequencies[word]

# 🔹 Summary length (change 2 → more lines)
summary_sentences = heapq.nlargest(2, sentence_scores, key=sentence_scores.get)
