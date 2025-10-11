from prep_util import remove_punctuation, remove_stop_words, get_stop_words
import pickle
import os
import json
import math


from nltk.stem.porter import PorterStemmer
from collections import Counter

BM25_K1 = 1.5
BM25_B = 0.75

class InvertedIndex():
    stop_words = get_stop_words()

    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequencies = {}
        self.doc_lengths = {}

    def __add_document(self, doc_id, text):
        tokenized = remove_punctuation(text.lower()).split()
        clean_tokens = remove_stop_words(tokenized, InvertedIndex.stop_words)

        self.doc_lengths[doc_id] = len(clean_tokens)

        for t in clean_tokens:
            stemmer = PorterStemmer()
            stemmed = stemmer.stem(t)
            
            if stemmed not in self.index:
                self.index[stemmed] = set()

            self.index[stemmed].add(doc_id)
            if doc_id not in self.term_frequencies:
                self.term_frequencies[doc_id] = Counter()
                self.term_frequencies[doc_id][stemmed] = 0
            self.term_frequencies[doc_id][stemmed] += 1


    def __get_avg_doc_length(self):
        if len(self.doc_lengths) == 0:
            return 0.0

        doc_lengths = [l for l in self.doc_lengths.values()]
        return sum(doc_lengths) / len(doc_lengths)


    def get_documents(self, term):
        docs = self.index.get(term.lower(), [])
        return sorted(docs)


    def build(self):
        with open("data/movies.json") as mov_file:
            movies = json.load(mov_file)

        for movie in movies["movies"]:
            title = movie['title']
            desc = movie['description']
            ID = movie['id']

            input_text = f'{title} {desc}'
            self.__add_document(ID, input_text)
            self.docmap[int(ID)] = movie


    def save(self):
        if not os.path.isdir('cache'):
            os.mkdir('cache')

        with open('cache/index.pkl', 'wb') as index_file:
            pickle.dump(self.index, index_file)

        with open('cache/docmap.pkl', 'wb') as doc_file:
            pickle.dump(self.docmap, doc_file)

        with open('cache/termfreq.pkl', 'wb') as freq_file:
            pickle.dump(self.term_frequencies, freq_file)

        with open('cache/doclengths.pkl', 'wb') as len_file:
            pickle.dump(self.doc_lengths, len_file)


    def load(self):
        try:
            with open('cache/index.pkl', 'rb') as index_file:
                self.index = pickle.load(index_file)
        except FileNotFoundError as e:
            raise

        try:
            with open('cache/docmap.pkl', 'rb') as doc_file:
                self.docmap = pickle.load(doc_file)
        except FileNotFoundError as e:
            raise

        try:
            with open('cache/termfreq.pkl', 'rb') as freq_file:
                self.term_frequencies = pickle.load(freq_file)
        except FileNotFoundError as e:
            raise
    
        try:
            with open('cache/doclengths.pkl', 'rb') as len_file:
                self.doc_lengths = pickle.load(len_file)
        except FileNotFoundError as e:
            raise


    def get_tf(self, doc_id, term):
        stemmer = PorterStemmer()
        prepped = stemmer.stem(remove_punctuation(term.lower()))

        return self.term_frequencies[doc_id][prepped]


    def get_bm25_idf(self, term):
        stemmer = PorterStemmer()
        prepped = stemmer.stem(remove_punctuation(term.lower()))

        if " " in prepped:
            raise Exception("Argument for bm25_idf must be a single term")

        df = len(self.get_documents(prepped))
        N = len(self.docmap)

        return math.log((N - df + 0.5) / (df + 0.5) + 1)


    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        stemmer = PorterStemmer()
        prepped = stemmer.stem(remove_punctuation(term.lower()))

        tf = self.get_tf(doc_id, term)

        avg_len = self.__get_avg_doc_length()

        doc_len = self.doc_lengths[doc_id]

        try:
            length_norm = 1 - b + b * (doc_len / avg_len)
        except ZeroDivisionError as e:
            print(e)
            length_norm = 1

        bm25_sat = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return bm25_sat


    def bm25(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        return self.get_bm25_idf(term) * self.get_bm25_tf(doc_id, term, k1, b)


    def bm25_search(self, query, limit):
        stemmer = PorterStemmer()

        tokens = remove_punctuation(query.strip().lower()).split()

        scores = {}
        for doc in self.docmap.keys():
            if doc not in scores:
                scores[doc] = 0
            for token in tokens:
                scores[doc] += self.bm25(doc, token)

        by_score = sorted(((k, v) for k, v in scores.items()), key=lambda x: x[1], reverse=True)
        return by_score[:limit]
