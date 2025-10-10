from prep_util import remove_punctuation, remove_stop_words, get_stop_words
import pickle
import os
import json

from nltk.stem.porter import PorterStemmer

class InvertedIndex():
    stop_words = get_stop_words()

    def __init__(self):
        self.index = {}
        self.docmap = {}

    def __add_document(self, doc_id, text):
        tokenized = remove_punctuation(text.lower()).split()
        clean_tokens = remove_stop_words(tokenized, InvertedIndex.stop_words)

        for t in clean_tokens:
            stemmer = PorterStemmer()
            stemmed = stemmer.stem(t)
            
            if stemmed not in self.index:
                self.index[stemmed] = set()
            if t not in self.index:
                self.index[t] = set()
            self.index[t].add(doc_id)
            self.index[stemmed].add(doc_id)

        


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

