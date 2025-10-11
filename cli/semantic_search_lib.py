from sentence_transformers import SentenceTransformer
import re

def verify_model():
    ss = SemanticSearch()
    print(f'Model loaded: {ss.model.__str__()}{chr(10)}Max sequence length: {ss.model.max_seq_length}')


def embed_text(text):
    ss = SemanticSearch()
    emb = ss.generate_embedding(text)
    print(f'Text: {text}{chr(10)}First 3 dimensions:{emb[:3]}{chr(10)}Dimensions: {emb.shape[0]}')


class SemanticSearch():
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')


    def generate_embedding(self, text):
        if len(text) == 0 or re.fullmatch(r'\s+', text):
            raise ValueError("Cannot embed an empty string")

        embedding = self.model.encode([text])[0]
        return embedding
