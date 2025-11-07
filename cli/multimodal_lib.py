import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
import json
from semantic_search_lib import cosine_similarity


def image_search_command(img_path):
    with open('data/movies.json', 'r') as mov_file:
        movies = json.loads(mov_file.read())
    ms = MultimodalSearch(movies['movies'])
    return ms.search_with_image(img_path)

def verify_image_embedding(path):
    ms = MultimodalSearch()

    embedding = ms.embed_image(path)

    print(f'Embedding shape: {embedding.shape[0]} dimensions')


class MultimodalSearch():
    def __init__(self, documents, model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f'{doc["title"]}: {doc["description"]}' for doc in documents]
        self.text_embeddings = self.model.encode(self.texts)

    def embed_image(self, img_path):
        img = Image.open(img_path, 'r')

        embedding = self.model.encode([img])[0]
        return embedding

    def search_with_image(self, img_path):
        img_embed = self.embed_image(img_path)

        scores = []
        for t in self.text_embeddings:
            scores.append(cosine_similarity(t, img_embed))

        docs_with_scores = zip(self.documents, scores)

        return sorted(docs_with_scores, key=lambda x: x[1], reverse=True)[:100]



