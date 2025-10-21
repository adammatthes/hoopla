from sentence_transformers import SentenceTransformer
import numpy
import re
import os
import json

def verify_model():
    ss = SemanticSearch()
    print(f'Model loaded: {ss.model.__str__()}{chr(10)}Max sequence length: {ss.model.max_seq_length}')


def embed_text(text):
    ss = SemanticSearch()
    emb = ss.generate_embedding(text)
    print(f'Text: {text}{chr(10)}First 3 dimensions:{emb[:3]}{chr(10)}Dimensions: {emb.shape[0]}')


def verify_embeddings():
    ss = SemanticSearch()
    with open('data/movies.json', 'r') as mov_file:
        movies = json.loads(mov_file.read())
    embeddings = ss.load_or_create_embeddings(movies['movies'])
    print(f'Number of docs: {len(movies)}')
    print(f'Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions')


def embed_query_text(query):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    print(f'Query: {query}{chr(10)}First 5 dimensions: {embedding[:5]}{chr(10)}Shape: {embedding.shape}')


def cosine_similarity(vec1, vec2):
    dot_product = numpy.dot(vec1, vec2)
    norm1 = numpy.linalg.norm(vec1)
    norm2 = numpy.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


class SemanticSearch():
    def __init__(self, model='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model)
        self.embeddings = None
        self.documents = None
        self.document_map = {}


    def generate_embedding(self, text):
        if len(text) == 0 or re.fullmatch(r'\s+', text):
            raise ValueError("Cannot embed an empty string")

        embedding = self.model.encode([text])[0]
        return embedding


    def build_embeddings(self, documents):
        self.documents = documents
        movie_str = []
        for doc in documents:
            self.document_map[int(doc["id"])] = doc
            movie_str.append(f'{doc["title"]}: {doc["description"]}')

        self.embeddings = self.model.encode(movie_str, show_progress_bar=True)
        with open('cache/movie_embeddings.npy', 'wb') as embed_file:
            numpy.save(embed_file, self.embeddings)

        return self.embeddings


    def load_or_create_embeddings(self, documents):
        self.documents = documents
        movie_str = []
        for doc in documents:
            self.document_map[doc["id"]] = doc
            movie_str.append(f'{doc["title"]}: {doc["description"]}')

        if os.path.exists('cache/movie_embeddings.npy'):
            self.embeddings = numpy.load('cache/movie_embeddings.npy')
            if len(self.embeddings) == len(documents):
                return self.embeddings
        else:
            self.embeddings = self.model.encode(movie_str, show_progress_bar=True)
            with open('cache/movie_embeddings.npy', 'wb') as embed_file:
                numpy.save(embed_file, self.embeddings)

            return self.embeddings


    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError('No embeddings loaded. Call `load_or_create_embeddings` first')

        embedding = self.generate_embedding(query)
        similarity_scores = []
        for e, d in zip(self.embeddings, self.documents):
            similarity_scores.append((cosine_similarity(embedding, e), d))

        similarity_scores.sort(key=lambda x: x[0], reverse=True)

        result = []
        for s in similarity_scores[:limit]:
            score = s[0]
            t, d = s[1]['title'], s[1]["description"]
            result.append({'score': score, 'title': t, 'description': d})
        return result


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None


    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc['id']:doc for doc in documents}

        all_chunks = []

        chunk_metadata = [] 
        chunk_size = 4
        overlap = 1
        for i, doc in enumerate(documents):
            chunks = []
            current_index = 0
            desc = doc.get('description', '').strip()
            if desc == '':
                continue
            
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', desc) if s.strip()]
            while current_index < len(sentences):
                part = sentences[current_index: current_index + chunk_size]
                chunk = ' '.join(part).strip()
                if chunk and chunk != sentences[-1]:
                    chunks.append(chunk)
                
                current_index += chunk_size - overlap
            
            for ci, c in enumerate(chunks):
                if c == '':
                    continue
                all_chunks.append(c)
                chunk_metadata.append({'movie_idx': i, 'chunk_idx': ci, 'total_chunks': len(chunks)})
            
        print(f"Length of all chunks: {len(all_chunks)}")
        #all_chunks = list(filter(lambda x: x != '', all_chunks))
        embedded_chunks = self.model.encode(all_chunks, batch_size=128, convert_to_numpy=True)
        self.chunk_embeddings = embedded_chunks

        print("Before save", self.chunk_embeddings.shape[0])

        self.chunk_metadata = chunk_metadata

        if not os.path.isdir('cache'):
            os.mkdir('cache')

        with open('cache/chunk_embeddings.npy', 'wb') as chunk_file:
            numpy.save(chunk_file, self.chunk_embeddings)

        with open('cache/chunk_metadata.json', 'w') as meta_json:
            json.dump({"chunks": chunk_metadata, "total_chunks": len(chunks)}, meta_json, indent=2)

        return self.chunk_embeddings


    def load_or_create_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc['id']:doc for doc in documents}

        if os.path.exists('cache/chunk_embeddings.npy') and os.path.exists('cache/chunk_metadata.json'):
            with open('cache/chunk_embeddings.npy', 'rb') as chunk_file:
                self.chunk_embeddings = numpy.load(chunk_file)

            with open('cache/chunk_metadata.json', 'r') as meta_file:
                self.chunk_metadata = json.load(meta_file)["chunks"]
            print(self.chunk_embeddings.shape[0])
            return self.chunk_embeddings
        else:
            print('No file(s) found. Rebuilding chunk embeddings')
            self.chunk_embeddings = self.build_chunk_embeddings(documents)
            return self.chunk_embeddings
           

    def search_chunks(self, query, limit):
        query = query.strip()

        query_embedding = self.generate_embedding(query)
        chunk_scores = []
        for ci, ce in enumerate(self.chunk_embeddings):
            similarity = cosine_similarity(ce, query_embedding)
            
            mi = self.chunk_metadata[ci]['movie_idx']
            chunk_scores.append({'chunk_idx': ci, 'movie_idx': mi, 'score': similarity})

        mi_to_score = {}
        for score in chunk_scores:
            mi = score['movie_idx']
            if mi not in mi_to_score or score['score'] > mi_to_score[mi]:
                mi_to_score[mi] = score['score']

        sorted_scores = sorted(mi_to_score.items(), key=lambda x: x[1], reverse=True)
        sorted_scores = [(s[0], s[1], self.documents[s[0]]['title'], self.documents[s[0]]['description']) for s in sorted_scores]
        return sorted_scores[:limit]

