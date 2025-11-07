import os

from inverted_index import InvertedIndex
from semantic_search_lib import ChunkedSemanticSearch


def normalize(values):
    min_val, max_val = min(values), max(values)

    if min_val == max_val:
        return [0.0 for i in range(len(values))]

    normalized = [((v - min_val) / (max_val - min_val)) for v in values]

    return normalized


def rank_normalize(pairs):
    # pairs: list of (doc_id, score), sorted descending by score
    if not pairs:
        return {}
    # group by score to handle ties
    from collections import defaultdict

    score_to_ids = defaultdict(list)
    for doc_id, score in pairs:
        score_to_ids[score].append(doc_id)

    # unique scores in descending order
    unique_scores = sorted(score_to_ids.keys(), reverse=True)

    N = len(pairs)
    rank_dict = {}  # doc_id -> rank_index (0 is best)
    idx = 0
    for score in unique_scores:
        ids = score_to_ids[score]
        # average rank for ties
        start = idx
        end = idx + len(ids) - 1
        avg_rank = (start + end) / 2.0
        for doc_id in ids:
            rank_dict[doc_id] = avg_rank
        idx += len(ids)

    if N == 1:
        # only one item -> give it 1.0
        return {doc_id: 1.0 for doc_id in rank_dict}

    # convert rank to [0,1], where best -> 1.0, worst -> 0.0
    norm = {}
    for doc_id, r in rank_dict.items():
        norm[doc_id] = 1.0 - (r / (N - 1))
    return norm


def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank, k=60):
    return 1 / (k + rank)


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists('cache/index.pkl'):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        bm_ids = [b[0] for b in bm25_results]
        normalized_bm25 = normalize([b[1] for b in bm25_results])
        bm25_dict = {}
        for k, v in zip(bm_ids, normalized_bm25):
            bm25_dict[k] = max(v, bm25_dict.get(k, 0.0))


        sem_ids = [s[0] for s in semantic_results]
        normalized_semantic = normalize([s[1] for s in semantic_results])
        sem_dict = {k:v for k,v in zip(sem_ids, normalized_semantic)}
        for k, v in zip(sem_ids, normalized_semantic):
            sem_dict[k] = max(v, sem_dict.get(k, 0.0))


        normalized_docmap = {}
        for ID in set((*bm25_dict.keys(), *sem_dict.keys())):
            keyword_score = bm25_dict.get(ID, 0.0)
            semantic_score = sem_dict.get(ID, 0.0)
            h_score = hybrid_score(keyword_score, semantic_score, alpha)
            normalized_docmap[ID] = {}
            normalized_docmap[ID]["keyword"] = keyword_score
            normalized_docmap[ID]["semantic"] = semantic_score
            normalized_docmap[ID]["hybrid"] = h_score

                

        return sorted([i for i in normalized_docmap.items()], key=lambda x: x[1]['hybrid'], reverse=True)[:limit]





    def rrf_search(self, query, k, limit=10):
        bm25_results = self._bm25_search(query, limit * 1000)
        bm25_ranked = [b[0] for b in sorted(bm25_results, key=lambda x: x[1], reverse=True)]
        
        semantic_results = self.semantic_search.search_chunks(query, limit * 1000)
        semantic_ranked = [s[0] for s in sorted(semantic_results, key=lambda x: x[1], reverse=True)]

        doc_ranks = {}
        for doc_id in set((*bm25_ranked, *semantic_ranked)):
            doc_ranks[doc_id] = {}
            try:
                bm_index = bm25_ranked.index(doc_id)
                doc_ranks[doc_id]["bm25"] = bm_index + 1
            except ValueError:
                bm_index = None

            try:
                sem_index = semantic_ranked.index(doc_id)
                doc_ranks[doc_id]["semantic"] = sem_index + 1
            except ValueError:
                sem_index = None

            if doc_ranks[doc_id] == {}:
                continue

            doc_ranks[doc_id]["rrf"] = 0
            if bm_index is not None:
                doc_ranks[doc_id]["rrf"] += rrf_score(bm_index + 1, k)

            if sem_index is not None:
                doc_ranks[doc_id]["rrf"] += rrf_score(sem_index + 1, k)

            try:
                doc_ranks[doc_id]["doc"] = self.idx.docmap[doc_id]
            except:
                continue

        return sorted(doc_ranks.items(), key=lambda x: x[1]['rrf'], reverse=True)[:limit * 5]


