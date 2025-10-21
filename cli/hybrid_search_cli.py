import argparse
import json

from semantic_search_lib import ChunkedSemanticSearch
from hybrid_search_lib import HybridSearch


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize values from the command line")
    normalize_parser.add_argument("values", type=str, nargs='+', default='', help="One or more values to normalize")

    weighted_search_parser = subparsers.add_parser("weighted-search", help="Perform a weighted search on a query")
    weighted_search_parser.add_argument("query", type=str, help="The query for the weighted search")
    weighted_search_parser.add_argument("--alpha", type=float, nargs='?', default=0.5, help="constant for dynamic control")
    weighted_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Limit for number of results")

    rrf_search_parser = subparsers.add_parser("rrf-search", help="Perform a Reciprocal Rank Fusion search")
    rrf_search_parser.add_argument("query", type=str, help="The query for rrf-search")
    rrf_search_parser.add_argument("--k", type=int, nargs='?', default=60, help="k value: a lower value gives more weight to higher ranked matches")
    rrf_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Set limit for number of results returned")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            try:
                values = sorted(map(float, args.values))
            except:
                return
            min_val, max_val = values[0], values[-1]
            normalized = []

            if min_val == max_val:
                normalized = [1.0 for i in range(len(values))]
            else:
                normalized = [((v - min_val) / (max_val - min_val)) for v in values]

            for n in normalized:
                print(f'* {n:.4f}')
        case "weighted-search":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            hs = HybridSearch(movies['movies'])
            results = hs.weighted_search(args.query, args.alpha, args.limit)
            for i, r in enumerate(results):
                print(f'{i+1}. {hs.idx.docmap[r[0]]["title"]}')
                print(f'    Hybrid Score: {r[1]["hybrid"]:.4f}')
                print(f'    BM25: {r[1]["keyword"]:.4f}, Semantic: {r[1]["semantic"]:.4f}')
                print(hs.idx.docmap[r[0]]["description"][:100], '...')
        case "rrf-search":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            hs = HybridSearch(movies['movies'])
            results = hs.rrf_search(args.query, args.k, args.limit)
            for i, r in enumerate(results):
                ID = r[0]
                title = r[1]['doc']['title']
                desc = r[1]['doc']['description']
                rrf = r[1]['rrf']
                bm25 = r[1]['bm25']
                sem = r[1]['semantic']

                print(f'{i+1}. {title}')
                print(f'    RRF Score: {rrf:.3f}')
                print(f'    BM25 Rank: {bm25}, Semantic Rank: {sem}')
                print(f'    {desc[:100]}...')
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
