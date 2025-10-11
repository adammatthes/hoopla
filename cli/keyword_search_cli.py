import argparse
import json
import re
import sys
import math

from nltk.stem import PorterStemmer
from prep_util import remove_punctuation, remove_stop_words, get_stop_words
from inverted_index import InvertedIndex, BM25_K1, BM25_B


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Builds inverted index")

    tf_parser = subparsers.add_parser("tf", help="Get token frequency in a doc id")
    tf_parser.add_argument("id", type=int, help="Doc Id")
    tf_parser.add_argument("term", type=str, help="Term to search for frequency")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency of a term")
    idf_parser.add_argument("idf_term", type=str, help="Term to search inverse document frequency")

    tfidf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF score for a query")
    tfidf_parser.add_argument("tfidf_id", type=int, help="Document ID")
    tfidf_parser.add_argument("tfidf_term", type=str, help="Term to calculate TF-IDF score")

    bm25idf_parser = subparsers.add_parser("bm25idf", help="Get BM25-IDF score for term")
    bm25idf_parser.add_argument("bm25_term", type=str, help="Term for BM25 score")

    bm25tf_parser = subparsers.add_parser("bm25tf", help="Get BM25-TF score")
    bm25tf_parser.add_argument("bm25tf_id", type=int, help="Doc ID for BM25-TF score")
    bm25tf_parser.add_argument("bm25tf_term", type=str, help="Term for BM25-TF score")
    bm25tf_parser.add_argument("bm25tf_k1", type=float, nargs='?', default=BM25_K1, help="Optional k1 value for BM25-TF score. Default is 1.5")
    bm25tf_parser.add_argument("bm25tf_b", type=float, nargs='?', default=BM25_B, help="Optional b value for length norm calculation")

    bm25_search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25_search_parser.add_argument("bm25_query", type=str, help="Search query for BM25")
    bm25_search_parser.add_argument("limit", type=int, nargs='?', default=5, help="Limit for number of results returned")

    args = parser.parse_args()

    match args.command:
        case "search":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)

            results = []
            stop_words = get_stop_words()

            no_punct_arg = remove_punctuation(args.query.lower())
                    
            arg_tokens = list(filter(lambda x: x != '', no_punct_arg.split()))
                    
            arg_tokens = remove_stop_words(arg_tokens, stop_words)

            stemmer = PorterStemmer()
            for t in arg_tokens:
                t = stemmer.stem(t)
                doc_ids = inverted.get_documents(t)
                results.extend(list(doc_ids))
                results.sort()
                if len(results) >= 5:
                    results = results[:5]
                    break
                
            
            results = [inverted.docmap[i] for i in results]

            results.sort(key=lambda x: x['id'])

            print(f'Searching for: {args.query}')
            for i in range(len(results[:5])):
                print(f'{results[i]["id"]}. {results[i]["title"]}') 
        case "build":
            inverted = InvertedIndex()
            inverted.build()
            inverted.save()
        case "tf":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)

            print(inverted.term_frequencies[args.id][args.term])
        case "idf":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)
            stemmer = PorterStemmer()

            term = args.idf_term
            term = stemmer.stem(remove_punctuation(term.lower()))

            docs = inverted.get_documents(term)
            doc_count = len(inverted.docmap)

            term_doc_count = len(docs)

            idf = math.log((doc_count + 1) / (term_doc_count + 1))

            print(f"Inverse document frequency of '{args.idf_term}' {idf:.2f}")
        case "tfidf":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)

            stemmer = PorterStemmer()

            term = stemmer.stem(remove_punctuation(args.tfidf_term.lower()))
            doc_id = args.tfidf_id

            tf = inverted.term_frequencies[doc_id][term]

            idf = math.log((len(inverted.docmap) + 1) / (len(inverted.get_documents(term)) + 1))
            tf_idf = tf * idf

            print(f"TF-IDF score of '{args.tfidf_term}' in document {doc_id}: {tf_idf:.2f}")
        case "bm25idf":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)

            term = args.bm25_term

            bm25_score = inverted.get_bm25_idf(term)
            print(f"BM25 IDF score of '{args.bm25_term}': {bm25_score:.2f}")
        case "bm25tf":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)

            doc_id = args.bm25tf_id
            term = args.bm25tf_term
            k1 = args.bm25tf_k1

            score = inverted.get_bm25_tf(doc_id, term, k1)
            print(f"BM25 TF score of '{args.bm25tf_term}' in document '{args.bm25tf_id}': {score:.2f}")
        case "bm25search":
            inverted = InvertedIndex()
            try:
                inverted.load()
            except FileNotFoundError as e:
                print(e)
                sys.exit(1)

            query = args.bm25_query
            limit = args.limit

            results = inverted.bm25_search(query, limit)

            formatted = [f'{i+1}. ({r[0]}) {inverted.docmap[r[0]]["title"]} - Score: {r[1]:.2f}' for i, r in enumerate(results)]
            print('\n'.join(formatted))
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
