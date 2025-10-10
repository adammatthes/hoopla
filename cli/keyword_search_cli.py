import argparse
import json
import re
import sys

from nltk.stem import PorterStemmer
from prep_util import remove_punctuation, remove_stop_words, get_stop_words
from inverted_index import InvertedIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Builds inverted index")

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
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
