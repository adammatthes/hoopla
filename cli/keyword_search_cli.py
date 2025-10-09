import argparse
import json
import re
from nltk.stem import PorterStemmer


def remove_punctuation(string):
    tokens = re.findall(r'\s+|\S+', string)
    for i in range(len(tokens)):
        for c in tokens[i]:
            val = ord(c)
            if val in range(33,47) or val in range(58, 65) or val in range(91, 97) or val in range(123, 127):
                tokens[i] = tokens[i].replace(c, '')

    return ''.join(tokens)


def remove_stop_words(tokens, stopwords):
    return list(filter(lambda x: x not in stopwords, tokens))


def get_stop_words():
    with open("data/stopwords.txt") as stop_file:
        stopwords = stop_file.read().splitlines()

    return stopwords

    
def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            results = []
            with open("data/movies.json") as movie_file:
                movies = json.loads(movie_file.read())
                stop_words = get_stop_words()
                for movie in movies["movies"]:
                    no_punct_arg = remove_punctuation(args.query.lower())
                    no_punct_mov = remove_punctuation(movie['title'].lower())
                    
                    arg_tokens = list(filter(lambda x: x != '', no_punct_arg.split()))
                    mov_tokens = list(filter(lambda x: x != '', no_punct_mov.split()))
                    
                    arg_tokens = remove_stop_words(arg_tokens, stop_words)
                    mov_tokens = remove_stop_words(mov_tokens, stop_words)

                    match_found = False
                    stemmer = PorterStemmer()
                    for t in arg_tokens:
                        t = stemmer.stem(t)
                        for m in mov_tokens:
                            m = stemmer.stem(m)
                            if t in m:
                                match_found = True
                    if match_found:
                        results.append(movie)
                                

                results.sort(key=lambda x: x['id'])

            print(f'Searching for: {args.query}')
            for i in range(len(results[:5])):
                print(f'{i+1}. {results[i]["title"]}')
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
