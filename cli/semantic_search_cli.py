#!/usr/bin/python3

import argparse
import json
import re

from semantic_search_lib import SemanticSearch, verify_model, embed_text, verify_embeddings, embed_query_text, ChunkedSemanticSearch

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser("verify", help="Displays the model used")

    embed_parser = subparsers.add_parser("embed_text", help="Embed text using a model")
    embed_parser.add_argument("text", type=str, help="Text to embed")

    verify_embed_parser = subparsers.add_parser("verify_embeddings", help="Show data about current embeddings")

    embed_query_parser = subparsers.add_parser("embedquery", help="Embed a query string")
    embed_query_parser.add_argument("query", type=str, help="Query to embed")

    search_parser = subparsers.add_parser("search", help="Search for semantic similarity")
    search_parser.add_argument("search_query", type=str, help="Query to search")
    search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Limit on results returned")

    chunk_parser = subparsers.add_parser("chunk", help="Chunks text into groups")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, nargs='?', default=200, help="Size of chunks")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Number of words to overlap per chunk")

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="Chunk text semantically")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to semantically chunk")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=4, help="Max number of sentences per chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="Number of sentences to overlap between chunk")

    embed_chunker = subparsers.add_parser("embed_chunks", help="Embed chunked text")

    rebuild_chunker = subparsers.add_parser("rebuild", help="Rebuild the embedded chunks")
   
    search_chunk_parser = subparsers.add_parser("search_chunked", help="Search chunk embeds")
    search_chunk_parser.add_argument("query", type=str, help="Text to search")
    search_chunk_parser.add_argument("--limit", type=int, nargs='?', default=5, help="Set max results returned")



    args = parser.parse_args()

    match args.command:
        case 'verify':
            verify_model()
        case 'embed_text':
            embed_text(args.text)
        case 'verify_embeddings':
            verify_embeddings()
        case 'embedquery':
            query = args.query
            embed_query_text(query)
        case 'search':
            ss = SemanticSearch()
            
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            ss.load_or_create_embeddings(movies['movies'])
            results = ss.search(args.search_query, args.limit)
            for i, r in enumerate(results):
                print(f'{i+1}. {r["title"]} ({r["score"]:.4f}){chr(10)}{chr(9)}{r["description"]}')
        case "chunk":
            words = args.text.split()
            overlap = args.overlap
            current_chunk = []
            current_index = 0
            print(f'Chunking {len(args.text)} characters')
            for i in range((len(words) // args.chunk_size) + 1):
                if current_index >= len(words):
                    break
                current_chunk.append(f'{i+1}.')
                for w in words[current_index:current_index + args.chunk_size]:
                    current_chunk.append(w)
                print(' '.join(current_chunk))
                current_index += args.chunk_size - overlap
                current_chunk.clear()
        case "semantic_chunk":
            sentences = re.split(r"(?<=[.!?])\s+", args.text.strip())
            sentences = list(filter(lambda x: x != '', sentences))
            max_size = args.max_chunk_size
            overlap = args.overlap
            current_index = 0
            last_printed_index = 0
            current_chunk = []
            i = 0
            print(f'Semantically chunking {len(args.text)} characters')
            while True:
                if last_printed_index >= len(sentences):
                    break
                current_chunk.append(f'{i+1}.')
                for s in sentences[current_index: current_index + max_size]:
                    current_chunk.append(s)
                print(' '.join(current_chunk))
                last_printed_index += max_size - 1
                current_index += max_size - overlap
                if sentences[-1] in current_chunk:
                    break
                current_chunk.clear()
                i += 1
        case "rebuild":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            css = ChunkedSemanticSearch()
            embeddings = css.build_chunk_embeddings(movies['movies'])
            print(f'Rebuilt {len(embeddings)} chunked embeddings')
        case "embed_chunks":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            css = ChunkedSemanticSearch()
            emb = css.load_or_create_chunk_embeddings(movies['movies'])
            print(f'Generated {len(emb)} chunked embeddings')
        case "search_chunked":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            css = ChunkedSemanticSearch()
            css.load_or_create_chunk_embeddings(movies['movies'])
            results = css.search_chunks(args.query.strip(), args.limit)
            for i, r in enumerate(results):
                if not r[2].strip():
                    continue
                print(f"{chr(10)}{i+1} {r[2]} (score: {r[1]:.4f})")
                print(f"    {r[3][:100]}...")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
