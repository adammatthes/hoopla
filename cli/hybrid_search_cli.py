import argparse
import json

from semantic_search_lib import ChunkedSemanticSearch
from hybrid_search_lib import HybridSearch
from sentence_transformers import CrossEncoder

import os
from dotenv import load_dotenv
from google import genai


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
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, dest="enhance_method", choices=["individual", "batch", "cross_encoder"], help="Use an LLM to rerank results")
    rrf_search_parser.add_argument("--evaluate", action="store_true",  help="Have an LLM evaluate the quality of the results")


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
            debug_log = []
            debug_log.append(f"ORIGINAL QUERY: {args.query}")

            enhanced_query = None
            if args.enhance in ['spell', 'rewrite', 'expand']:
                prompt = {
                "spell": f'''Fix any spelling errors in this movie search query.
                Only correct obvious typos. Don\'t change correctly spelled words.
                Query: "{args.query}"
                If no errors, return the original query.
                Corrected:''',
                
                "rewrite": f'''Rewrite this movie search to be more specific and searchable.
                Original: "{args.query}"
                Consider:
                - Common movie knowledge (famous actors, popular films)
                - Genre conventions (horror = scary, animation = cartoon)
                - Keep it concise (under 10 words)
                - It should be a google style search query that\'s very specific
                - Don\'t use boolean logic

                Examples:

                - "that bear movie where leo gets attacked" -> "The Revenant Leonardo Dicaprio bear attack"
                - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"
                Rewritten query:''',

                "expand": f'''Expand this movie search query with related terms.
                Add synonyms and related concepts that might appear in movie descriptions.
                Keep expansions relevant and focused.
                This will be appended to the original query.
                Examples:
                - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                - "action movie with bear" -> "action thriller bear chase fight adventure"
                - "comedy with bear" -> "comedy funny bear humor lighthearted"
                Query: "{args.query}"'''
                }[args.enhance]

                load_dotenv()
                api_key = os.environ.get("GEMINI_API_KEY")
                client = genai.Client(api_key=api_key)

                response = client.models.generate_content(
                            model="gemini-2.0-flash-001",
                            contents=prompt
                        )
                
                enhanced_query = response.text
                debug_log.append(f"QUERY AFTER ENHANCEMENTS: {enhanced_query}")


            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            hs = HybridSearch(movies['movies'])
            results = hs.rrf_search(args.query, args.k, args.limit)
            
            debug_log.append(f"RESULTS FROM RRF SEARCH: {[r[1]['doc']['title'] for r in results]}")

            if args.enhance_method:
                load_dotenv()
                api_key = os.environ.get("GEMINI_API_KEY")
                client = genai.Client(api_key=api_key)
                prompt = '''Rate how well this movie matches the search query.
                Query: "{0}"
                Movie: {1} - {2}
                Consider:
                - Direct relevance to query
                - User intent (what they\'re looking for)
                - Content appropriateness

                Rate 0-10 (10 = perfect match).
                Give me ONLY the number in your response, no other text or explanation.

                Score:'''
                rerankings = []
                

                if args.enhance_method == 'batch':
                    prompt = f'''Rank these movies by relevance to the search query.
                    Query: "{args.query}"
                    Movies:
                    {results}
                    Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else.
                    Example:
                    [75, 12, 34, 2, 1]
                    '''

                    response = client.models.generate_content(
                                model="gemini-2.0-flash-001",
                                contents=prompt
                            )

                    llm_rankings = json.loads(response.text)
                    for rank in llm_rankings:
                        for r in results:
                            if r[0] == rank:
                                rerankings.append(r)

                    
                    debug_log.append(f"RESULTS AFTER RERANKING: {[r[1]['doc']['title'] for r in rerankings]}")
                    print("Reranking top {args.limit} results using batch method...")
                    print("Reciprocal Rank Fusion Results for '{args.query}'")
                    for i, r in enumerate(rerankings[:args.limit]):
                        print(f"{i+1}. {r[1]['doc']['title']}")
                        print(f"    Rerank Rank: {i+1}")
                        print(f"    RRF Score: {r[1]['rrf']}")
                        print(f"    BM25 Rank: {r[1]['bm25']}, Semantic Rank: {r[1]['semantic']}")
                        print(f"    {r[1]['doc']['description'][:100]}...")
                    print('\n'.join(debug_log))
                    return
                elif args.enhance_method == 'cross_encoder':
                    pairs = []
                    for r in results:
                        pairs.append([args.query, f"{r[1]['doc']['title']} - {r[1]['doc']}"])
                    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
                    scores = cross_encoder.predict(pairs)

                    new_result = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
                    
                    debug_log.append(f"RESULTS AFTER RERANKING: {[r[0][1]['doc']['title'] for r in new_result]}")

                    print(f"Reranking top {args.limit} results using cross_encoder method...")
                    print(f"Reciprocal Rank Fusion Results for '{args.query}':")
                    for i, r in enumerate(new_result):
                        print(f"{i+1}. {r[0][1]['doc']['title']}")
                        print(f"    Cross Encoder Score: {r[1]}")
                        print(f"    RRF Score: {r[0][1]['rrf']}")
                        print(f"    BM25 Rank: {r[0][1]['bm25']}, Semantic Rank: {r[0][1]['semantic']}")
                        print(f"    {r[0][1]['doc']['description'][:100]}...")
                    print('\n'.join(debug_log))
                    return
                else:
                    for i, r in enumerate(results):
                        response = client.models.generate_content(
                                    model="gemini-2.0-flash-001",
                                    contents=prompt.format(args.query, r[1]['doc']['title'], r[1]['doc'])
                                )

                        rerankings.append(r, int(response.text))
                        time.sleep(3)

                    results = [r[0] for r in sorted(rerankings, key=lambda x: (x[1], x[0][1]['rrf']))]
                    debug_log.append("RESULT AFTER RERANKING: {[r[1]['doc']['title'] for r in results]}")


            for i, r in enumerate(results):
                ID = r[0]
                title = r[1]['doc']['title']
                desc = r[1]['doc']['description']
                rrf = r[1]['rrf']
                try:
                    bm25 = r[1]['bm25']
                except:
                    bm25 = ''
                try:
                    sem = r[1]['semantic']
                except:
                    sem = ''

                print(f'{i+1}. {title}')
                print(f'    RRF Score: {rrf:.3f}')
                print(f'    BM25 Rank: {bm25}, Semantic Rank: {sem}')
                print(f'    {desc[:100]}...')



            if enhanced_query is not None:
                print(f"Enhanced query: ({args.enhance}): '{args.query}' -> '{enhanced_query}'")
            
            if args.evaluate:
                load_dotenv()
                api_key = os.environ.get("GEMINI_API_KEY")
                client = genai.Client(api_key=api_key)

                prompt = f'''Rate how relevant each result is to this query on a 0-3 scale:
                    Query: "{args.query}"
                    Results: {chr(10).join(str(r[1]["doc"]["title"] + r[1]["doc"]["description"]) for r in results)}
                    Scale:
                        - 3: Highly relevant
                        - 2: Relevant
                        - 1: Marginally relevant
                        - 0: Not relevant
                    Do NOT give any numbers other than 0, 1, 2, or 3.
                    Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:
                        [2, 0, 3, 2, 0, 1]'''
                
                response = client.models.generate_content(
                            model="gemini-2.0-flash-001",
                            contents=prompt)

                llm_evals = eval(response.text)
                for i, r in enumerate(results):
                    try:
                        print(f'{i+1}. {r[1]["doc"]["title"]}: {llm_evals[i]}/3')
                    except IndexError:
                        break


            print('\n'.join(debug_log))
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
