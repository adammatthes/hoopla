import argparse
import json
import os
from hybrid_search_lib import HybridSearch
from google import genai
from dotenv import load_dotenv

K = 60

def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Summarize results of query"
    )
    summarize_parser.add_argument("query", type=str, help="query to submit")
    summarize_parser.add_argument("--limit", type=int, nargs='?', default=5, help="limit the number of results")

    citation_parser = subparsers.add_parser(
        "citations", help="Generate a citation-aware answer to a query"
    )

    citation_parser.add_argument("query", type=str, help="query to submit")
    citation_parser.add_argument("--limit", type=int, nargs='?', default=5, help='limit the number of results')

    question_parser = subparsers.add_parser(
        "question", help="Answer a question"
    )

    question_parser.add_argument("question", type=str, help="question to answer")
    question_parser.add_argument("--limit", type=int, nargs='?', default=5, help="limit the number of results return")

    args = parser.parse_args()

    match args.command:
        case "rag":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            query = args.query
            hs = HybridSearch(movies['movies'])
            results = hs.rrf_search(query, K, limit=5)

            prompt = f'''Answer the question or provide information based on the provided documents.
            This should be tailored to users of a movie streaming service.
            Query: {query}

            Documents:
            {results}

            Provide a comprehensive answer that addresses the query:'''

            load_dotenv()
            api_key = os.environ.get("GEMINI_API_KEY")
            client = genai.Client(api_key=api_key)

            response = client.models.generate_content(
                    model="gemini-2.0-flash-001",
                    contents=prompt)

            print("Search Results:")
            for r in results:
                print(f'- {r[1]["doc"]["title"]}')

            print("RAG Response")
            print(response.text)
        case "summarize":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            query = args.query
            limit = args.limit

            hs = HybridSearch(movies['movies'])
            results = hs.rrf_search(query, K, limit)

            load_dotenv()
            api_key = os.environ.get("GEMINI_API_KEY")
            client = genai.Client(api_key=api_key)
            prompt = f'''
            Provide information useful to this query by synthesizing information from multiple search results in detail.
            The goal is to provide comprehensive information so that users know what their options are.
            Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
            This should be tailored to users of a movie streaming service.
            Query: {query}
            Search Results:
            {results}
            Provide a comprehensive 3-4 sentence answer that combines information from multiple sources:
            '''
            response = client.models.generate_content(
                model="gemini-2.0-flash-001",
                contents=prompt
            )
            print("Search Results:")
            for r in results:
                print(f'    - {r[1]["doc"]["title"]}')
            print("LLM Summary")
            print(response.text)
        case "citations":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            query = args.query
            limit = args.limit

            hs = HybridSearch(movies['movies'])
            results = hs.rrf_search(query, K, limit)

            prompt = f'''
            Answer the question or provide information based on the provided documents.

            This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

            Query: {query}

            Documents:
            {results}

            Instructions:
            - Provide a comprehensive answer that addresses the query
            - Cite sources using [1], [2], etc. format when referencing information
            - If sources disagree, mention the different viewpoints
            - If the answer isn't in the documents, say "I don't have enough information"
            - Be direct and informative

            Answer:'''

            load_dotenv()
            api_key = os.environ.get("GEMINI_API_KEY")

            client = genai.Client(api_key=api_key)

            response = client.models.generate_content(
                        model="gemini-2.0-flash-001",
                        contents=prompt
                    )

            print("Search Results:")
            for r in results:
                print(f'    - {r[1]["doc"]["title"]}')

            print("LLM Answer:")
            print(response.text)
        case "question":
            with open('data/movies.json', 'r') as mov_file:
                movies = json.loads(mov_file.read())

            question = args.question
            limit = args.limit

            hs = HybridSearch(movies['movies'])
            results = hs.rrf_search(question, K, limit)

            prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

            This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            Question: {question}

            Documents:
            {results}

            Instructions:
            - Answer questions directly and concisely
            - Be casual and conversational
            - Don't be cringe or hype-y
            - Talk like a normal person would in a chat conversation

            Answer:"""

            load_dotenv()
            api_key = os.environ.get("GEMINI_API_KEY")
            client = genai.Client(api_key=api_key)

            response = client.models.generate_content(
                    model="gemini-2.0-flash-001",
                    contents=prompt
                    )

            print("Search Results:")
            for r in results:
                print(f'    - {r[1]["doc"]["title"]}')
            print("Answer:")
            print(response.text)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
