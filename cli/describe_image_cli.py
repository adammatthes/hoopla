import argparse
import mimetypes
from dotenv import load_dotenv
import os
from google import genai
#import types

def main():

    parser = argparse.ArgumentParser(
        prog='command',
        description='Program to describe images'
    )

    parser.add_argument('--image', type=str, help="the path to an image file")
    parser.add_argument('--query', type=str, help="a text query to rewrite based on the image")

    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"

    with open("data/paddington.jpeg", 'rb') as img:
        img_contents = img.read()

    load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    system_prompt = '''
    Given the included image and text query, rewrite the text query to improve search results from a movie database.
    Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    '''

    parts = [
        system_prompt,
        genai.types.Part.from_bytes(data=img_contents, mime_type=mime),
        args.query.strip()
    ]

    response = client.models.generate_content(
        model="gemini-2.0-flash-001",
        contents=parts
    )

    print(f'Rewritten query: {response.text.strip()}')
    if response.usage_metadata is not None:
        print(f'Total tokens: {response.usage_metadata.total_token_count}')

if __name__ == "__main__":
    main()
