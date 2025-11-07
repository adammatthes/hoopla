from multimodal_lib import MultimodalSearch, verify_image_embedding, image_search_command

import argparse


def main():
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser('verify_image_embedding', help='Verify an image embedding')
    verify_parser.add_argument('path', type=str, help='filepath of image')

    image_parser = subparsers.add_parser('image_search', help='Assess image similarity with text')
    image_parser.add_argument('path', type=str, help='filepath of image')

    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(args.path)
        case "image_search":
            results = image_search_command(args.path)
            for i, r in enumerate(results):
                print(f'{i+1}. {r[0]["title"]} (similarity: {r[1]:.3f})')
                print(f'    {r[0]["description"][:100]} ...')
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
