from openai import OpenAI
import argparse
import pandas as pd
from tqdm import tqdm
from vllminf.utils import logger
import csv

def parse_args():
    parser = argparse.ArgumentParser(description="Run vLLM inference.")

    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B", help="Model name")
    parser.add_argument("--prompt", type=str, help="Prompt for inference")
    parser.add_argument("--max_tokens", type=int, default=4096, help="Maximum number of tokens to generate")
    parser.add_argument("--nodeid", type=str, default="localhost", help="Node ID for vLLM server")
    parser.add_argument("--port", type=int, default=8000, help="Port for vLLM server")

    parser.add_argument('--input_file', type=str, help='Path to input file containing prompts')
    parser.add_argument('--output_file', type=str, help='Path to output file to save responses')
    parser.add_argument('--prompt_column', type=str, default='prompt', help='Column name in input file that contains prompts')
    
    args = parser.parse_args()

    assert args.prompt or args.input_file, "Either --prompt or --input_file must be provided."
    if args.input_file and not args.output_file:
        args.output_file = args.input_file
        logger.info(f"No output file specified. Responses will be saved to {args.output_file}")


    return args

def call_api(client, model, prompt, max_tokens):
    response = client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens)
    return response.choices[0].text

def process_file(client, args):
    df = pd.read_csv(args.input_file)
    assert args.prompt_column in df.columns, f"Column '{args.prompt_column}' not found in input file."

    responses = []
    for prompt in tqdm(df[args.prompt_column], ncols=0, desc="Processing prompts"):
        response = call_api(client, args.model, prompt, args.max_tokens)
        responses.append(response)

    df[f'{args.model}_{args.prompt_column}'] = responses
    df.to_csv(args.output_file, index=False, quoting=csv.QUOTE_ALL)
    logger.info(f"Responses saved to {args.output_file}")

def main():
    args = parse_args()
    client = OpenAI(base_url=f'http://{args.nodeid}:{args.port}/v1', api_key='not-needed')
    if args.input_file:
        process_file(client, args)
    else:
        response = call_api(client, args.model, args.prompt, args.max_tokens)
        logger.info(response)