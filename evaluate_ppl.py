"""
Perplexity evaluation script for large language models.
Usage: python evaluate_ppl.py --model_path <path> --data_path <path> --tokenizer_path <path>
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import math
from tqdm import tqdm

from model import Qwen3Config, Qwen3ForCausalLM
from data import TextDataset


def calculate_perplexity(model, dataloader, device, max_batches=None):
    """
    Calculate perplexity on the given dataset.
    Perplexity = exp(average loss)
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    criterion = nn.CrossEntropyLoss(reduction='none')

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            if max_batches and batch_idx >= max_batches:
                break

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            # Shift for causal LM: predict next token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Calculate loss
            loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

            # Consider only non-padded tokens
            shift_attention_mask = attention_mask[..., 1:].contiguous()
            valid_tokens = shift_attention_mask.view(-1).float()
            total_loss += (loss * valid_tokens).sum().item()
            total_tokens += valid_tokens.sum().item()

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)

    return perplexity, avg_loss


def main():
    parser = argparse.ArgumentParser(description="Evaluate perplexity of LLMs")
    parser.add_argument("--model_path", type=str, default=None, help="Path to model weights (.pt file)")
    parser.add_argument("--data_path", type=str, required=True, help="Path to evaluation data (text file, one line per sample)")
    parser.add_argument("--tokenizer_path", type=str, required=True, help="Path to tokenizer")
    parser.add_argument("--config", type=str, default=None, help="Path to model config (JSON)")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_batches", type=int, default=None, help="Max number of batches for quick test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Load config
    if args.config:
        import json
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
        config = Qwen3Config(**config_dict)
    else:
        config = Qwen3Config()

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    # Load model
    print(f"Loading model from {args.model_path}...")
    model = Qwen3ForCausalLM(config)
    if args.model_path:
        state_dict = torch.load(args.model_path, map_location=args.device)
        model.load_state_dict(state_dict)
    model = model.to(args.device)

    # Load dataset
    print(f"Loading dataset from {args.data_path}...")
    dataset = TextDataset(args.data_path, tokenizer, max_length=args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Calculate perplexity
    print("Calculating perplexity...")
    perplexity, avg_loss = calculate_perplexity(model, dataloader, args.device, args.max_batches)

    print(f"\n{'='*50}")
    print(f"Results:")
    print(f"  Average Loss: {avg_loss:.4f}")
    print(f"  Perplexity:   {perplexity:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
