import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os
import json
from model import Qwen3ForCausalLM, Qwen3Config


class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_data(file_path)

    def _load_data(self, file_path):
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(line)
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        input_ids = tokenized['input_ids'].squeeze(0)
        attention_mask = tokenized['attention_mask'].squeeze(0)
        
        return {
            'input_ids': input_ids,
            'labels': input_ids.clone(),
            'attention_mask': attention_mask
        }


class DummyDataset(Dataset):
    def __init__(self, vocab_size, seq_length, num_samples=1000):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        input_ids = torch.randint(0, self.vocab_size, (self.seq_length,))
        return {
            'input_ids': input_ids,
            'labels': input_ids.clone(),
            'attention_mask': torch.ones_like(input_ids)
        }


class Trainer:
    def __init__(self, model, config, train_dataloader, val_dataloader=None, device='cuda'):
        self.model = model.to(device)
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        self.optimizer = None
        self.scheduler = None
        self.global_step = 0
        self.epoch = 0

    def setup_optimizers(self, learning_rate=2e-5, weight_decay=0.01, warmup_steps=0):
        no_decay = ['bias', 'LayerNorm.weight', 'RMSNorm.weight']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                'weight_decay': weight_decay,
            },
            {
                'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
            },
        ]
        self.optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)
        total_steps = self.config.num_train_epochs * len(self.train_dataloader)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps)

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch + 1}")

        for batch in progress_bar:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            loss = outputs['loss']

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            total_loss += loss.item()
            self.global_step += 1

            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss / (progress_bar.n + 1):.4f}"
            })

            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint()

        return total_loss / len(self.train_dataloader)

    def validate(self):
        if self.val_dataloader is None:
            return None

        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Validation"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                total_loss += outputs['loss'].item()
        return total_loss / len(self.val_dataloader)

    def train(self):
        for _ in range(self.config.num_train_epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()

            log_info = {
                'epoch': self.epoch + 1,
                'global_step': self.global_step,
                'train_loss': train_loss,
                'val_loss': val_loss,
            }
            print(json.dumps(log_info, indent=2))

            self.epoch += 1

    def save_checkpoint(self, save_dir=None):
        if save_dir is None:
            save_dir = self.config.output_dir

        os.makedirs(save_dir, exist_ok=True)
        checkpoint_path = os.path.join(save_dir, f'checkpoint-{self.global_step}.pt')

        torch.save({
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }, checkpoint_path)

        print(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        print(f"Checkpoint loaded from {checkpoint_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Qwen3 MoE Training Script")
    parser.add_argument('--hidden_size', type=int, default=2048)
    parser.add_argument('--num_hidden_layers', type=int, default=24)
    parser.add_argument('--num_attention_heads', type=int, default=16)
    parser.add_argument('--intermediate_size', type=int, default=5632)
    parser.add_argument('--num_local_experts', type=int, default=8)
    parser.add_argument('--num_experts_per_tok', type=int, default=2)
    parser.add_argument('--vocab_size', type=int, default=151936)
    parser.add_argument('--max_position_embeddings', type=int, default=8192)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--seq_length', type=int, default=512)
    parser.add_argument('--num_train_epochs', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--save_steps', type=int, default=100)
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Tokenizer arguments
    parser.add_argument('--tokenizer_path', type=str, default=None, help="Path to tokenizer (e.g., 'Qwen/Qwen2-7B')")
    parser.add_argument('--train_data_path', type=str, default=None, help="Path to training data (text file, one line per sample)")
    parser.add_argument('--val_data_path', type=str, default=None, help="Path to validation data")

    args = parser.parse_args()

    config = Qwen3Config(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_attention_heads,
        max_position_embeddings=args.max_position_embeddings,
        num_local_experts=args.num_local_experts,
        num_experts_per_tok=args.num_experts_per_tok,
    )

    config.batch_size = args.batch_size
    config.num_train_epochs = args.num_train_epochs
    config.save_steps = args.save_steps
    config.output_dir = args.output_dir

    model = Qwen3ForCausalLM(config)

    # Load tokenizer if provided
    tokenizer = None
    if args.tokenizer_path:
        from transformers import AutoTokenizer
        print(f"Loading tokenizer from {args.tokenizer_path}...")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
        # Set padding token if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    # Create dataset
    if args.train_data_path and tokenizer:
        print(f"Loading training data from {args.train_data_path}...")
        train_dataset = TextDataset(args.train_data_path, tokenizer, max_length=args.seq_length)
    else:
        print("Using dummy dataset (no tokenizer or data path provided)...")
        train_dataset = DummyDataset(
            vocab_size=config.vocab_size,
            seq_length=args.seq_length,
            num_samples=1000
        )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    # Create validation dataset
    val_dataloader = None
    if args.val_data_path and tokenizer:
        print(f"Loading validation data from {args.val_data_path}...")
        val_dataset = TextDataset(args.val_data_path, tokenizer, max_length=args.seq_length)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False
        )

    trainer = Trainer(
        model=model,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        device=args.device
    )

    trainer.setup_optimizers(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )

    print("Starting training...")
    trainer.train()
    print("Training complete!")


if __name__ == "__main__":
    main()
