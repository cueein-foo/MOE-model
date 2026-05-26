import torch
from torch.utils.data import Dataset, IterableDataset
import json
import os
from typing import List, Dict, Optional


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


class TextIterableDataset(IterableDataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __iter__(self):
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    tokenized = self.tokenizer(
                        line,
                        truncation=True,
                        max_length=self.max_length,
                        padding='max_length',
                        return_tensors='pt'
                    )
                    input_ids = tokenized['input_ids'].squeeze(0)
                    attention_mask = tokenized['attention_mask'].squeeze(0)
                    yield {
                        'input_ids': input_ids,
                        'labels': input_ids.clone(),
                        'attention_mask': attention_mask
                    }


class JsonlDataset(Dataset):
    def __init__(self, file_path, tokenizer, text_key='text', max_length=512):
        self.tokenizer = tokenizer
        self.text_key = text_key
        self.max_length = max_length
        self.data = self._load_data(file_path)

    def _load_data(self, file_path):
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        item = json.loads(line)
                        if self.text_key in item:
                            data.append(item[self.text_key])
                    except json.JSONDecodeError:
                        continue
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


class ConcatDataset(Dataset):
    def __init__(self, datasets: List[Dataset]):
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.cumulative_lengths = [sum(self.lengths[:i+1]) for i in range(len(self.lengths))]

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, idx):
        for i, cum_len in enumerate(self.cumulative_lengths):
            if idx < cum_len:
                if i == 0:
                    return self.datasets[i][idx]
                return self.datasets[i][idx - self.cumulative_lengths[i-1]]
        raise IndexError("Index out of range")


def create_dataloaders(
    train_path: str,
    val_path: Optional[str] = None,
    batch_size: int = 4,
    shuffle: bool = True,
    **dataset_kwargs: Dict
):
    if train_path.endswith('.jsonl'):
        train_dataset = JsonlDataset(train_path, **dataset_kwargs)
    else:
        train_dataset = TextDataset(train_path, **dataset_kwargs)
    
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )
    
    val_dataloader = None
    if val_path is not None:
        if val_path.endswith('.jsonl'):
            val_dataset = JsonlDataset(val_path, **dataset_kwargs)
        else:
            val_dataset = TextDataset(val_path, **dataset_kwargs)
        
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
    
    return train_dataloader, val_dataloader


def load_tokenizer(tokenizer_path=None):
    try:
        from transformers import AutoTokenizer
        if tokenizer_path is not None:
            return AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            print("Warning: No tokenizer path provided. Using dummy tokenizer for testing.")
            return DummyTokenizer()
    except ImportError:
        print("Warning: transformers not found. Using dummy tokenizer for testing.")
        return DummyTokenizer()


class DummyTokenizer:
    def __init__(self, vocab_size=151936):
        self.vocab_size = vocab_size
        self.pad_token_id = 0

    def __call__(self, text, truncation=True, max_length=512, padding='max_length', return_tensors='pt'):
        import random
        input_ids = torch.randint(1, self.vocab_size, (max_length,))
        attention_mask = torch.ones_like(input_ids)
        return {
            'input_ids': input_ids.unsqueeze(0),
            'attention_mask': attention_mask.unsqueeze(0)
        }
