"""
model.py
--------
Defines the BERT-based classifier architecture for
Fake News Detection using PyTorch and HuggingFace Transformers.
"""

import torch
import torch.nn as nn
from transformers import BertModel


class BERTFakeNewsClassifier(nn.Module):
    """
    A BERT-based binary classifier for fake news detection.

    The model uses a pretrained 'bert-base-uncased' encoder followed
    by a dropout layer and a linear classification head.
    """

    def __init__(self, bert_model_name: str = "bert-base-uncased",
                 num_classes: int = 2, dropout: float = 0.3):
        """
        Initialize the classifier.

        Args:
            bert_model_name (str): Name of the pretrained BERT model.
            num_classes (int): Number of output classes (default 2).
            dropout (float): Dropout probability before the classifier head.
        """
        super(BERTFakeNewsClassifier, self).__init__()

        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            input_ids (torch.Tensor): Tokenized input IDs, shape (batch, seq_len).
            attention_mask (torch.Tensor): Attention mask, shape (batch, seq_len).

        Returns:
            torch.Tensor: Raw logits of shape (batch, num_classes).
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output  # (batch, hidden_size)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits
