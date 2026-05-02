import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import DistilBertModel


class AmazonABSADataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len=256):
        self.tokenizer = tokenizer
        self.data = dataframe.reset_index(drop=True)
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        review = str(self.data.iloc[index]['review'])
        aspect = str(self.data.iloc[index]['aspect'])
        target = self.data.iloc[index]['sentiment']

        # Concat: [CLS] review [SEP] aspect [SEP]
        encoding = self.tokenizer.encode_plus(
            review,
            aspect,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
            verbose=False,
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'targets': torch.tensor(target, dtype=torch.long)
        }


class DistilBertForABSA(nn.Module):
    def __init__(self, num_classes=3):
        super(DistilBertForABSA, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.distilbert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        output = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        # Use the [CLS] token representation for classification
        pooled_output = output[0][:, 0]
        return self.classifier(self.dropout(pooled_output))