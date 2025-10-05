import enum
import torch
from torch.utils.data import  Dataset
from torch.utils.data._utils.collate import default_collate
from typing import Dict, List, Tuple, Union
import json
from transformers import PreTrainedTokenizer
import numpy as np
import collections
from tqdm import tqdm
import re
import copy

FCInst = collections.namedtuple('FCInst', 'question answer fact entity counterfactual_question counterfactual_answer counterfactual_fact')
FCFeat = collections.namedtuple('FCFeat', 'input_ids question_ids flag is_training counterfactual_input_ids counterfactual_question_ids counterfactual_flag')

def convert_instances_to_feature_tensors(instances: List[FCInst],
                                         tokenizer: PreTrainedTokenizer,
                                         max_seq_length: int,
                                         is_training: bool=False,
                                         sep_token_extra: bool = False,
                                         max_answer_length: int=20, model_num=None, task=None, tokenizer1=None) -> List[FCFeat]:
    features = []
    for idx, inst in enumerate(tqdm(instances)):
        target = inst.question
        fact = inst.fact
        fact = fact + '[SEP]' + inst.answer
        entity = inst.entity
        token_fact = tokenizer.tokenize(fact)
        token_entity = [tokenizer.tokenize(ner) for ner in entity]
        token_q = tokenizer.tokenize(target)
        mapmap = {}
        flag = [[0] * (len(token_fact) + 2)]
        for e in token_entity:
            idx = -1
            for i in range(len(token_fact)):
                idx = i
                flag1 = True
                for j in range(len(e)):
                    try:
                        if e[j] != token_fact[i+j]:
                            flag1=False
                            break
                    except:
                        flag1=False
                        break
                if flag1 == True:
                    for i in range(idx+1, idx+1+len(e)):
                        flag[0][i] = 1
                    break

        if is_training:    
            for i in range(len(token_q)):
                if i == 0:
                    continue
                tmp = copy.deepcopy(flag[i-1])
                for j in range(len(token_fact)):
                    if token_fact[j] == token_q[i-1] and tmp[j+1] == 1:
                        tmp[j+1] = 2
                flag.append(tmp)
        batch_input = tokenizer.encode(fact, add_special_tokens=True, truncation=True)
        target_ids = tokenizer.encode(target, add_special_tokens=True, truncation=True)

        counterfactual_target = inst.counterfactual_question
        counterfactual_fact = inst.counterfactual_fact
        counterfactual_fact = counterfactual_fact + '[SEP]' + inst.counterfactual_answer
        counterfactual_token_fact = tokenizer.tokenize(counterfactual_fact)
        counterfactual_token_entity = [tokenizer.tokenize(ner) for ner in entity]
        counterfactual_token_q = tokenizer.tokenize(counterfactual_target)
        counterfactual_flag = [[0] * (len(counterfactual_token_fact) + 2)]
        for e in counterfactual_token_entity:
            idx = -1
            for i in range(len(counterfactual_token_fact)):
                idx = i
                flag1 = True
                for j in range(len(e)):
                    try:
                        if e[j] != counterfactual_token_fact[i+j]:
                            flag1=False
                            break
                    except:
                        flag1=False
                        break
                if flag1 == True:
                    for i in range(idx+1, idx+1+len(e)):
                        counterfactual_flag[0][i] = 1
                    break

        if is_training:    
            for i in range(len(counterfactual_token_q)):
                if i == 0:
                    continue
                tmp = copy.deepcopy(counterfactual_flag[i-1])
                for j in range(len(counterfactual_token_fact)):
                    if counterfactual_token_fact[j] == counterfactual_token_q[i-1] and tmp[j+1] == 1:
                        tmp[j+1] = 2
                counterfactual_flag.append(tmp)
        counterfactual_batch_input = tokenizer.encode(counterfactual_fact, add_special_tokens=True, truncation=True)
        counterfactual_target_ids = tokenizer.encode(counterfactual_target, add_special_tokens=True, truncation=True)
        
        features.append(FCFeat(input_ids=batch_input,
                        question_ids=target_ids,
                        flag = flag,
                        is_training=is_training,
                        counterfactual_input_ids=counterfactual_batch_input,
                        counterfactual_question_ids=counterfactual_target_ids,
                        counterfactual_flag=counterfactual_flag))
    return features 

class FCDataset(Dataset):

    def __init__(self, file: Union[str, None], tokenizer: PreTrainedTokenizer,
                 pretrain_model_name: str,
                 number: int = -1,
                 max_question_len: int = 100,
                 max_answer_length: int = 30,
                 model_num=None,
                 tokenizer1=None,
                 mode='generation',
                 is_training=False) -> None:
        insts = []
        self.skip_num = 0
        self.tokenizer = tokenizer
        self.pretrain_model_name = pretrain_model_name
        print(f"[Data Info] Reading file: {file}")
        with open(file, 'r', encoding='utf-8') as read_file:
            data = json.load(read_file)
        if number >= 0:
            data = data[:number]

        for sample in tqdm(data):
            counterfactual_question = sample.get('counterfactual_question', sample['question'])
            counterfactual_answer = sample.get('counterfactual_answer', sample['answer'])
            counterfactual_fact = sample.get('counterfactual_fact', sample['fact'])
            
            insts.append(FCInst(question=str(sample['question']),
                                answer=str(sample['answer']),
                                fact = str(sample['fact']),
                                entity = sample['entity'],
                                counterfactual_question=str(counterfactual_question),
                                counterfactual_answer=str(counterfactual_answer),
                                counterfactual_fact=str(counterfactual_fact)))
            
        self._features = convert_instances_to_feature_tensors(instances=insts,
                                                              tokenizer=tokenizer,
                                                              max_seq_length=max_question_len,
                                                              sep_token_extra= "roberta" in pretrain_model_name or "bart" in pretrain_model_name or "checkpoint" in pretrain_model_name,
                                                              max_answer_length=max_answer_length, model_num=model_num, is_training=is_training)

    def __len__(self) -> int:
        return len(self._features)

    def __getitem__(self, idx) -> FCFeat:
        return self._features[idx]

    def collate_fn(self, batch: List[FCFeat]):
        max_wordpiece_length = max([len(feature.input_ids) for feature in batch])
        max_question_length = max([len(feature.question_ids) for feature in batch])

        max_counterfactual_wordpiece_length = max([len(feature.counterfactual_input_ids) for feature in batch])
        max_counterfactual_question_length = max([len(feature.counterfactual_question_ids) for feature in batch])

        for i, feature in enumerate(batch):
            padding_length = max_wordpiece_length - len(feature.input_ids)
            pad_label_length = max_question_length - len(feature.question_ids)
            flag = feature.flag
            flag = [item + [0] * (max_wordpiece_length - len(item)) for item in flag]
            if feature.is_training:
                flag = flag + [[0] * max_wordpiece_length] * (max_question_length - len(flag))

            counterfactual_padding_length = max_counterfactual_wordpiece_length - len(feature.counterfactual_input_ids)
            counterfactual_pad_label_length = max_counterfactual_question_length - len(feature.counterfactual_question_ids)
            counterfactual_flag = feature.counterfactual_flag
            counterfactual_flag = [item + [0] * (max_counterfactual_wordpiece_length - len(item)) for item in counterfactual_flag]
            if feature.is_training:
                counterfactual_flag = counterfactual_flag + [[0] * max_counterfactual_wordpiece_length] * (max_counterfactual_question_length - len(counterfactual_flag))

            batch[i] = FCFeat(input_ids=torch.tensor(feature.input_ids + [0] * padding_length, dtype=torch.long),
                               question_ids=torch.tensor(feature.question_ids + [0] * pad_label_length, dtype=torch.long),
                               flag=torch.tensor(flag, dtype=torch.long),
                               is_training=torch.tensor(feature.is_training, dtype=torch.bool),
                               counterfactual_input_ids=torch.tensor(feature.counterfactual_input_ids + [0] * counterfactual_padding_length, dtype=torch.long),
                               counterfactual_question_ids=torch.tensor(feature.counterfactual_question_ids + [0] * counterfactual_pad_label_length, dtype=torch.long),
                               counterfactual_flag=torch.tensor(counterfactual_flag, dtype=torch.long))
        results = FCFeat(*(default_collate(samples) for samples in zip(*batch)))
        return results                  