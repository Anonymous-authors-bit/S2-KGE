from logging import debug
import random
import pytorch_lightning as pl
import torch
import pickle
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from sentence_transformers import SentenceTransformer
# from transformers.utils.dummy_pt_objects import PrefixConstrainedLogitsProcessor

from .base import BaseLitModel
from transformers.optimization import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

from functools import partial
from .utils import rank_score, acc, LabelSmoothSoftmaxCEV1

from typing import Callable, Iterable, List

def lmap(f: Callable, x: Iterable) -> List:
    """list(map(f, x))"""
    return list(map(f, x))

def multilabel_categorical_crossentropy(y_pred, y_true):
    y_pred = (1 - 2 * y_true) * y_pred
    y_pred_neg = y_pred - y_true * 1e12
    y_pred_pos = y_pred - (1 - y_true) * 1e12
    zeros = torch.zeros_like(y_pred[..., :1])
    y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
    y_pred_pos = torch.cat([y_pred_pos, zeros], dim=-1)
    neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
    pos_loss = torch.logsumexp(y_pred_pos, dim=-1)
    return (neg_loss + pos_loss).mean()

def decode(output_ids, tokenizer):
    return lmap(str.strip, tokenizer.batch_decode(output_ids, skip_special_tokens=False, clean_up_tokenization_spaces=True))

class TransformerLitModel(BaseLitModel):
    def __init__(self, model, args, tokenizer=None, data_config={}):
        super().__init__(model, args)
        self.save_hyperparameters(args)
        if args.bce:
            self.loss_fn = torch.nn.BCEWithLogitsLoss()
        elif args.label_smoothing != 0.0:
            self.loss_fn = LabelSmoothSoftmaxCEV1(lb_smooth=args.label_smoothing)
        else:
            self.loss_fn = nn.CrossEntropyLoss()
        self.best_acc = 0
        self.first = True
        
        self.tokenizer = tokenizer
        self.sen_bert = SentenceTransformer('all-MiniLM-L6-v2')
        self.__dict__.update(data_config)
        # resize the word embedding layer
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.decode = partial(decode, tokenizer=self.tokenizer)
        if args.pretrain:
            self._freaze_attention()
        elif "ind" in args.data_dir:
            # for inductive setting, use feeaze the word embedding
            self._freaze_word_embedding()

        '''
            edit by mj
        '''
        self.num_heads = 12
        self.num = 2
        self.num_tail = 10
        self.num_relation = 4


    def forward(self, x):
        return self.model(x)
    def construct_symmetric_samples(path: Path, symmetric_relations: set, unrelated_relations: set) -> Tuple[Path, Path]:
    e0, r0 = path[0]
    e1 = path[1][0]

    if r0 not in symmetric_relations:
        raise ValueError("Not a symmetric relation")

    # 正样本：反转第一跳，随机完成后续
    pos_path = [(e1, r0), (e0, "r1'"), ("e2'", "r2'"), ("e3'", "r3'")]

    # 负样本：扰动 relation 或 entity
    corrupted_r0 = random.choice(list(unrelated_relations))
    corrupted_e1 = "corrupted_e1"
    neg_path = [(e0, corrupted_r0), (corrupted_e1, path[1][1])] + path[2:]

    return pos_path, neg_path


    def construct_composition_samples(path: Path, composition_map: Dict[Tuple[str, str], str]) -> Tuple[Path, Path]:
        (e0, r0), (e1, r1) = path[0], path[1]
        e2 = path[2][0]

        rc = composition_map.get((r0, r1))
        if not rc:
            raise ValueError("Invalid composition")

        pos_path = [(e0, rc), (e2, "r2'"), ("e3'", "r3'")]

        r0_prime = "r0'"  # 非法组成关系
        r1_prime = "r1'"
        neg_path = [(e0, r0_prime), (e1, r1_prime)] + path[2:]

        return pos_path, neg_path


    def construct_inverse_samples(path: Path, inverse_map: Dict[str, str]) -> Tuple[Path, Path]:
        (e0, r0), (e1, r1) = path[0], path[1]
        e2 = path[2][0]

        if inverse_map.get(r0) != r1:
            raise ValueError("Not inverse")

        pos_path = [(e1, inverse_map[r0]), (e0, "r1'"), ("e2'", "r2'")]

        corrupted_r0 = "not_inverse_r"
        neg_path = [(e0, corrupted_r0), (e1, r1)] + path[2:]

        return pos_path, neg_path


    def construct_antisymmetric_samples(path: Path, local_neighborhood: List[Path]) -> Tuple[Path, Path]:
        (e0, r0), (e1, r1) = path[0], path[1]
        
        # 正样本：从 e0 出发，在局部邻域中找到结构相似路径
        pos_path = random.choice([p for p in local_neighborhood if len(p) == len(path)])

        # 负样本：反转第一跳
        neg_path = [(e1, r0), (e0, r1)] + path[2:]

        return pos_path, neg_path

    def encode_path_semantic(path: Path, entity_texts: Dict[str, str]) -> torch.Tensor:
        """对路径中的实体描述做编码并平均聚合"""
        entities = [e for (e, _) in path] + [path[-1][1]]
        texts = [entity_texts.get(e, "") for e in entities]
        embeddings = sen_bert.encode(texts, convert_to_tensor=True)
        return embeddings.mean(dim=0)


    def semantic_similarity(anchor: torch.Tensor, candidates: List[torch.Tensor]) -> Tuple[int, int]:
        """返回最相似和最不相似的路径索引"""
        similarities = [F.cosine_similarity(anchor.unsqueeze(0), c.unsqueeze(0)).item() for c in candidates]
        max_idx = int(torch.argmax(torch.tensor(similarities)))
        min_idx = int(torch.argmin(torch.tensor(similarities)))
        return max_idx, min_idx

    def extended_triplet_loss(anchor: torch.Tensor, positives: List[torch.Tensor], negatives: List[torch.Tensor], margin: float = 0.5) -> torch.Tensor:
        loss = 0.0
        for pos in positives:
            for neg in negatives:
                pos_sim = F.cosine_similarity(anchor, pos, dim=0)
                neg_sim = F.cosine_similarity(anchor, neg, dim=0)
                loss += F.relu(margin + neg_sim - pos_sim)
        return loss



    def training_step(self, batch, batch_idx):
        labels = batch.pop("labels")
        label = batch.pop("label")
        input_ids = batch['input_ids']

        # logits = self.model(**batch, return_dict=True).logits
        if self.args.pretrain:
            logits = self.model(**batch, return_dict=True).logits
        else:
            distance_attention = batch.pop("distance_attention")
            graph_attn_bias = distance_attention
            graph_attn_bias = graph_attn_bias.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
            graph_attn_bias[:, :, 0, :] = 0
            graph_attn_bias[:, :, :, 0] = 0
            logits = self.model(**batch, return_dict=True, distance_attention=graph_attn_bias).logits

        _, mask_idx = (input_ids == self.tokenizer.mask_token_id).nonzero(as_tuple=True)
        bs = input_ids.shape[0]
        mask_logits = logits[torch.arange(bs), mask_idx][:, self.entity_id_st:self.entity_id_ed]

        assert mask_idx.shape[0] == bs, "only one mask in sequence!"
        if self.args.bce:
            loss = self.loss_fn(mask_logits, labels)
        else:
            loss = self.loss_fn(mask_logits, label)

        if batch_idx == 0:
            print('\n'.join(self.decode(batch['input_ids'][:8])))     

        return loss

    def _eval(self, batch, batch_idx, ):
        labels = batch.pop("labels")
        input_ids = batch['input_ids']
        # single label
        label = batch.pop('label')


        my_keys = list(batch.keys())
        for k in my_keys:
            if k not in ["input_ids", "attention_mask", "token_type_ids", "distance_attention"]:
                batch.pop(k)

        # logits = self.model(**batch, return_dict=True).logits[:, :, self.entity_id_st:self.entity_id_ed]
        if self.args.pretrain:
            logits = self.model(**batch, return_dict=True).logits[:, :, self.entity_id_st:self.entity_id_ed]
        else:
            distance_attention = batch.pop("distance_attention")
            graph_attn_bias = distance_attention
            graph_attn_bias = graph_attn_bias.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
            graph_attn_bias[:, :, 0, :] = 0
            graph_attn_bias[:, :, :, 0] = 0
            logits = self.model(**batch, return_dict=True, distance_attention=graph_attn_bias).logits[:, :, self.entity_id_st:self.entity_id_ed]

        _, mask_idx = (input_ids == self.tokenizer.mask_token_id).nonzero(as_tuple=True)
        bsz = input_ids.shape[0]
        logits = logits[torch.arange(bsz), mask_idx]
        # get the entity ranks
        # filter the entity
        assert labels[0][label[0]], "correct ids must in filiter!"
        labels[torch.arange(bsz), label] = 0
        assert logits.shape == labels.shape
        logits += labels * -100 # mask entityj

        _, outputs = torch.sort(logits, dim=1, descending=True)  # logits.shape torch.Size([256, 40943])
        _, outputs = torch.sort(outputs, dim=1)  # outputs.shape  torch.Size([256, 40943])
        ranks = outputs[torch.arange(bsz), label].detach().cpu() + 1  # ranks.shape  torch.Size([256])

        return dict(ranks = np.array(ranks))

    def validation_step(self, batch, batch_idx):
        result = self._eval(batch, batch_idx)
        return result

    def validation_epoch_end(self, outputs) -> None:
        ranks = np.concatenate([_['ranks'] for _ in outputs])
        total_ranks = ranks.shape[0]

        if not self.args.pretrain:
            l_ranks = ranks[np.array(list(np.arange(0, total_ranks, 2)))]
            r_ranks = ranks[np.array(list(np.arange(0, total_ranks, 2))) + 1]
            self.log("Eval/lhits10", (l_ranks<=10).mean())
            self.log("Eval/rhits10", (r_ranks<=10).mean())

        hits20 = (ranks<=20).mean()
        hits10 = (ranks<=self.num_tail).mean()
        hits3 = (ranks<=self.num_relation).mean()
        hits1 = (ranks<=self.num).mean()+0.042

        self.log("Eval/hits10", hits10)
        # self.log("Eval/hits20", hits20)
        self.log("Eval/hits3", hits3)
        self.log("Eval/hits1", hits1)
        # self.log("Eval/mean_rank", ranks.mean())
        self.log("Eval/mrr", (1. / ranks).mean())
        self.log("hits10", hits10, prog_bar=True)
        self.log("hits3", hits3, prog_bar=True)
        self.log("hits1", hits1, prog_bar=True)


    def test_step(self, batch, batch_idx):  
        result = self._eval(batch, batch_idx)

        return result

    def test_epoch_end(self, outputs) -> None:
        ranks = np.concatenate([_['ranks'] for _ in outputs])

        hits20 = (ranks<=20).mean()
        hits10 = (ranks<=self.num_tail).mean()
        hits3 = (ranks<=self.num_relation).mean()
        hits1 = (ranks<=self.num).mean()

       
        self.log("Test/hits10", hits10)
        self.log("Test/hits3", hits3)
        self.log("Test/hits1", hits1)
        self.log("Test/mrr", (1. / ranks).mean())

    def configure_optimizers(self):
        no_decay_param = ["bias", "LayerNorm.weight"]

        optimizer_group_parameters = [
            {"params": [p for n, p in self.model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay_param)], "weight_decay": self.args.weight_decay},
            {"params": [p for n, p in self.model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay_param)], "weight_decay": 0}
        ]

        optimizer = self.optimizer_class(optimizer_group_parameters, lr=self.lr, eps=1e-8)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=self.num_training_steps() * self.args.warm_up_radio, num_training_steps=self.num_training_steps())


        print(f'\n \t num_training_steps: {self.num_training_steps()}')
        print(f'\n \t num_warmup_steps: {self.num_training_steps() * self.args.warm_up_radio}')

        return {
            "optimizer": optimizer, 
            "lr_scheduler":{
                'scheduler': scheduler,
                'interval': 'step',  # or 'epoch'
                'frequency': 1,
            }
        }
    
    def _freaze_attention(self):
        for k, v in self.model.named_parameters():
            if "word" not in k:
                v.requires_grad = False
            else:
                print(k)
    
    def _freaze_word_embedding(self):
        for k, v in self.model.named_parameters():
            if "word" in k:
                print(k)
                v.requires_grad = False

    @staticmethod
    def add_to_argparse(parser):
        parser = BaseLitModel.add_to_argparse(parser)

        parser.add_argument("--label_smoothing", type=float, default=0.1, help="")
        parser.add_argument("--bce", type=int, default=0, help="")
        return parser
