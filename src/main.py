import os.path
import math
import json
import shutil
import time
from itertools import islice
from pathlib import Path

import hydra
import wandb
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.cuda import amp
import torch.multiprocessing as mp
import torch.distributed as dist
from tqdm import tqdm
from torch.optim.lr_scheduler import LambdaLR

from dataload.data_load import load_data
from dataload.data_preprocess import prepare_preprocessed_data
from utils.metrics import *
from utils.common import *
from utils.evaluation import evaluate
from utils.resume import save_resume, restore_resume

### custom your wandb setting here ###
# os.environ["WANDB_API_KEY"] = ""
os.environ.setdefault("WANDB_MODE", "offline")

def train(model, optimizer, scaler, scheduler, dataloader, local_rank, cfg, early_stopping):
    model.train()
    torch.set_grad_enabled(True)

    sum_loss = torch.zeros(1).to(local_rank)
    sum_auc = torch.zeros(1).to(local_rank)

    max_steps = cfg.max_steps or math.ceil(cfg.num_epochs * math.ceil(cfg.dataset.pos_count / cfg.batch_size))
    interval = getattr(cfg, 'save_every', 0)
    if interval < 0 or interval % cfg.accumulation_steps:
        raise ValueError('save_every must be a positive multiple of accumulation_steps')
    resume_path = Path(cfg.result_dir or cfg.path.pred_dir) / 'last.pt' if interval else None
    signature = dict(checkpoint_signature(cfg), batch_size=cfg.batch_size,
                     accumulation_steps=cfg.accumulation_steps, max_steps=max_steps,
                     optimizer=OmegaConf.to_container(cfg.optimizer, resolve=True),
                     warmup_ratio=cfg.warmup_ratio, val_steps=cfg.val_steps,
                     val_skip_epochs=cfg.val_skip_epochs, early_stop_patience=cfg.early_stop_patience,
                     npratio=cfg.npratio, dropout=cfg.dropout_probability) if interval else None
    # A wall-clock budget for one sitting: save and leave cleanly instead of being
    # killed mid-step. It is deliberately NOT part of `signature`, so chunks of
    # different lengths still resume each other. max_steps is in the signature, so
    # capping steps per chunk instead would make the next resume fail.
    budget = 60 * (getattr(cfg, 'time_budget_minutes', 0) or 0)
    if budget and not interval:
        raise ValueError('time_budget_minutes needs save_every, or the chunk would leave '
                         'nothing to resume from')
    start = 0
    iterator = iter(dataloader)
    if getattr(cfg, 'resume', False):
        if not resume_path.exists():
            raise FileNotFoundError(resume_path)
        # Rebuild deterministic iterator position before restoring RNG state.
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        if saved.get('signature') != signature:
            raise ValueError('Resume configuration/data mismatch')
        start = saved['progress']['step']
        if saved['progress']['finished']:
            print('Run already finished.', flush=True)
            return
        for _ in range(start % math.ceil(cfg.dataset.pos_count / cfg.batch_size)):
            next(iterator)
        state = restore_resume(resume_path, model, optimizer, scheduler, scaler, signature)
        sum_loss.fill_(state['sum_loss'])
        sum_auc.fill_(state['sum_auc'])
        early_stopping.__dict__.update(state['early_stopping'])
        print(f'Resumed minibatch {start}/{max_steps}', flush=True)

    # Started after the resume replay above, so a chunk always makes real progress:
    # on a slow replay a wall-clock budget could otherwise expire having trained
    # nothing, and every later chunk would repeat that same replay forever.
    started = time.monotonic()

    def persist(step, finished=False):
        if not interval:
            return
        save_resume(resume_path, model, optimizer, scheduler, scaler,
                    dict(step=step, finished=finished, sum_loss=sum_loss.item(),
                         sum_auc=sum_auc.item(), early_stopping=vars(early_stopping).copy()), signature)
        print(f'Saved resume checkpoint: {step}/{max_steps}, finished={finished}', flush=True)

    for cnt, (subgraph, mapping_idx, candidate_news, candidate_entity, entity_mask, labels) \
            in enumerate(tqdm(islice(iterator, max_steps - start),
                              total=max_steps, initial=start,
                              desc=f"[{local_rank}] Training"), start=start + 1):
        subgraph = subgraph.to(local_rank, non_blocking=True)
        mapping_idx = mapping_idx.to(local_rank, non_blocking=True)
        candidate_news = candidate_news.to(local_rank, non_blocking=True)
        labels = labels.to(local_rank, non_blocking=True)
        candidate_entity = candidate_entity.to(local_rank, non_blocking=True)
        entity_mask = entity_mask.to(local_rank, non_blocking=True)

        with amp.autocast():
            bz_loss, y_hat = model(subgraph, mapping_idx, candidate_news, candidate_entity, entity_mask, labels)
            
        # Accumulate the gradients
        scaler.scale(bz_loss).backward()
        if cnt % cfg.accumulation_steps == 0 or cnt == max_steps:
            # Update the parameters
            scaler.step(optimizer)
            old_scaler = scaler.get_scale()
            scaler.update()
            new_scaler = scaler.get_scale()
            if new_scaler >= old_scaler:
                scheduler.step()
                ## https://discuss.pytorch.org/t/userwarning-detected-call-of-lr-scheduler-step-before-optimizer-step/164814
            optimizer.zero_grad(set_to_none=True)

        sum_loss += bz_loss.data.float()
        sum_auc += area_under_curve(labels, y_hat)
        # ---------------------------------------- Training Log
        if cnt % cfg.log_steps == 0:
            if local_rank == 0:
                wandb.log({"train_loss": sum_loss.item() / cfg.log_steps, "train_auc": sum_auc.item() / cfg.log_steps})
            print('[{}] Ed: {}, average_loss: {:.5f}, average_acc: {:.5f}'.format(
                local_rank, cnt * cfg.batch_size, sum_loss.item() / cfg.log_steps, sum_auc.item() / cfg.log_steps))
            sum_loss.zero_()
            sum_auc.zero_()
        
        if cnt == max_steps or (cnt > cfg.val_skip_epochs * math.ceil(cfg.dataset.pos_count / cfg.batch_size) and cnt % cfg.val_steps == 0):
            res = val(model, local_rank, cfg)
            model.train()

            if local_rank == 0:
                pretty_print(res)
                wandb.log(res)

            if res['auc'] is None:
                raise ValueError('Validation has no defined AUC')
            early_stop, get_better = early_stopping(res['auc'])
            if early_stop:
                print("Early Stop.")
                persist(cnt, finished=True)
                break
            elif get_better:
                print(f"Better Result!")
                if local_rank == 0:
                    save_model(cfg, model, optimizer, "best")
                    output = Path(cfg.result_dir or cfg.path.pred_dir)
                    for suffix in ('json', 'jsonl'):
                        shutil.copyfile(output / f'val-latest.{suffix}', output / f'val-best.{suffix}')
                    (output / 'best_step.txt').write_text(str(cnt) + '\n')
                    wandb.run.summary.update({"best_auc": res["auc"],"best_mrr":res['mrr'], 
                                         "best_ndcg5":res['ndcg5'], "best_ndcg10":res['ndcg10']})
        if interval and (cnt % interval == 0 or cnt == max_steps):
            persist(cnt, finished=cnt == max_steps)

        # After the save above, so the two never disagree about `finished`.
        if budget and cnt < max_steps and time.monotonic() - started >= budget:
            persist(cnt, finished=False)
            print(f'Time budget of {budget / 60:g} min reached at minibatch {cnt}/{max_steps}. '
                  f'Rerun the same command with --resume to continue.', flush=True)
            return


def val(model, local_rank, cfg):
    return evaluate(model, local_rank, cfg, 'val')


def main_worker(local_rank, cfg):
    # -----------------------------------------Environment Initial
    seed_everything(cfg.seed)
    dist.init_process_group(backend='nccl',
                            init_method='tcp://127.0.0.1:23456',
                            world_size=cfg.gpu_num,
                            rank=local_rank)

    # -----------------------------------------Dataset & Model Load
    num_training_steps = math.ceil((cfg.max_steps or (cfg.num_epochs * math.ceil(cfg.dataset.pos_count / cfg.batch_size))) / cfg.accumulation_steps)
    num_warmup_steps = int(num_training_steps * cfg.warmup_ratio + 1)
    train_dataloader = load_data(cfg, mode='train', local_rank=local_rank)
    model = load_model(cfg).to(local_rank)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.optimizer.lr)

    lr_lambda = lambda step: 1.0 if step > num_warmup_steps else step / num_warmup_steps
    scheduler = LambdaLR(optimizer, lr_lambda)
    
    # ------------------------------------------Load Checkpoint & optimizer
    if cfg.load_checkpoint or cfg.checkpoint_path:
        file_path = Path(f"{cfg.path.ckp_dir}/{cfg.model.model_name}_{cfg.dataset.dataset_name}_{cfg.load_mark}.pth")
        checkpoint = torch.load(cfg.checkpoint_path or file_path, map_location='cpu', weights_only=False)
        check_checkpoint(checkpoint, cfg)
        model.load_state_dict(checkpoint['model_state_dict'])  # After Distributed
        if not cfg.eval_only:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    if cfg.eval_only:
        if not cfg.checkpoint_path and not cfg.load_checkpoint:
            raise ValueError('Evaluation requires a selected checkpoint')
        pretty_print(evaluate(model, local_rank, cfg, cfg.eval_split))
        dist.destroy_process_group()
        return
    optimizer.zero_grad(set_to_none=True)
    scaler = amp.GradScaler()

    # ------------------------------------------Main Start
    early_stopping = EarlyStopping(cfg.early_stop_patience)

    if local_rank == 0:
        wandb.init(config=OmegaConf.to_container(cfg, resolve=True),
                   project=cfg.logger.exp_name, name=cfg.logger.run_name)
        print(model)

    # for _ in tqdm(range(1, cfg.num_epochs + 1), desc="Epoch"):
    train(model, optimizer, scaler, scheduler, train_dataloader, local_rank, cfg, early_stopping)


    if local_rank == 0:
        wandb.finish()
    dist.destroy_process_group()


@hydra.main(version_base="1.2", config_path=os.path.join(get_root(), "configs"), config_name="small")
def main(cfg: DictConfig):
    seed_everything(cfg.seed)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use exactly one visible CUDA GPU (CUDA_VISIBLE_DEVICES=0); CPU graph audit needs no GPU')
    cfg.gpu_num = 1
    if cfg.num_epochs < 1 or cfg.batch_size < 1 or cfg.accumulation_steps < 1:
        raise ValueError('epochs, batch size and accumulation steps must be positive')
    if cfg.max_steps is not None and cfg.max_steps < 1:
        raise ValueError('max_steps must be positive')
    if (getattr(cfg, 'time_budget_minutes', 0) or 0) < 0:
        raise ValueError('time_budget_minutes must not be negative')
    output = Path(cfg.result_dir or cfg.path.pred_dir)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    prepare_preprocessed_data(cfg)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        files = json.loads(manifest_path.read_text())['files_sha256']
        (Path(cfg.dataset.dataset_dir) / 'experiment-cache.json').write_text(json.dumps(files, indent=2) + '\n')
    mp.spawn(main_worker, nprocs=cfg.gpu_num, args=(cfg,))


if __name__ == "__main__":
    main()

