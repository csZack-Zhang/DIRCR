import argparse
import os
import random
import time
import warnings
import copy
import numpy as np
from typing import Optional

import re
from collections import defaultdict, Counter
from torch.utils.data import DataLoader, Subset

import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torchvision.transforms as transforms

from utils import AverageMeter, ProgressMeter, ToTensor, accuracy, normalize_image, parse_gpus
from data import RAVEN
from report_acc_regime import init_acc_regime_raven, update_acc_regime_raven
from loss import BinaryCrossEntropy
from checkpoint import save_checkpoint, load_checkpoint
from thop import profile
from networks import create_net
from networks.pcl import pcl


RAVEN_DATASETS = ('RAVEN', 'I-RAVEN', 'RAVEN-FAIR')
RAVEN_STRUCTURE_NAME2ID = {
    "center_single": 0,
    "in_center_single_out_center_single": 1,
    "up_center_single_down_center_single": 2,
    "left_center_single_right_center_single": 3,
    "distribute_four": 4,
    "distribute_nine": 5,
    "in_distribute_four_out_center_single": 6,
}
RAVEN_STRUCTURE_ID2NAME = {v: k for k, v in RAVEN_STRUCTURE_NAME2ID.items()}


def _infer_structure_id_from_sample(sample):

    if len(sample) >= 5 and sample[4] is not None:
        df = str(sample[4])
    else:
        return "_unknown_", "_unknown_"

    parts = df.replace("\\", "/").split("/")
    struct_name = parts[-2].lower() if len(parts) >= 2 else "_unknown_"
    struct_name = struct_name.replace("-", "_").replace("×", "x")

    sid_int = RAVEN_STRUCTURE_NAME2ID.get(struct_name, None)
    sid_key = sid_int if sid_int is not None else struct_name
    return sid_key, struct_name


def stratified_indices_by_structure(dataset, frac: float, seed: Optional[int] = None):

    tmp_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    buckets = defaultdict(list)

    idx_counter = 0
    for batch in tmp_loader:
        sample = []
        for x in batch:
            if hasattr(x, '__len__') and len(x) == 1:
                sample.append(x[0])
            else:
                sample.append(x)
        sid_key, _ = _infer_structure_id_from_sample(tuple(sample))
        buckets[sid_key].append(idx_counter)
        idx_counter += 1

    g = torch.Generator()
    if seed is not None:
        g.manual_seed(int(seed))

    main_idx, aux_idx = [], []
    for _, idx_list in buckets.items():
        if not idx_list:
            continue
        order = torch.randperm(len(idx_list), generator=g).tolist()
        cut = max(1, int(round(len(idx_list) * frac))) if len(idx_list) > 0 else 0
        main_idx.extend([idx_list[i] for i in order[:cut]])
        aux_idx.extend([idx_list[i] for i in order[cut:]])

    if len(main_idx) > 0:
        main_idx = torch.tensor(main_idx)
        main_idx = main_idx[torch.randperm(len(main_idx), generator=g)].tolist()
    if len(aux_idx) > 0:
        aux_idx = torch.tensor(aux_idx)
        aux_idx = aux_idx[torch.randperm(len(aux_idx), generator=g)].tolist()

    return main_idx, aux_idx
# ==================================================================


parser = argparse.ArgumentParser(description='PredRNet: Neural Prediction Errors for Abstract Visual Reasoning')

# dataset settings
parser.add_argument('--dataset-dir', default='datasets/', help='path to dataset')
parser.add_argument('--dataset-name', choices=RAVEN_DATASETS, default='RAVEN-FAIR', help='dataset name')
parser.add_argument('-b', '--batch-size', default=128, type=int, metavar='N')
parser.add_argument('--image-size', default=80, type=int)
parser.add_argument('-j', '--workers', default=16, type=int, metavar='N')

# network settings
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet18')
parser.add_argument('--num-extra-stages', default=0, type=int)
parser.add_argument('--classifier-hidreduce', default=4, type=int)
parser.add_argument('--block-drop', default=0.0, type=float)
parser.add_argument('--classifier-drop', default=0.0, type=float)
parser.add_argument('--num-filters', default=32, type=int)
parser.add_argument('--in-channels', default=1, type=int)

# training settings
parser.add_argument('--epochs', default=300, type=int, metavar='N')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N')
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float, dest='lr')
parser.add_argument('--wd', '--weight-decay', default=1e-5, type=float, dest='weight_decay')
parser.add_argument('--resume', default='', type=str, metavar='PATH')

# others settings
parser.add_argument("--ckpt", default="./ckpts/")
parser.add_argument('--seed', default=None, type=int)
parser.add_argument('--gpu', default="0")
parser.add_argument('-p', '--print-freq', default=50, type=int, metavar='N')
parser.add_argument("--fp16", action='store_true')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true')
parser.add_argument('--show-detail', action='store_true')
parser.add_argument('--subset', default='None', type=str)

# PCL
parser.add_argument('--use-pcl', action='store_true', help='Enable pseudo-label contrastive learning')
parser.add_argument('--pcl-dim', type=int, default=128)
parser.add_argument('--pcl-tau', type=float, default=0.2)
parser.add_argument('--pcl-weight', type=float, default=0.1)
parser.add_argument('--pcl-conf-th', type=float, default=0.60)

# split
parser.add_argument('--train-frac', type=float, default=1.0, help='Fraction used for MAIN (supervised+PCL). Rest goes to AUX (PCL-only).')
parser.add_argument('--pcl-aux-weight', type=float, default=None, help='AUX PCL loss weight; defaults to --pcl-weight if None')


# seed workers
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataset(args, data_split='train', transform=None, subset=None, override_dir=None):
    if args.dataset_name not in RAVEN_DATASETS:
        raise ValueError("not supported dataset_name = {}".format(args.dataset_name))
    return RAVEN(override_dir or args.dataset_dir, data_split=data_split,
                 image_size=args.image_size, transform=transform, subset=subset)


def get_data_loader(args, data_split='train', transform=None, subset=None):
    dataset = get_dataset(args, data_split=data_split, transform=transform, subset=subset)

    g = torch.Generator()
    if args.seed is not None:
        g.manual_seed(args.seed)

    data_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=(data_split == "train"),
        num_workers=args.workers, pin_memory=True, sampler=None,
        generator=g, worker_init_fn=seed_worker,
    )
    return data_loader


best_acc1 = 0

def main():
    args = parser.parse_args()

    args.dataset_dir = os.path.join(args.dataset_dir, args.dataset_name)

    args.ckpt += args.dataset_name
    args.ckpt += "-" + args.arch
    args.ckpt += "-prb" + str(args.num_extra_stages)

    if args.block_drop > 0.0 or args.classifier_drop > 0.0:
        args.ckpt += "-b" + str(args.block_drop) + "c" + str(args.classifier_drop)

    args.ckpt += "-imsz" + str(args.image_size)
    args.ckpt += "-wd" + str(args.weight_decay)
    args.ckpt += "-ep" + str(args.epochs)
    args.gpu = parse_gpus(args.gpu)
    if args.gpu is not None:
        args.device = torch.device("cuda:{}".format(args.gpu[0]))
    else:
        args.device = torch.device("cpu")

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')
        args.ckpt += '-seed' + str(args.seed)
    else:
        cudnn.deterministic = False
        cudnn.benchmark = True

    if not os.path.isdir(args.ckpt):
        os.makedirs(args.ckpt)

    main_worker(args)


def main_worker(args):
    global best_acc1

    # create model
    model = create_net(args)

    log_path = os.path.join(args.ckpt, "log.txt")
    if os.path.exists(log_path):
        log_file = open(log_path, mode="a")
    else:
        log_file = open(log_path, mode="w")
    for key, value in vars(args).items():
        log_file.write('{0}: {1}\n'.format(key, value))
    args.log_file = log_file

    # profile
    model_flops = copy.deepcopy(model)
    x = torch.randn(1, 16, args.image_size, args.image_size)
    flops, params = profile(model_flops, inputs=(x,))
    print("model [%s] - params: %.6fM" % (args.arch, params / 1e6))
    print("model [%s] - FLOPs: %.6fG" % (args.arch, flops / 1e9))
    args.log_file.write("--------------------------------------------------\n")
    args.log_file.write("Network - " + args.arch + "\n")
    args.log_file.write("Params - %.6fM" % (params / 1e6) + "\n")
    args.log_file.write("FLOPs - %.6fG" % (flops / 1e9) + "\n")

    if args.evaluate == False:
        print(model)

    if not torch.cuda.is_available():
        print('using CPU, this will be slow')
    else:
        torch.cuda.set_device(args.device)
        model = model.to(args.gpu[0])
        model = torch.nn.DataParallel(model, args.gpu)

    # loss & optim
    criterion = BinaryCrossEntropy().cuda(args.gpu)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # PCL
    pcl_loss_fn = None
    if getattr(args, 'use_pcl', False):
        pcl_loss_fn = pcl(
            proj_dim=getattr(args, 'pcl_dim', 128),
            tau=getattr(args, 'pcl_tau', 0.2),
            conf_th=getattr(args, 'pcl_conf_th', 0.60),
        ).to(args.device)
        args.pcl_loss_fn = pcl_loss_fn

    if args.resume:
        model, optimizer, best_acc1, start_epoch = load_checkpoint(args, model, optimizer)
        args.start_epoch = start_epoch

    # transforms
    tr_transform = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5), ToTensor()])
    ts_transform = transforms.Compose([ToTensor()])

    full_train_dataset = get_dataset(args, data_split='train', transform=tr_transform, subset=args.subset)

    frac = float(getattr(args, 'train_fr ac', getattr(args, 'train_frac', 1.0))) 
    frac = max(0.0, min(1.0, frac))
    seed_for_split = args.seed

    main_idx, aux_idx = stratified_indices_by_structure(full_train_dataset, frac=frac, seed=seed_for_split)

    main_tr_dataset = Subset(full_train_dataset, main_idx) if len(main_idx) > 0 else None
    aux_tr_dataset  = Subset(full_train_dataset, aux_idx)  if len(aux_idx)  > 0 else None

    # loaders
    if main_tr_dataset is not None:
        tr_loader = DataLoader(
            main_tr_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, worker_init_fn=seed_worker
        )
    else:
        tr_loader = None

    aux_tr_loader = None
    if aux_tr_dataset is not None:
        aux_tr_loader = DataLoader(
            aux_tr_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, worker_init_fn=seed_worker
        )

    vl_loader = get_data_loader(args, data_split='val', transform=ts_transform, subset=args.subset)
    ts_loader = get_data_loader(args, data_split='test', transform=ts_transform, subset=args.subset)



    args.log_file.write(f"Number of training samples (MAIN, frac={frac:.2f}): {len(main_tr_dataset) if main_tr_dataset else 0}\n")
    args.log_file.write(f"Number of AUX training samples (PCL-only): {len(aux_tr_dataset) if aux_tr_dataset else 0}\n")
    if tr_loader is not None:
        args.log_file.write("Number of training samples: %d\n" % len(tr_loader.dataset))
    else:
        args.log_file.write("Number of training samples: 0\n")
    args.log_file.write("Number of validation samples: %d\n" % len(vl_loader.dataset))
    args.log_file.write("Number of testing samples: %d\n" % len(ts_loader.dataset))
    args.log_file.write("--------------------------------------------------\n")
    args.log_file.close()

    if args.evaluate:
        acc = validate(ts_loader, model, criterion, args, valid_set="Test")
        return

    if args.fp16:
        args.scaler = torch.cuda.amp.GradScaler()

    cont_epoch = 0
    best_epoch = 0
    test_acc2  = 0

    def print_structure_distribution(dataset, title):
        if dataset is None or (hasattr(dataset, '__len__') and len(dataset) == 0):
            print(f"\n{title}: total 0 samples")
            return
        tmp_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        counter = Counter()
        for batch in tmp_loader:
            sample = [x[0] if hasattr(x, '__len__') and len(x) == 1 else x for x in batch]
            sid_key, _ = _infer_structure_id_from_sample(tuple(sample))
            counter[sid_key] += 1
        total = sum(counter.values())
        print(f"{title}: total {total} samples")
        for key, count in sorted(counter.items(), key=lambda x: str(x[0])):
            name = RAVEN_STRUCTURE_ID2NAME.get(key, str(key)) if isinstance(key, int) else str(key)
            pct = 100.0 * count / max(1, total)
            print(f"  - {name} ({key}): {count} ({pct:.2f}%)")

    print("\n===== Split summary (once before training) =====")
    print_structure_distribution(main_tr_dataset, f"MAIN subset (frac={frac:.2f})")
    if aux_tr_dataset is not None and len(aux_tr_dataset) > 0:
        print_structure_distribution(aux_tr_dataset, "AUX subset (PCL-only)")
    else:
        print("\nAUX subset (PCL-only): total 0 samples (train-frac=1.00 → no AUX)")

    for epoch in range(args.start_epoch, args.epochs):

        # train for one epoch
        args.log_file = open(log_path, mode="a")
        train(tr_loader, model, criterion, optimizer, epoch, args, aux_tr_loader=aux_tr_loader)

        # evaluate on validation set
        acc1 = validate(vl_loader, model, criterion, args, valid_set="Valid")

        # remember best acc and save checkpoint
        is_best = acc1 > best_acc1
        best_acc1 = max(acc1, best_acc1)
        if is_best:
            acc2 = validate(ts_loader, model, criterion, args, valid_set="Test")

        save_checkpoint({
            "epoch": epoch + 1,
            "arch": args.arch,
            "state_dict": model.state_dict(),
            "best_acc": best_acc1,
            "optimizer": optimizer.state_dict(),
        }, is_best, epoch, save_path=args.ckpt)

        if is_best:
            cont_epoch = 0
            best_epoch = epoch
            test_acc2 = acc2
        else:
            cont_epoch += 1

        epoch_msg = ("----------- Best Acc at [{}]: Valid {:.3f} Test {:.3f} Continuous Epoch {} -----------".format(
            best_epoch, best_acc1, test_acc2, cont_epoch)
        )
        print(epoch_msg)
        args.log_file.write(epoch_msg + "\n")
        args.log_file.close()


def train(data_loader, model, criterion, optimizer, epoch, args, aux_tr_loader=None):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc', ':6.2f')
    progress = ProgressMeter(len(data_loader), [batch_time, data_time, losses, top1], prefix="Epoch: [{}]".format(epoch))

    aux_iter = iter(aux_tr_loader) if aux_tr_loader is not None else None
    pcl_aux_weight = getattr(args, 'pcl_aux_weight', None)
    if pcl_aux_weight is None:
        pcl_aux_weight = getattr(args, 'pcl_weight', 0.0)

    param_groups = optimizer.param_groups[0]
    curr_lr = param_groups["lr"]

    model.train()
    end = time.time()

    for i, (images, target, meta_target, structure_encoded, data_file) in enumerate(data_loader):
        data_time.update(time.time() - end)
        optimizer.zero_grad()

        if args.gpu is not None:
            images = images.to(args.device, non_blocking=True)
        if torch.cuda.is_available():
            target = target.to(args.device, non_blocking=True)

        images = normalize_image(images)

        use_pcl = bool(getattr(args, 'use_pcl', False)) and (getattr(args, 'pcl_loss_fn', None) is not None)
        pcl_loss_fn = getattr(args, 'pcl_loss_fn', None)

        if args.fp16:
            with torch.cuda.amp.autocast():
                if use_pcl:
                    output, groups = model(images, return_groups=True)
                    pcl_loss = pcl_loss_fn(output, groups)
                else:
                    output = model(images)
                    pcl_loss = 0.0

                cls_loss = criterion(output, target)
                loss = cls_loss + (getattr(args, 'pcl_weight', 0.0) * pcl_loss if use_pcl else 0.0)

                if use_pcl and aux_iter is not None:
                    try:
                        images_aux, _, _, _, _ = next(aux_iter)
                    except StopIteration:
                        aux_iter = iter(aux_tr_loader)
                        images_aux, _, _, _, _ = next(aux_iter)

                    images_aux = images_aux.to(args.device, non_blocking=True)
                    images_aux = normalize_image(images_aux)

                    output_aux, groups_aux = model(images_aux, return_groups=True)
                    pcl_loss_aux = pcl_loss_fn(output_aux, groups_aux)
                    loss = loss + (pcl_aux_weight * pcl_loss_aux)

            args.scaler.scale(loss).backward()
            args.scaler.step(optimizer)
            args.scaler.update()
        else:
            if use_pcl:
                output, groups = model(images, return_groups=True)
                pcl_loss = pcl_loss_fn(output, groups)
            else:
                output = model(images)
                pcl_loss = 0.0

            cls_loss = criterion(output, target)
            loss = cls_loss + (getattr(args, 'pcl_weight', 0.0) * pcl_loss if use_pcl else 0.0)

            if use_pcl and aux_iter is not None:
                try:
                    images_aux, _, _, _, _ = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_tr_loader)
                    images_aux, _, _, _, _ = next(aux_iter)

                images_aux = images_aux.to(args.device, non_blocking=True)
                images_aux = normalize_image(images_aux)

                output_aux, groups_aux = model(images_aux, return_groups=True)
                pcl_loss_aux = pcl_loss_fn(output_aux, groups_aux)
                loss = loss + (pcl_aux_weight * pcl_loss_aux)

            loss.backward()
            optimizer.step()

        acc1 = accuracy(output, target)
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0][0], images.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0 or i == len(data_loader) - 1:
            epoch_msg = progress.get_message(i + 1)
            epoch_msg += ("\tLr  {:.4f}".format(curr_lr))
            print(epoch_msg)
            args.log_file.write(epoch_msg + "\n")


def validate(data_loader, model, criterion, args, valid_set='Valid'):
    acc_regime = init_acc_regime_raven()

    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc', ':6.2f')
    progress = ProgressMeter(len(data_loader), [batch_time, losses, top1], prefix=valid_set + ': ')

    model.eval()
    with torch.no_grad():
        end = time.time()
        for i, (images, target, _, _, data_file) in enumerate(data_loader):
            if args.gpu is not None:
                images = images.to(args.device, non_blocking=True)
            if torch.cuda.is_available():
                target = target.to(args.device, non_blocking=True)

            images = normalize_image(images)

            output = model(images)
            loss = criterion(output, target)
            losses.update(loss.item(), images.size(0))

            acc1 = accuracy(output, target)
            top1.update(acc1[0][0], images.size(0))

            update_acc_regime_raven(acc_regime, output, target, data_file)

            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0 or i == len(data_loader) - 1:
                epoch_msg = progress.get_message(i + 1)
                print(epoch_msg)

        structure_acc = {
            key: correct / total * 100
            for key, (correct, total) in acc_regime.items() if total
        }
        if not structure_acc:
            raise ValueError("No RAVEN samples found for evaluation")
        mean_acc = sum(structure_acc.values()) / len(structure_acc)

        epoch_msg = '----------- {valid_set} Acc {mean_acc:.3f} -----------'.format(valid_set=valid_set, mean_acc=mean_acc)
        print(epoch_msg)
        if args.evaluate == False:
            args.log_file.write(epoch_msg + "\n")

    if args.show_detail:
        for key, val in structure_acc.items():
            print("configuration [{}] Acc {:.3f}".format(key, val))

    return mean_acc


if __name__ == '__main__':
    main()
