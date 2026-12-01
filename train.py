"""Train every projection variant with identical settings.

Pilot:  python train.py --epochs 1 --variants norm d2
Full:   python train.py
Test the pipeline without Member 1's model: add --stand_in
Finished variants are skipped; an interrupted variant restarts from epoch 1.
"""
import argparse
import math
import time
import traceback
from pathlib import Path

import torch

from src.dataset import get_splits
from src.metrics import complex_mse,count_params,dataset_mse
from src.projection import PolyDec
from src.utils import get_model,load_shared_initialization,write_csv

parser=argparse.ArgumentParser()
parser.add_argument("--variants",nargs="+",default=["norm","d1","d2","d3","d4"])
parser.add_argument("--seeds",nargs="+",type=int,default=[42])
parser.add_argument("--epochs",type=int,default=5)
parser.add_argument("--batch",type=int,default=16)
parser.add_argument("--lr",type=float,default=1e-3)
parser.add_argument("--hidden",type=int,default=8)
parser.add_argument("--size",type=int,default=32)
parser.add_argument("--data",default=None,help="complex .npy image; synthetic if omitted")
parser.add_argument("--stand_in",action="store_true")
parser.add_argument("--tag",default="main",help="name of this experiment, e.g. pilot")
parser.add_argument("--overwrite",action="store_true")
args=parser.parse_args()

if (args.epochs<1 or args.batch<1 or args.hidden<1 or args.size<2 or args.size%2
        or not math.isfinite(args.lr) or args.lr<=0):
    raise SystemExit("epochs,batch,hidden and learning rate must be positive; size must be even")
if not args.seeds or not args.variants:
    raise SystemExit("At least one seed and variant must be specified")
if len(set(args.variants))!=len(args.variants):
    raise SystemExit("Variants must not be repeated")
for variant in args.variants:
    if variant!="norm" and (len(variant)<2 or variant[0]!="d" or not variant[1:].isdigit()
                            or int(variant[1:])<1):
        raise SystemExit("Variants must be 'norm' or 'd' followed by a positive degree")

sub=Path("stand_in")/args.tag if args.stand_in else Path(args.tag)
ckpt_dir=Path("checkpoints")/sub
res_dir=Path("results")/sub
ckpt_dir.mkdir(parents=True,exist_ok=True)

device="cuda" if torch.cuda.is_available() else "cpu"
train_x,val_x,test_x=get_splits(args.data,size=args.size)
cfg=dict(epochs=args.epochs,batch=args.batch,lr=args.lr,hidden=args.hidden,size=args.size,
         data=args.data,channels=train_x.shape[1],stand_in=args.stand_in,
         data_seed=0,n_train=len(train_x),n_val=len(val_x),n_test=len(test_x))
model_source="stand_in" if args.stand_in else "member1"
print("device",device,"samples",len(train_x),len(val_x),len(test_x))

curves=[]
status=[]
# keep rows of runs finished earlier under this tag
for path in sorted(ckpt_dir.glob("*.pt")):
    old=torch.load(path,map_location="cpu",weights_only=True)
    if old["cfg"]!=cfg:
        raise SystemExit(str(path)+" used different settings. Use a new --tag.")
    if not args.overwrite:
        curves.extend(old["history"])
        for row in old["history"]:
            row.setdefault("model_source",model_source)
            row.setdefault("polydec_grad_norm_mean","")
            row.setdefault("polydec_grad_norm_max","")
        status.append(dict(variant=old["variant"],seed=old["seed"],status="done",
                           model_source=model_source,error=""))

for seed in args.seeds:
    for variant in args.variants:
        name=variant+"_seed"+str(seed)
        path=ckpt_dir/(name+".pt")
        if path.exists() and not args.overwrite:
            print(name,"already done, skipping")
            continue
        curves=[r for r in curves if (r["variant"],r["seed"])!=(variant,seed)]
        status=[r for r in status if (r["variant"],r["seed"])!=(variant,seed)]
        try:
            # same starting weights for every part shared with the Norm model
            torch.manual_seed(seed)
            ref=get_model(cfg,"norm")
            torch.manual_seed(seed)
            model=get_model(cfg,variant)
            load_shared_initialization(ref,model)
            model.to(device)
            opt=torch.optim.Adam(model.parameters(),lr=args.lr)
            total,proj=count_params(model)
            # same Gumbel noise stream and batch order for every variant
            torch.manual_seed(seed)
            order=torch.Generator().manual_seed(seed)
            history=[]
            best=float("inf")
            best_state=None
            best_epoch=0
            for epoch in range(1,args.epochs+1):
                model.train()
                if device=="cuda":
                    torch.cuda.synchronize()
                start=time.perf_counter()
                perm=torch.randperm(len(train_x),generator=order)
                sumy=0.0
                polydec_grad_norms=[]
                for i in range(0,len(train_x),args.batch):
                    x=train_x[perm[i:i+args.batch]].to(device)
                    loss=complex_mse(model(x),x)
                    if not torch.isfinite(loss):
                        raise RuntimeError("loss became NaN or infinite")
                    opt.zero_grad()
                    loss.backward()
                    norm_squared=0.0
                    has_polydec=False
                    for module in model.modules():
                        if isinstance(module,PolyDec):
                            has_polydec=True
                            for parameter in module.parameters():
                                if parameter.grad is not None:
                                    if not torch.isfinite(parameter.grad.abs()).all():
                                        raise RuntimeError("PolyDec gradient became NaN or infinite")
                                    norm_squared+=parameter.grad.detach().abs().square().sum().item()
                    for parameter in model.parameters():
                        if parameter.grad is not None and not torch.isfinite(parameter.grad.abs()).all():
                            raise RuntimeError("model gradient became NaN or infinite")
                    if has_polydec:
                        polydec_grad_norms.append(math.sqrt(norm_squared))
                    opt.step()
                    sumy+=loss.item()*len(x)
                if device=="cuda":
                    torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                train_mse=sumy/len(train_x)
                val_mse=dataset_mse(model,val_x,batch=args.batch)
                if not math.isfinite(train_mse) or not math.isfinite(val_mse):
                    raise RuntimeError("training or validation MSE became NaN or infinite")
                history.append(dict(variant=variant,seed=seed,epoch=epoch,train_mse=train_mse,
                                    val_mse=val_mse,seconds=seconds,
                                    model_source=model_source,
                                    polydec_grad_norm_mean=(sum(polydec_grad_norms)/len(polydec_grad_norms)
                                                           if polydec_grad_norms else ""),
                                    polydec_grad_norm_max=(max(polydec_grad_norms)
                                                           if polydec_grad_norms else "")))
                write_csv(res_dir/"training_curves.csv",curves+history)
                print(name,"epoch",epoch,"train",round(train_mse,6),"val",round(val_mse,6),
                      "time",round(seconds,2))
                if val_mse<best:
                    best=val_mse
                    best_epoch=epoch
                    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if best_state is None:
                raise RuntimeError("no finite validation MSE")
            temporary=path.with_suffix(".tmp")
            torch.save(dict(cfg=cfg,variant=variant,seed=seed,state=best_state,history=history,
                            best_epoch=best_epoch,total_params=total,proj_params=proj,
                            model_source=model_source,device=device),temporary)
            temporary.replace(path)
            curves.extend(history)
            status.append(dict(variant=variant,seed=seed,status="done",
                               model_source=model_source,error=""))
        except Exception as err:
            traceback.print_exc()
            status.append(dict(variant=variant,seed=seed,status="failed",
                               model_source=model_source,error=str(err)))
        write_csv(res_dir/"status.csv",status)

write_csv(res_dir/"training_curves.csv",curves)
write_csv(res_dir/"status.csv",status)
bad=[r for r in status if r["status"]!="done"]
print("finished.",len(status)-len(bad),"done,",len(bad),"failed")
if bad:
    raise SystemExit(1)
