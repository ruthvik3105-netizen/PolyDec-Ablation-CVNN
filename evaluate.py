"""Evaluate saved checkpoints on the test split and make tables and plots.

python evaluate.py              (add --stand_in or --tag to match train.py)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.coefficient_analysis import capture_polydec_logits,coefficient_rows,order_contributions
from analysis.order_importance import evaluate_order_importance
from src.dataset import get_splits
from src.metrics import add_noise,dataset_mse,shift_error
from src.projection import PolyDec
from src.utils import get_model,write_csv


def collect_phase_selections(model,inputs,batch,device):
    """Return one deterministic phase index per image for the stand-in model."""
    selector=getattr(model,"selector",None)
    if selector is None or not hasattr(selector,"last_selection"):
        raise RuntimeError("Stand-in model does not expose phase selections")
    answer=[]
    for i in range(0,len(inputs),batch):
        x=inputs[i:i+batch].to(device)
        model(x)
        answer.extend(selector.last_selection.argmax(dim=-1).cpu().tolist())
    return answer


parser=argparse.ArgumentParser()
parser.add_argument("--stand_in",action="store_true")
parser.add_argument("--tag",default="main")
parser.add_argument("--validation_only",action="store_true")
args=parser.parse_args()

sub=Path("stand_in")/args.tag if args.stand_in else Path(args.tag)
ckpt_dir=Path("checkpoints")/sub
res_dir=Path("results")/sub
plot_dir=res_dir/"plots"
paths=sorted(ckpt_dir.glob("*.pt"))
if not paths:
    raise SystemExit("No checkpoints in "+str(ckpt_dir)+". Run train.py first.")
plot_dir.mkdir(parents=True,exist_ok=True)

device="cuda" if torch.cuda.is_available() else "cpu"
SNRS=[None,30,20,10,0]
clean,noise,coef,contrib,importance,curves=[],[],[],[],[],[]
selection_mse,phase_frequency,selection_disagreement=[],[],[]
selections={}
recon={}
cfg0=None

for path in paths:
    ck=torch.load(path,map_location="cpu",weights_only=True)
    cfg,variant,seed=ck["cfg"],ck["variant"],ck["seed"]
    model_source="stand_in" if cfg.get("stand_in",False) else "member1"
    if bool(cfg.get("stand_in",False))!=args.stand_in:
        raise SystemExit("Checkpoint model source does not match --stand_in; use the matching output folder and flag.")
    if ck.get("model_source",model_source)!=model_source:
        raise SystemExit("Checkpoint model_source metadata is inconsistent")
    if cfg0 is None:
        cfg0=cfg
        splits=get_splits(cfg["data"],size=cfg["size"],n_train=cfg["n_train"],
                          n_val=cfg["n_val"],n_test=cfg["n_test"],
                          seed=cfg.get("data_seed",0))
        val_x,test_x=splits[1],splits[2]
        eval_x=val_x if args.validation_only else test_x
    if cfg!=cfg0:
        raise SystemExit("Checkpoints in this folder used different settings")
    model=get_model(cfg,variant)
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    tag=dict(variant=variant,seed=seed,model_source=model_source)
    curves.extend(ck["history"])

    mse=dataset_mse(model,eval_x,batch=cfg["batch"])
    if not args.validation_only:
        with capture_polydec_logits(model) as captured:
            dataset_mse(model,test_x,batch=cfg["batch"])
        for name,module in model.named_modules():
            if isinstance(module,PolyDec) and captured.get(name):
                logits=torch.cat(captured[name],dim=0)
                for row in coefficient_rows(module):
                    coef.append(dict(tag,module=name,**row))
                for row in order_contributions(module,logits):
                    contrib.append(dict(tag,module=name,**row))

    mean_err,max_err=shift_error(model,eval_x,batch=cfg["batch"])
    # first epoch includes warm-up, so leave it out of timing when possible
    times=[r["seconds"] for r in ck["history"]]
    times=times[1:] if len(times)>1 else times
    metric_name="validation_mse" if args.validation_only else "test_mse"
    clean.append(dict(tag,**{metric_name:mse},shift_error_mean=mean_err,
                      shift_error_max=max_err,total_params=ck["total_params"],
                      projection_params=ck["proj_params"],
                      seconds_per_epoch=sum(times)/len(times),best_epoch=ck["best_epoch"],
                      device=ck["device"],split="validation" if args.validation_only else "test"))

    if args.stand_in:
        selector=model.selector
        phase_indices=collect_phase_selections(model,val_x,cfg["batch"],device)
        phase_counts=[phase_indices.count(k) for k in range(4)]
        for k in range(4):
            phase_frequency.append(dict(tag,phase=k,count=phase_counts[k],
                                        fraction=phase_counts[k]/len(phase_indices),
                                        split="validation"))
        for mode in ["learned","random","fixed"]:
            selector.selection_mode=mode
            if mode=="random":
                torch.manual_seed(10000+seed)
            mode_mse=dataset_mse(model,val_x,batch=cfg["batch"])
            selection_mse.append(dict(tag,selection=mode,mse=mode_mse,
                                      split="validation"))
        selector.selection_mode="learned"
        selections[(variant,seed)]=phase_indices

    if not args.validation_only:
        for snr in SNRS:
            # identical noise for every model; target is always the clean image
            noisy=test_x if snr is None else add_noise(test_x,snr,seed=1000+snr)
            val=dataset_mse(model,noisy,test_x,batch=cfg["batch"])
            noise.append(dict(tag,snr_db="clean" if snr is None else snr,mse=val,
                              split="test"))

    def test_mse(m):
        return dataset_mse(m,test_x,batch=cfg["batch"])

    if not args.validation_only:
        for row in evaluate_order_importance(model,test_mse):
            importance.append(dict(tag,**row))

    if not args.validation_only and variant not in recon:
        with torch.no_grad():
            recon[variant]=model(test_x[:1].to(device)).cpu()[0,0]
    print(variant,"seed",seed,metric_name,round(mse,6),"shift error",max_err)

order=[r["variant"] for r in clean]
variants=(["norm"] if "norm" in order else [])
variants+=["d"+str(d) for d in sorted(set(int(v[1:]) for v in order if v!="norm"))]

if args.stand_in:
    for seed in sorted(set(key[1] for key in selections)):
        names=[v for v in variants if (v,seed) in selections]
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                a=selections[(names[i],seed)]
                b=selections[(names[j],seed)]
                different=0
                for k in range(len(a)):
                    if a[k]!=b[k]:
                        different+=1
                selection_disagreement.append(dict(
                    seed=seed,variant_a=names[i],variant_b=names[j],n_images=len(a),
                    different_count=different,difference_rate=different/len(a),
                    model_source="stand_in",split="validation"))

summary=[]
for v in variants:
    rows=[r for r in clean if r["variant"]==v]
    ans=dict(variant=v,seeds=len(rows),model_source=rows[0]["model_source"])
    metric_name="validation_mse" if args.validation_only else "test_mse"
    for key in [metric_name,"shift_error_mean","seconds_per_epoch"]:
        arr=np.array([r[key] for r in rows])
        ans[key+"_mean"]=arr.mean()
        ans[key+"_std"]=arr.std(ddof=1) if len(arr)>1 else ""
    ans["shift_error_max"]=max(r["shift_error_max"] for r in rows)
    ans["total_params"]=rows[0]["total_params"]
    ans["projection_params"]=rows[0]["projection_params"]
    # difference from Norm, paired by seed (negative means better than Norm)
    base={r["seed"]:r[metric_name] for r in clean if r["variant"]=="norm"}
    arr=np.array([r[metric_name]-base[r["seed"]] for r in rows if r["seed"] in base])
    ans["mse_minus_norm_mean"]=arr.mean() if len(arr) else ""
    ans["mse_minus_norm_std"]=arr.std(ddof=1) if len(arr)>1 else ""
    summary.append(ans)

if args.validation_only:
    write_csv(res_dir/"validation_metrics.csv",clean)
    write_csv(res_dir/"validation_summary.csv",summary)
else:
    write_csv(res_dir/"clean_metrics.csv",clean)
    write_csv(res_dir/"summary.csv",summary)
    write_csv(res_dir/"noise_metrics.csv",noise)
    write_csv(res_dir/"coefficients.csv",coef)
    write_csv(res_dir/"order_contributions.csv",contrib)
    write_csv(res_dir/"order_importance.csv",importance)
write_csv(res_dir/"training_curves.csv",curves)
write_csv(res_dir/"selection_mse.csv",selection_mse)
write_csv(res_dir/"phase_frequency.csv",phase_frequency)
write_csv(res_dir/"selection_disagreement.csv",selection_disagreement)

note=" (STAND-IN MODEL ONLY)" if args.stand_in else ""

def save(name):
    plt.tight_layout()
    plt.savefig(plot_dir/name,dpi=150)
    plt.close()

# convergence curves, averaged over seeds
plt.figure(figsize=(7,4))
for v in variants:
    epochs=sorted(set(r["epoch"] for r in curves if r["variant"]==v))
    arr=[np.mean([r["val_mse"] for r in curves if r["variant"]==v and r["epoch"]==e]) for e in epochs]
    plt.plot(epochs,arr,marker="o",label=v)
plt.xlabel("epoch")
plt.ylabel("validation MSE")
plt.yscale("log")
plt.title("Convergence"+note)
plt.legend()
save("convergence.png")

if args.validation_only:
    print("validation diagnostics saved in",res_dir)
    raise SystemExit(0)

for key,label,name in [("test_mse","test MSE","mse_by_variant.png"),
                       ("seconds_per_epoch","seconds per epoch","time_by_variant.png")]:
    plt.figure(figsize=(6,4))
    vals=[r[key+"_mean"] for r in summary]
    errs=[r[key+"_std"] or 0 for r in summary]
    plt.bar(variants,vals,yerr=errs,capsize=4)
    plt.ylabel(label)
    plt.title(label+note)
    save(name)

plt.figure(figsize=(7,4))
levels=["clean" if s is None else s for s in SNRS]
for v in variants:
    arr=[np.mean([r["mse"] for r in noise if r["variant"]==v and r["snr_db"]==s]) for s in levels]
    plt.plot([str(s) for s in levels],arr,marker="o",label=v)
plt.xlabel("input SNR (dB)")
plt.ylabel("MSE against clean image")
plt.yscale("log")
plt.title("Noise robustness"+note)
plt.legend()
save("noise_robustness.png")

if importance:
    plt.figure(figsize=(7,4))
    polys=[v for v in variants if v!="norm"]
    maxy=max(int(v[1:]) for v in polys)
    width=0.8/len(polys)
    for k in range(len(polys)):
        v=polys[k]
        orders=list(range(1,int(v[1:])+1))
        arr=[np.mean([r["delta_mse"] for r in importance if r["variant"]==v and
                      r["intervention"]=="remove_order" and r["removed_orders"]==str(m)]) for m in orders]
        plt.bar([m-0.4+width*(k+0.5) for m in orders],arr,width=width,label=v)
    plt.xticks(range(1,maxy+1))
    plt.axhline(0,color="black",linewidth=0.8)
    plt.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    plt.xlabel("removed polynomial order")
    plt.ylabel("change in test MSE")
    plt.title("Order importance"+note)
    plt.legend()
    save("order_importance.png")

# magnitude and phase of one test image and its reconstructions
imgs=[("original",test_x[0,0])]+[(v,recon[v]) for v in variants]
fig,axes=plt.subplots(2,len(imgs),figsize=(2.2*len(imgs),4.6),squeeze=False)
top=test_x[0,0].abs().max().item()
for j in range(len(imgs)):
    name,img=imgs[j]
    axes[0][j].imshow(img.abs().numpy(),vmin=0,vmax=top,cmap="gray")
    axes[0][j].set_title(name)
    axes[1][j].imshow(img.angle().numpy(),vmin=-np.pi,vmax=np.pi,cmap="twilight")
    axes[0][j].axis("off")
    axes[1][j].axis("off")
fig.suptitle("Magnitude (top) and phase (bottom)"+note)
save("reconstructions.png")
print("results saved in",res_dir)
