"""Small helpers shared by train.py and evaluate.py."""
import csv
from pathlib import Path

from src.projection import PolyDec


def get_model(cfg,variant):
    """variant is 'norm' or 'd1','d2',... for PolyDec of that degree."""
    if cfg["stand_in"]:
        from src.stand_in_model import ComplexAutoencoder
    else:
        try:
            from src.model import ComplexAutoencoder
        except ImportError as err:
            raise SystemExit("src/model.py has no usable ComplexAutoencoder yet. "
                             "Merge Member 1's code, or add --stand_in to test the pipeline.") from err
    projection="norm" if variant=="norm" else "polydec"
    degree=2 if variant=="norm" else int(variant[1:])
    return ComplexAutoencoder(in_channels=cfg["channels"],hidden_channels=cfg["hidden"],
                              projection=projection,degree=degree)


def load_shared_initialization(reference,model):
    """Copy common initial weights; allow differences only in PolyDec state."""
    reference_state=reference.state_dict()
    model_state=model.state_dict()
    shared={}
    for key in reference_state:
        if key in model_state:
            if reference_state[key].shape!=model_state[key].shape:
                raise RuntimeError("Shared model state has incompatible shape: "+key)
            shared[key]=reference_state[key]
    if not shared:
        raise RuntimeError("The projection variants have no shared model state")
    projection_prefixes=[]
    for name,module in model.named_modules():
        if isinstance(module,PolyDec):
            projection_prefixes.append(name+"." if name else "")
    extra=[key for key in model_state if key not in reference_state]
    for key in extra:
        allowed=False
        for prefix in projection_prefixes:
            if key.startswith(prefix):
                allowed=True
                break
        if not allowed:
            raise RuntimeError("Unexpected variant-specific model state: "+key)
    missing=[key for key in reference_state if key not in model_state]
    if missing:
        raise RuntimeError("Projection variant is missing shared model state: "+missing[0])
    model.load_state_dict(shared,strict=False)


def write_csv(path,rows):
    if not rows:
        return
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=[]
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
