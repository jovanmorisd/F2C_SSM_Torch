from .baselines import GRU4Rec, SASRec  # noqa: F401
from .f2c import F2CSSM  # noqa: F401
from .fdist import FutureStateAlign  # noqa: F401
from .mamba4rec import Mamba4Rec  # noqa: F401

MODELS = ("mamba4rec", "f2c", "fdist", "sasrec", "gru4rec")


def build_model(cfg: dict, n_items: int):
    m = cfg["model"]
    if m["name"] == "sasrec":
        s = m["sasrec"]
        return SASRec(n_items, cfg["data"]["max_len"], m["d_model"], s["n_layers"], s["n_heads"], m["dropout"])
    if m["name"] == "gru4rec":
        return GRU4Rec(n_items, m["d_model"], m["gru4rec"]["hidden"], m["dropout"])
    common = dict(n_items=n_items, d_model=m["d_model"], n_layers=m["n_layers"], d_state=m["d_state"],
                  d_conv=m["d_conv"], expand=m["expand"], dropout=m["dropout"],
                  backend=m.get("backend", "auto"))
    if m["name"] == "mamba4rec":
        return Mamba4Rec(**common, label_smoothing=m.get("label_smoothing", 0.0))
    if m["name"] == "f2c":
        f = m["f2c"]
        return F2CSSM(**common, share_backward=f["share_backward"], fusion=f["fusion"],
                      kd_weight=f["kd_weight"], temperature=f["temperature"],
                      student_ce=f["student_ce"], teacher_ce=f["teacher_ce"], kd_type=f["kd_type"],
                      gate_percentile=f["gate_percentile"], teacher_future=f["teacher_future"],
                      label_smoothing=m.get("label_smoothing", 0.0))
    if m["name"] == "fdist":
        f = m["fdist"]
        return FutureStateAlign(**common, horizon=f["horizon"], align_weight=f["align_weight"],
                                decay=f["decay"])
    raise ValueError(f"Unknown model '{m['name']}'; choose from {MODELS}")
