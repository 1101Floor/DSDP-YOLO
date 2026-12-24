"""Single-device training with auditable validation-only selection and epoch restart."""

import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .common import (
    MODELS,
    NAMES,
    PLAN,
    PROTOCOL,
    SPEC,
    __version__,
    canonical,
    code_id,
    csv_out,
    digest,
    fresh,
    read,
    versions,
    write,
)
from .data import fingerprint, rows_for
from .dataset import loader, move_batch
from .evaluation import evaluate
from .model import Objective, build, model_info, select_device, set_seed

P = PROTOCOL["train"]
MAX_AMP_BACKOFFS = 12


def state_dict(net):
    return {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}


def save_tensorfile(path, state, meta):
    tmp = path.with_suffix(".tmp")
    save_file(state, str(tmp), metadata={"dsdp": canonical(meta)})
    os.replace(tmp, path)


def metadata(path):
    import json

    with safe_open(str(path), framework="pt", device="cpu") as f:
        m = json.loads(f.metadata()["dsdp"])
    if m["protocol"] != SPEC or m["labels"] != NAMES or m["version"] != __version__:
        raise ValueError("Weights are from a different protocol or class order")
    return m


def load_model(path, device):
    path = Path(path)
    meta = metadata(path)
    if meta["kind"] != "selected":
        raise ValueError("Use a selected validation checkpoint")
    net = build(meta["model"], meta["seed"])
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return net.to(device).eval(), meta


def optimizer_for(net):
    regular, bias_norm = [], []
    for name, tensor in net.named_parameters():
        if not tensor.requires_grad:
            continue
        (regular if tensor.ndim >= 2 and not name.endswith(".bias") else bias_norm).append(tensor)
    return torch.optim.SGD(
        [
            {"params": regular, "weight_decay": P["weight_decay"]},
            {"params": bias_norm, "weight_decay": 0.0},
        ],
        lr=P["lr0"],
        momentum=P["momentum"],
        nesterov=P["nesterov"],
    )


def schedule(opt, epoch, iteration, nb, epochs):
    ramp = min(1.0, (epoch * nb + iteration + 1) / (P["warmup_epochs"] * nb))
    ratio = epoch / max(1, epochs - 1)
    lr = P["lr0"] * ((1 - ratio) + ratio * P["lrf"]) * ramp
    for group in opt.param_groups:
        group["lr"] = lr
        group["momentum"] = P["warmup_momentum"] + ramp * (P["momentum"] - P["warmup_momentum"])
    return lr


def save_history(folder, history):
    # Tensor metadata uses canonical JSON. Keep the CSV identical across a restart.
    fields = ["epoch", *sorted(k for k in history[0] if k != "epoch")]
    csv_out(folder / "history.csv", history, fields)


def save_last(folder, net, obj, opt, scaler, head, history, best):
    state = state_dict(net)
    for k, v in net.named_parameters():
        buf = opt.state.get(v, {}).get("momentum_buffer")
        if buf is not None:
            state["momentum." + k] = buf.detach().cpu().contiguous()
    if obj.wise is not None:
        state["wise.running"] = obj.wise.running.detach().cpu()
    save_tensorfile(
        folder / "last.safetensors",
        state,
        dict(head, kind="restart", history=history, best=best, scaler=scaler.state_dict()),
    )
    commit_best(folder, best)


def commit_best(folder, best):
    """The atomic last-file update commits an epoch. Recover a pending promotion after power loss."""
    selected = folder / "best.safetensors"
    candidate = folder / "candidate.safetensors"
    if candidate.is_file() and digest(candidate) == best["sha256"]:
        os.replace(candidate, selected)
    elif not selected.is_file() or digest(selected) != best["sha256"]:
        raise ValueError("Neither best nor staged checkpoint matches the completed epoch")


def restore(folder, model, obj, opt, scaler, head):
    path = folder / "last.safetensors"
    m = metadata(path)
    if m["kind"] != "restart" or any(m[k] != v for k, v in head.items()):
        raise ValueError("Restart settings or runtime changed. Start another run.")
    commit_best(folder, m["best"])
    state = load_file(str(path), device="cpu")
    for k, v in model.named_parameters():
        buf = state.pop("momentum." + k, None)
        if buf is not None:
            opt.state[v]["momentum_buffer"] = buf.to(v.device)
    if obj.wise is not None:
        obj.wise.running.copy_(state.pop("wise.running"))
    model.load_state_dict(state, strict=True)
    scaler.load_state_dict(m["scaler"])
    save_history(folder, m["history"])
    return m["history"], m["best"]


def update(net, obj, opt, scaler, batch, device, amp):
    """Return the physical loss and number of gradient backoffs for one accepted update."""
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=amp):
        loss, _ = obj(batch)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    value = float(loss.detach())
    # Keep one forward graph through AMP retry. BN statistics, WIoU state, dropout
    # and the local minibatch must see exactly one forward call for this step.
    limit = MAX_AMP_BACKOFFS if amp and scaler.is_enabled() else 0
    for retries in range(limit + 1):
        scaler.scale(loss).backward(retain_graph=retries < limit)
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), P["clip_grad_norm"])
        if torch.isfinite(norm):
            del loss
            scaler.step(opt)
            scaler.update()
            return value, retries
        opt.zero_grad(set_to_none=True)
        if retries == limit:
            raise FloatingPointError(f"Nonfinite gradient after {retries} AMP backoffs. No update applied.")
        previous = scaler.get_scale()
        # unscale_ has already recorded the per-device nonfinite flags.
        scaler.update()
        if scaler.get_scale() >= previous:
            raise FloatingPointError("Gradient norm overflow after unscaling. No update applied.")


def run_spec(code, seed, epochs, size, batch, limit, limit_valid):
    if code not in MODELS:
        raise ValueError(code)
    if not 0 <= seed < 2**31:
        raise ValueError("Use a nonnegative seed")
    if size < 128 or size % 32 or min(epochs, batch) < 1 or epochs > 300 or min(limit, limit_valid) < 0:
        raise ValueError(
            "Require 1..300 epochs, positive batch size, nonnegative limits and a multiple of 32 >=128"
        )
    study_seeds = PLAN["seeds"] if code in PLAN["ablations"] else [0]
    diag = bool(
        limit
        or limit_valid
        or seed not in study_seeds
        or epochs != P["epochs"]
        or size != P["imgsz"]
        or batch != P["batch"]
    )
    return dict(
        model=code,
        seed=seed,
        epochs=epochs,
        input_size=size,
        batch=batch,
        max_steps=limit,
        validation_limit=limit_valid,
        scope="diagnostic" if diag else "protocol",
    )


def train(
    data,
    out,
    code="F",
    seed=0,
    device="auto",
    epochs=300,
    size=640,
    batch=2,
    workers=0,
    limit=0,
    limit_valid=0,
    resume=False,
    verify=True,
):
    cfg = run_spec(code, seed, epochs, size, batch, limit, limit_valid)
    if workers < 0:
        raise ValueError("Workers must be nonnegative")
    if P["optimizer"] != "SGD" or P["cos_lr"] or P["pretrained"] or not P["deterministic"]:
        raise ValueError("This protocol uses seeded random initialization and linear-schedule SGD")
    device = select_device(device)
    train_rows = rows_for(data, "train", verify)
    valid_rows = rows_for(data, "valid", verify)
    if limit_valid:
        valid_rows = valid_rows[:limit_valid]
    out = Path(out) if resume else fresh(out)
    amp = P["amp"] and device.type == "cuda"
    if not amp:
        cfg["scope"] = "diagnostic"
    head = dict(
        cfg,
        version=__version__,
        protocol=SPEC,
        code_sha256=code_id(),
        labels=NAMES,
        dataset=fingerprint(data, ["train", "valid"]),
        amp=amp,
        workers=workers,
        runtime=versions(),
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    net = build(code, seed, device)
    head["backend"] = dict(
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        ordered_sampling=bool(device.type == "cuda" and (MODELS[code].get("hdsb") or code == "rtdetr")),
    )
    obj = Objective(net, code)
    opt = optimizer_for(net)
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=1.0)
    history = []
    best = {"fitness": -1.0}
    if resume:
        recorded = read(out / "run.json")
        if any(recorded.get(k) != v for k, v in head.items()):
            raise ValueError(
                "Run settings changed. Restore original settings or choose a fresh destination."
            )
        if (out / "last.safetensors").exists():
            history, best = restore(out, net, obj, opt, scaler, head)
            if len(history) == epochs and (out / "result.json").exists():
                saved = read(out / "result.json")
                if saved["selected"] != best or saved["completed"] != epochs:
                    raise ValueError("Completed run metadata differs from restart record")
                if digest(out / "history.csv") != saved["history_sha256"]:
                    raise ValueError("Training trace differs from the completed run")
                return saved
        elif (
            (out / "result.json").exists()
            or (out / "best.safetensors").exists()
            or (out / "history.csv").exists()
        ):
            raise ValueError("Cannot resume without last.safetensors")
    else:
        write(out / "run.json", dict(head, graph=model_info(net), config=PROTOCOL, model_spec=MODELS[code]))
    started = time.perf_counter()
    for epoch in range(len(history), epochs):
        set_seed((seed + epoch * 1009) % (2**32 - 1))
        net.train()
        batches = loader(data, train_rows, size, batch, seed, epoch, epochs, workers)
        nb = min(len(batches), limit) if limit else len(batches)
        losses = []
        steps = 0
        backoffs = 0
        if obj.ciou is not None:
            obj.ciou.fp32_retries = 0
        for i, sample in enumerate(batches):
            if i >= nb:
                break
            lr = schedule(opt, epoch, i, nb, epochs)
            batch_data = move_batch(sample, device)
            try:
                value, retries = update(net, obj, opt, scaler, batch_data, device, amp)
            except FloatingPointError as error:
                raise FloatingPointError(
                    f"{code}/{seed}, epoch {epoch + 1}, batch {i + 1}: {error}"
                ) from error
            losses.append(value)
            steps += 1
            backoffs += retries
            if (i + 1) % 100 == 0:
                print(
                    f"{code}/{seed} epoch {epoch + 1}/{epochs} step {i + 1}/{nb} loss {value:.5g}",
                    flush=True,
                )
        if not steps or steps != nb:
            raise RuntimeError("The number of optimizer steps differs from the training plan")
        opt.zero_grad(set_to_none=True)
        score = evaluate(net, code, data, valid_rows, "valid", device, size, batch)
        metric = score["fitness"]
        if not math.isfinite(metric):
            raise FloatingPointError("Nonfinite selection score")
        row = dict(
            epoch=epoch + 1,
            loss=sum(losses) / len(losses),
            lr=lr,
            steps=steps,
            skipped=nb - steps,
            amp_scale=float(scaler.get_scale()),
            amp_backoffs=backoffs,
            ciou_fp32_retries=obj.ciou.fp32_retries if obj.ciou is not None else 0,
            wiou_running=float(obj.wise.running) if obj.wise is not None else None,
            mosaic=bool(batches.dataset.mosaic),
            fitness=metric,
            map50=score["mean_ap50"],
            map5095=score["mean_ap5095"],
            oil_precision=score["oil"]["precision"],
            oil_recall=score["oil"]["recall"],
            confidence=score["threshold"],
            oil_ap50=score["oil"]["ap50"],
            oil_ap5095=score["oil"]["ap5095"],
        )
        history.append(row)
        if metric > best["fitness"]:
            selected = dict(head, kind="selected", epoch=epoch + 1, fitness=metric, selected_on="valid")
            path = out / "candidate.safetensors"
            save_tensorfile(path, state_dict(net), selected)
            best = dict(sha256=digest(path), epoch=epoch + 1, fitness=metric)
        save_last(out, net, obj, opt, scaler, head, history, best)
        save_history(out, history)
        print(
            f"{code}/{seed} epoch {epoch + 1}/{epochs} fitness={metric:.6f}, best={best['epoch']}, updates={steps}/{nb}, backoffs={backoffs}",
            flush=True,
        )
    result = dict(
        head,
        selected=best,
        completed=len(history),
        history_sha256=digest(out / "history.csv"),
        seconds_this_invocation=round(time.perf_counter() - started, 2),
    )
    write(out / "result.json", result)
    return result


def evaluate_weights(data, weights, split, out, device="auto", limit=0, verify=True, resume=False):
    device = select_device(device)
    weights = Path(weights)
    if split not in ("valid", "test", "port") or limit < 0:
        raise ValueError("Invalid split or limit")
    meta = metadata(weights)
    if meta["dataset"] != fingerprint(data, ["train", "valid"]):
        raise ValueError("Training and evaluation do not use the same LADOS manifest")
    if split == "port" and meta["model"] not in PLAN["port"]:
        raise ValueError("The external protocol only includes A and F")
    recs = rows_for(data, split, verify)
    if limit:
        recs = recs[:limit]
    net, _ = load_model(weights, device)
    evidence = dict(
        meta,
        checkpoint_sha256=digest(weights),
        split_hash=fingerprint(data, [split]),
        evaluation_code_sha256=code_id(),
        limit=limit,
        runtime_evaluation=versions(),
    )
    if limit or (split != "valid" and (meta["model"] not in PLAN[split] or meta["seed"] != 0)):
        evidence["scope"] = "diagnostic"
    out = Path(out)
    ticket = dict(split=split, provenance=evidence)
    if resume and (out / "pending.json").exists():
        if read(out / "pending.json") != ticket or (out / "metrics.json").exists():
            raise ValueError("Interrupted evaluation cannot be reused with different inputs")
    else:
        fresh(out)
        write(out / "pending.json", ticket)
    result = evaluate(
        net,
        meta["model"],
        data,
        recs,
        split,
        device,
        meta["input_size"],
        meta["batch"],
        out,
        evidence,
    )
    (out / "pending.json").unlink()
    return result
