"""Train the script/digit model and export it to ONNX.
Usage: train_script.py FONT_DIR OUT.onnx [LINES] [EPOCHS]"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from onnx import TensorProto, checker, helper, numpy_helper, save

from lines_data import H, STRIDE, dataset

# name, kernel, in, out, strides, dilation, residual
CONVS = [("c1", (3, 3), 1, 24, (2, 2), 1, False), ("c2", (3, 3), 24, 40, (2, 2), 1, False),
         ("c3", (3, 3), 40, 48, (1, 1), 1, False), ("c4", (3, 3), 48, 64, (2, 1), 1, False),
         ("c5", (3, 3), 64, 64, (1, 1), 1, True), ("c6", (5, 1), 64, 112, (1, 1), 1, False),
         ("t1", (1, 5), 112, 112, (1, 1), 1, True), ("t2", (1, 5), 112, 112, (1, 1), 2, True),
         ("t3", (1, 5), 112, 112, (1, 1), 4, True)]
CLASSES = 4 + 17


def pads(name, k, d):
    return ((0, 0) if name == "c6" else (k[0] // 2,) * 2, (k[1] // 2 * d,) * 2)


def init(key):
    p, s = {}, {}
    for name, k, i, o, *_ in CONVS:
        key, sub = jax.random.split(key)
        p[name] = dict(w=jax.random.normal(sub, (o, i, *k)) * np.sqrt(2 / (i * k[0] * k[1])), g=jnp.ones(o), b=jnp.zeros(o))
        s[name] = dict(m=jnp.zeros(o), v=jnp.ones(o))
    p["out"] = dict(w=jax.random.normal(key, (CLASSES, 112, 1, 1)) * 0.02, b=jnp.zeros(CLASSES))
    return p, s


def forward(p, s, x, train):
    new = {}
    for name, k, i, o, st, d, res in CONVS:
        y = jax.lax.conv_general_dilated(x, p[name]["w"], st, pads(name, k, d), rhs_dilation=(1, d),
                                         dimension_numbers=("NCHW", "OIHW", "NCHW"))
        if train:
            m, v = y.mean((0, 2, 3)), y.var((0, 2, 3))
            new[name] = dict(m=0.95 * s[name]["m"] + 0.05 * m, v=0.95 * s[name]["v"] + 0.05 * v)
        else:
            m, v = s[name]["m"], s[name]["v"]
        e = (None, slice(None), None, None)
        y = jax.nn.relu((y - m[e]) / jnp.sqrt(v[e] + 1e-5) * p[name]["g"][e] + p[name]["b"][e])
        x = x + y if res else y
    y = jax.lax.conv_general_dilated(x, p["out"]["w"], (1, 1), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW"))
    return (y + p["out"]["b"][None, :, None, None])[:, :, 0].transpose(0, 2, 1), new


def export(p, s, path):
    nodes, inits = [], []

    def add(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a, np.float32), n))
        return n
    x = "x"
    for name, k, i, o, st, d, res in CONVS:
        pr = pads(name, k, d)
        scale = np.asarray(p[name]["g"]) / np.sqrt(np.asarray(s[name]["v"]) + 1e-5)  # fold batch norm into the conv
        w = np.asarray(p[name]["w"]) * scale[:, None, None, None]
        b = np.asarray(p[name]["b"]) - np.asarray(s[name]["m"]) * scale
        nodes.append(helper.make_node("Conv", [x, add(name + "w", w), add(name + "b", b)], [name + "c"], strides=st,
                                      kernel_shape=k, dilations=(1, d), pads=(pr[0][0], pr[1][0], pr[0][1], pr[1][1])))
        nodes.append(helper.make_node("Relu", [name + "c"], [name + "r"]))
        if res:
            nodes.append(helper.make_node("Add", [x, name + "r"], [name + "a"]))
        x = name + ("a" if res else "r")
    nodes.append(helper.make_node("Conv", [x, add("ow", p["out"]["w"]), add("ob", p["out"]["b"])], ["o"], kernel_shape=(1, 1)))
    inits.append(numpy_helper.from_array(np.array([2], np.int64), "ax"))
    nodes += [helper.make_node("Squeeze", ["o", "ax"], ["q"]), helper.make_node("Transpose", ["q"], ["y"], perm=(0, 2, 1))]
    g = helper.make_graph(nodes, "script", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 1, H, "w"])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", "t", CLASSES])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    checker.check_model(m)
    save(m, path)


def batches(data, rng, size=32):
    """Similar widths together, so there is little padding."""
    order = sorted(range(len(data)), key=lambda i: data[i][0].shape[1] + rng.uniform(0, 40))
    groups = [order[i:i + size] for i in range(0, len(order) - size + 1, size)]
    rng.shuffle(groups)
    for g in groups:
        w = (max(data[i][0].shape[1] for i in g) + 79) // 80 * 80
        x = np.full((size, 1, H, w), 0, np.float32)
        fr, lab = np.full((size, w // STRIDE), -1, np.int32), np.zeros((size, 40), np.int32)
        for j, i in enumerate(g):
            im, f, l = data[i]
            im = im.astype(np.float32)
            x[j, 0, :, :im.shape[1]] = (im - im.mean()) / (im.std() + 8)
            fr[j, :len(f)] = f
            lab[j, :len(l)] = l
        yield x, fr, lab


def main():
    fonts, out = sys.argv[1:3]
    n, epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 24000, int(sys.argv[4]) if len(sys.argv) > 4 else 6
    t = time.time()
    data, val = dataset(fonts, n, 1), dataset(fonts, 1000, 9)
    print(f"{len(data)} lines in {time.time() - t:.0f}s", flush=True)
    p, s = init(jax.random.PRNGKey(0))
    print("parameters:", sum(a.size for a in jax.tree.leaves(p)), flush=True)
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-4, 3e-3, 200, epochs * (n // 32), 1e-5), weight_decay=1e-3))
    o = opt.init(p)

    def loss(p, s, x, fr, lab):
        y, new = forward(p, s, x, True)
        mask = fr >= 0
        ce = optax.softmax_cross_entropy_with_integer_labels(y[..., :4], jnp.maximum(fr, 0))
        ctc = optax.ctc_loss(y[..., 4:], (~mask).astype(jnp.float32), lab, (lab == 0).astype(jnp.float32))
        return (ce * mask).sum() / mask.sum() + 0.15 * ctc.mean(), new

    @jax.jit
    def step(p, s, o, x, fr, lab):
        (l, new), g = jax.value_and_grad(loss, has_aux=True)(p, s, x, fr, lab)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), new, o, l
    infer = jax.jit(lambda p, s, x: forward(p, s, x, False)[0])

    rng = np.random.default_rng(0)
    for ep in range(epochs):
        ls = []
        for i, (x, fr, lab) in enumerate(batches(data, rng)):
            p, s, o, l = step(p, s, o, x, fr, lab)
            ls.append(l)
            if i % 100 == 0:
                print(f"epoch {ep} step {i} loss {float(np.mean(ls[-100:])):.3f} {time.time() - t:.0f}s", flush=True)
        good = tot = fok = fn = 0
        for x, fr, lab in batches(val, rng):
            y = np.asarray(infer(p, s, x))
            m = fr >= 0
            fok, fn = fok + (y[..., :4].argmax(-1) == fr)[m].sum(), fn + m.sum()
            ids = y[..., 4:].argmax(-1) * m
            for a, b in zip(ids, lab):
                if b[0]:
                    r = a[(a != 0) & np.r_[True, a[1:] != a[:-1]]]
                    good, tot = good + (list(r) == list(b[b > 0])), tot + 1
        print(f"== epoch {ep}: frames {fok / fn:.2%}, exact digit lines {good}/{tot}", flush=True)
        export(p, s, out)


if __name__ == "__main__":
    main()
