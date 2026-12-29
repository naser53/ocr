"""Train the font category model. Same network as the script model; each column votes for a category.
Usage: train_style.py FONT_DIR OUT.onnx [LINES] [EPOCHS]"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from style_data import dataset
from train_script import batches, export, forward, init


def main():
    fonts, out = sys.argv[1:3]
    n, epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 16000, int(sys.argv[4]) if len(sys.argv) > 4 else 5
    t = time.time()
    data, val = dataset(fonts, n, 1), dataset(fonts, 1000, 9, held_out=True)
    print(f"{len(data)} lines in {time.time() - t:.0f}s", flush=True)
    p, s = init(jax.random.PRNGKey(1))
    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-4, 2e-3, 150, epochs * (n // 32), 1e-5), weight_decay=1e-2))
    o = opt.init(p)

    def pooled(y, fr):
        m = (fr >= 0)[..., None]
        return (y[..., :3] * m).sum(1) / m.sum(1)

    def loss(p, s, x, fr):
        y, new = forward(p, s, x, True)
        return optax.softmax_cross_entropy_with_integer_labels(pooled(y, fr), fr[:, 0]).mean(), new

    @jax.jit
    def step(p, s, o, x, fr):
        (l, new), g = jax.value_and_grad(loss, has_aux=True)(p, s, x, fr)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), new, o, l
    infer = jax.jit(lambda p, s, x, fr: pooled(forward(p, s, x, False)[0], fr))
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        ls = []
        for i, (x, fr, _) in enumerate(batches(data, rng)):
            p, s, o, l = step(p, s, o, x, fr)
            ls.append(l)
        table = np.zeros((3, 3), int)
        for x, fr, _ in batches(val, rng):
            np.add.at(table, (fr[:, 0], np.asarray(infer(p, s, x, fr)).argmax(-1)), 1)
        print(f"== epoch {ep} loss {float(np.mean(ls)):.3f}, unseen fonts {np.trace(table) / table.sum():.1%} right, "
              f"rows serif/sans/hand {table.tolist()} {time.time() - t:.0f}s", flush=True)
        export(p, s, out)


if __name__ == "__main__":
    main()
