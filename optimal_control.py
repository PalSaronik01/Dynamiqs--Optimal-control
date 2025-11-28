import jax
import jax.numpy as jnp
import numpy as np
import dynamiqs as dq
import optax
from tqdm import tqdm

from utils import clip_pulses, to_numpy, pack_submission

def main():

    dq.set_device("cpu")

    Na = 15
    MHz = 2 * jnp.pi
    chi = 2.0 * MHz

    a = dq.destroy(Na) & dq.eye(2)
    X = dq.eye(Na) & dq.sigmax()
    Y = dq.eye(Na) & dq.sigmay()
    Z = dq.eye(Na) & dq.sigmaz()

    tsave = np.linspace(0, 1, 100)
    target = dq.fock(Na, 2) & dq.basis(2, 0)

    def simulate(drives):
        H = dq.pwc(tsave, drives["memory"]["x"], a + a.dag())
        H += dq.pwc(tsave, drives["memory"]["y"], 1j * (a - a.dag()))
        H += dq.pwc(tsave, drives["qubit"]["x"], X)
        H += dq.pwc(tsave, drives["qubit"]["y"], Y)
        H += dq.constant(chi * (a.dag() @ a) @ Z)

        psi0 = dq.fock(Na, 0) & dq.basis(2, 0)

        return dq.sesolve(H, psi0, tsave)

    def loss_fn(params, do_sum=True):
        final = simulate(params).states[:, -1]
        fidelity = abs(target.dag() @ final)**2
        loss = 1 - fidelity
        return loss.sum() if do_sum else loss

    BATCH = 200
    K = len(tsave) - 1

    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    draw = lambda k: dq.random.real(k, (BATCH, K), max=0.1)

    params = dict(
        memory=dict(x=draw(k1), y=draw(k2)),
        qubit=dict(x=draw(k3), y=draw(k4))
    )

    optimizer = optax.chain(
        optax.adam(1e-2),
        optax.clip(1.0),
    )
    opt_state = optimizer.init(params)

    @jax.jit
    def step(params, opt_state):
        Lbatch = loss_fn(params, do_sum=False)[..., 0, 0]
        grads = jax.grad(loss_fn)(params)
        updates, new_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return Lbatch, new_params, new_state

    print("Optimization started...")

    cost_history = []

    for epoch in tqdm(range(300)):
        Lbatch, params, opt_state = step(params, opt_state)
        cost_history.append(np.array(Lbatch))

    idx_best = np.argmin(cost_history[-1])
    best_params = params

    mem_x = to_numpy(best_params["memory"]["x"][idx_best])
    mem_y = to_numpy(best_params["memory"]["y"][idx_best])
    qu_x = to_numpy(best_params["qubit"]["x"][idx_best])
    qu_y = to_numpy(best_params["qubit"]["y"][idx_best])

    mem_x = clip_pulses(mem_x)
    mem_y = clip_pulses(mem_y)
    qu_x = clip_pulses(qu_x)
    qu_y = clip_pulses(qu_y)

    submission = pack_submission(mem_x, mem_y, qu_x, qu_y)

    import json
    with open("submission_example.json", "w") as f:
        json.dump(submission, f, indent=2)

    print("Submission written to submission_example.json")

if __name__ == "__main__":
    main()
