"""Matrix factorization for explicit ratings, trained with SGD.

Model:  r_hat(u, i) = mu + b_u + b_i + P_u . Q_i      (biases optional)
Loss:   sum over observed (u, i) of (r_hat - r)^2
        + reg * (|P|^2 + |Q|^2 [+ |b_u|^2 + |b_i|^2])

Per observed rating, in shuffled order each epoch:
    err = r_hat - r
    P_u <- P_u - lr * (2 * err * Q_i + 2 * reg * P_u)
    Q_i <- Q_i - lr * (2 * err * P_u + 2 * reg * Q_i)
    b_u <- b_u - lr * (2 * err + 2 * reg * b_u)        (if use_bias)
    b_i <- b_i - lr * (2 * err + 2 * reg * b_i)        (if use_bias)

This is a standalone version of the matrix factorization code in
recsys.ipynb. It works on (user, item, rating) arrays instead of dense
matrices, so it does not need to hold the full rating matrix in memory.

Run `python mf.py` for a demo. It uses MovieLens 1M if ratings.dat is in the
current directory, and a synthetic dataset otherwise.
"""
import numpy as np


class MatrixFactorization:
    def __init__(self, n_users, n_items, latent=5, lr=0.01, reg=0.01,
                 use_bias=False, clip=None, seed=None):
        self.n_users, self.n_items = n_users, n_items
        self.latent, self.lr, self.reg = latent, lr, reg
        self.use_bias = use_bias
        self.clip = clip  # (low, high) to clip predictions, e.g. (1, 5)
        self.rng = np.random.default_rng(seed)
        self.mu = 0.0
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)
        self.P = 0.1 * self.rng.standard_normal((n_users, latent))
        self.Q = 0.1 * self.rng.standard_normal((n_items, latent))

    def predict(self, users, items):
        users, items = np.asarray(users), np.asarray(items)
        pred = np.einsum("ij,ij->i", self.P[users], self.Q[items])
        if self.use_bias:
            pred = pred + self.mu + self.b_u[users] + self.b_i[items]
        if self.clip is not None:
            pred = np.clip(pred, *self.clip)
        return pred

    def rmse(self, users, items, ratings):
        err = self.predict(users, items) - np.asarray(ratings)
        return float(np.sqrt(np.mean(err ** 2)))

    def loss(self, users, items, ratings):
        err = self.predict(users, items) - np.asarray(ratings)
        penalty = np.sum(self.P ** 2) + np.sum(self.Q ** 2)
        if self.use_bias:
            penalty += np.sum(self.b_u ** 2) + np.sum(self.b_i ** 2)
        return float(np.sum(err ** 2) + self.reg * penalty)

    def fit(self, users, items, ratings, epochs=20, val=None, verbose=False):
        """Train with SGD. `val` is an optional (users, items, ratings) tuple.

        Returns a dict with per-epoch training loss and validation RMSE.
        """
        users, items = np.asarray(users), np.asarray(items)
        ratings = np.asarray(ratings, dtype=float)
        if self.use_bias:
            self.mu = float(ratings.mean())
        history = {"loss": [], "val_rmse": []}
        for ep in range(epochs):
            for k in self.rng.permutation(len(ratings)):
                u, i, r = users[k], items[k], ratings[k]
                p_u, q_i = self.P[u].copy(), self.Q[i].copy()
                err = p_u @ q_i - r
                if self.use_bias:
                    err += self.mu + self.b_u[u] + self.b_i[i]
                    self.b_u[u] -= self.lr * (2 * err + 2 * self.reg * self.b_u[u])
                    self.b_i[i] -= self.lr * (2 * err + 2 * self.reg * self.b_i[i])
                self.P[u] = p_u - self.lr * (2 * err * q_i + 2 * self.reg * p_u)
                self.Q[i] = q_i - self.lr * (2 * err * p_u + 2 * self.reg * q_i)
            history["loss"].append(self.loss(users, items, ratings))
            if val is not None:
                history["val_rmse"].append(self.rmse(*val))
            if verbose:
                line = f"epoch {ep + 1}: loss {history['loss'][-1]:.1f}"
                if val is not None:
                    line += f", val RMSE {history['val_rmse'][-1]:.4f}"
                print(line)
        return history


def train_test_split(users, items, ratings, test_frac=0.3, seed=0):
    rng = np.random.default_rng(seed)
    is_test = rng.random(len(ratings)) < test_frac
    tr, te = ~is_test, is_test
    return (users[tr], items[tr], ratings[tr]), (users[te], items[te], ratings[te])


def make_synthetic(n_users=300, n_items=200, latent=4, density=0.15, noise=0.3, seed=0):
    """Ratings from a low-rank model plus user/item biases, clipped to 1-5."""
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n_users, latent)) * 0.6
    Q = rng.standard_normal((n_items, latent)) * 0.6
    b_u = rng.standard_normal(n_users) * 0.5
    b_i = rng.standard_normal(n_items) * 0.5
    mask = rng.random((n_users, n_items)) < density
    users, items = np.nonzero(mask)
    r = 3.5 + b_u[users] + b_i[items] + np.einsum("ij,ij->i", P[users], Q[items])
    r = np.clip(np.round(r + noise * rng.standard_normal(len(r))), 1, 5)
    return users, items, r, n_users, n_items


def load_movielens_1m(path="ratings.dat"):
    import pandas as pd
    df = pd.read_csv(path, sep="::", names=["u", "i", "r", "t"], engine="python")
    users = df["u"].astype("category").cat.codes.to_numpy()
    items = df["i"].astype("category").cat.codes.to_numpy()
    return users, items, df["r"].to_numpy(float), users.max() + 1, items.max() + 1


if __name__ == "__main__":
    import os
    if os.path.exists("ratings.dat"):
        print("Using MovieLens 1M (ratings.dat)")
        users, items, ratings, n_users, n_items = load_movielens_1m()
        epochs = 20
    else:
        print("ratings.dat not found: using a synthetic dataset")
        users, items, ratings, n_users, n_items = make_synthetic()
        epochs = 30
    train, test = train_test_split(users, items, ratings, seed=0)
    base = float(np.sqrt(np.mean((test[2] - train[2].mean()) ** 2)))
    print(f"global-mean baseline test RMSE: {base:.4f}")
    for name, kw in [("MF", dict(latent=5, reg=0.001)),
                     ("MF + biases", dict(latent=10, reg=0.02, use_bias=True, clip=(1, 5)))]:
        model = MatrixFactorization(n_users, n_items, lr=0.01, seed=0, **kw)
        hist = model.fit(*train, epochs=epochs, val=test)
        print(f"{name}: final test RMSE {hist['val_rmse'][-1]:.4f} "
              f"(best {min(hist['val_rmse']):.4f})")
