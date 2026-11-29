import numpy as np

from mf import MatrixFactorization, make_synthetic, train_test_split


def _data():
    users, items, ratings, n_users, n_items = make_synthetic(seed=1)
    train, test = train_test_split(users, items, ratings, seed=1)
    return train, test, n_users, n_items


def test_training_loss_decreases():
    train, test, n_users, n_items = _data()
    model = MatrixFactorization(n_users, n_items, latent=4, lr=0.01, reg=0.001, seed=0)
    hist = model.fit(*train, epochs=10)
    assert hist["loss"][-1] < hist["loss"][0]


def test_beats_global_mean_baseline():
    train, test, n_users, n_items = _data()
    baseline = np.sqrt(np.mean((test[2] - train[2].mean()) ** 2))
    model = MatrixFactorization(n_users, n_items, latent=4, lr=0.01, reg=0.02,
                                use_bias=True, clip=(1, 5), seed=0)
    model.fit(*train, epochs=20)
    assert model.rmse(*test) < baseline


def test_predictions_respect_clip():
    train, test, n_users, n_items = _data()
    model = MatrixFactorization(n_users, n_items, use_bias=True, clip=(1, 5), seed=0)
    model.fit(*train, epochs=2)
    pred = model.predict(test[0], test[1])
    assert pred.min() >= 1 and pred.max() <= 5


def test_biases_help_on_biased_data():
    train, test, n_users, n_items = _data()
    plain = MatrixFactorization(n_users, n_items, latent=4, reg=0.02, seed=0)
    biased = MatrixFactorization(n_users, n_items, latent=4, reg=0.02, use_bias=True, seed=0)
    plain.fit(*train, epochs=20)
    biased.fit(*train, epochs=20)
    assert biased.rmse(*test) < plain.rmse(*test)
