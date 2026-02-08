import numpy as np
from sklearn.preprocessing import StandardScaler


def format_poi_name(poi_name: str) -> str:
    if poi_name.startswith("IndexedValue_"):
        return str(int(poi_name.split("_")[1]) + 1)
    else:
        return poi_name


# Note: Taken form statsmodels to avoid dependency
def slim_acf(x, nlags):
    xo = x - x.mean()
    d = len(x) * np.ones(2 * len(x) - 1)
    Frf = np.fft.fft(xo, n=_next_regular(2 * len(x) + 1))
    acov = np.fft.ifft(Frf * np.conjugate(Frf))[: len(x)] / d[len(x) - 1 :]
    avf = acov.real

    acf = avf[: nlags + 1] / avf[0]
    return acf


def _next_regular(target):
    if target <= 6:
        return target

    if not (target & (target - 1)):
        return target

    match = float("inf")  # Anything found will be smaller
    p5 = 1
    while p5 < target:
        p35 = p5
        while p35 < target:
            quotient = -(-target // p35)
            p2 = 2 ** ((quotient - 1).bit_length())

            N = p2 * p35
            if N == target:
                return N
            elif N < match:
                match = N
            p35 *= 3
            if p35 == target:
                return p35
        if p35 < match:
            match = p35
        p5 *= 5
        if p5 == target:
            return p5
    if p5 < match:
        match = p5
    return match


def _make_3d(X: np.ndarray) -> np.ndarray:
    if len(X.shape) == 1:  # (L) -> (1, 1, L)
        return X.reshape(1, 1, -1)
    elif len(X.shape) == 2:  # (N, L) -> (N, 1, L)
        return X.reshape(X.shape[0], 1, X.shape[1])
    else:  # (N, C, L)
        return X


def _scale_reshape(X: np.ndarray, scaler: StandardScaler, inverse: bool):
    # If scaler is passed, reshape and scale the data, otherwise return a copy
    if scaler is not None:
        # N,C,L -> N,L,C -> NL,C (transform) -> N,L,C -> N,C,L
        N, C, L = X.shape
        if inverse:
            return (
                scaler.inverse_transform(X.swapaxes(1, 2).reshape(-1, C))
                .reshape(N, L, C)
                .swapaxes(1, 2)
            )
        else:
            return (
                scaler.transform(X.swapaxes(1, 2).reshape(-1, C))
                .reshape(N, L, C)
                .swapaxes(1, 2)
            )
    else:
        return X.copy()
