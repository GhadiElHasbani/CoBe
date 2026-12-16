import numpy as np
import pywt


def wavelet_transform(
    X,
    Y,
    fss,
    wavelet='mexh',
    n_freqs=10,
    starting_period=0.5,
    end_period=5.
):
    if isinstance(wavelet, str):
        wavelet = [wavelet]

    X_cwt = []

    for i, sample in enumerate(X):

        coefs = []

        for signal in sample:

            for w in wavelet:

                fc = pywt.central_frequency(w)

                freqs = 1 / np.linspace(
                    starting_period,
                    end_period,
                    n_freqs
                )

                fs = fss[i]

                scales = fc / (freqs * (1 / fs))

                coef, _ = pywt.cwt(
                    signal,
                    scales=scales,
                    wavelet=w
                )

                coefs.append(coef.flatten())

        X_cwt.append(np.concatenate(coefs))

    X_cwt = np.array(X_cwt)
    Y = np.array(Y)

    print(f"X_cwt: {X_cwt.shape}, Y: {Y.shape}")

    return X_cwt, Y