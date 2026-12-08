import os
import pickle
import h5py
import numpy as np
from scipy.io import loadmat, savemat


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root_dir, "data")

    adj_path = os.path.join(data_dir, "adj_METR-LA.pkl")
    h5_path = os.path.join(data_dir, "METR-LA.h5")
    out_path = os.path.join(data_dir, "metr_la_ready.mat")

    with open(adj_path, "rb") as f:
        try:
            sensor_ids, _, adj_mx = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            sensor_ids, _, adj_mx = pickle.load(f, encoding="latin1")

    with h5py.File(h5_path, "r") as f:
        h5_ids = [s.decode("utf-8") for s in f["df/block0_items"][:]]
        assert list(sensor_ids) == h5_ids, "Sensor ID order mismatch"
        speed = np.asarray(f["df/block0_values"][:2000, :], dtype=np.float64)

    w_raw = np.asarray(adj_mx, dtype=np.float64)
    assert speed.shape == (2000, 207)
    assert w_raw.shape == (207, 207)
    assert not np.isnan(speed).any() and not np.isnan(w_raw).any()

    savemat(out_path, {"speed": speed, "W_raw": w_raw})

    check = loadmat(out_path)
    assert check["speed"].shape == (2000, 207)
    assert check["W_raw"].shape == (207, 207)
    print(f"Saved {out_path}: speed {speed.shape} (mph), W_raw {w_raw.shape}")


if __name__ == "__main__":
    main()
