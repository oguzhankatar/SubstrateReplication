import sys, os, runpy

v = sys.argv[2]
os.environ["NETWORK_OUT"] = f"analysis/network/sensitivity/{v}/"
import network as ag, pandas as pd

base = ag.data


def data(dev=False, repair=True):
    if v == "norepair":
        return base(dev, False)
    d, Z = base(dev)
    s = pd.read_csv(ag.O + "channel_order.csv").groupby("film")["shift"].max()
    k = ~d.film.isin(s.index[s > 0]).to_numpy()
    return d[k].reset_index(drop=True), Z[k]


ag.data = data
sys.argv = ["p1_scores.py", sys.argv[1], "centred"]
runpy.run_path("analysis/network/p1_scores.py", run_name="__main__")
