import glob
import json

import matplotlib.pyplot as plt
import numpy as np

params = []
for i in glob.glob("fit_results/*/final_params.json"):
    with open(i) as f:
        params.append(json.load(f))


for name in ["R_BC_mass", "R_BC_width"]:
    x = np.array([i["value"][name] for i in params])
    xe = np.array([i["error"][name] for i in params])

    plt.errorbar(range(len(x)), x, yerr=xe)
    plt.xlabel("toy index")
    plt.ylabel(name)
    plt.savefig(name)
    print(name, np.std(x), np.mean(xe))
