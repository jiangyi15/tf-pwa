import sys

import numpy as np
import yaml

from tf_pwa.config_loader import ConfigLoader

if len(sys.argv) == 1:
    n_lines = np.loadtxt("../data/phsp_rec.dat", usecols=0).shape[0]
    with open("config_iter.yml") as f:
        n_content = len(yaml.safe_load(f)["data"]["dat_order"])
    w = np.ones(n_lines // n_content)
else:
    params = sys.argv[1]

    config = ConfigLoader("config_iter.yml")
    config.set_params(params)

    phsp_rec = config.get_data("phsp")[0]
    phsp_truth = config.get_data("phsp_origin")[0]

    amp = config.get_amplitude()
    w = amp(phsp_truth) / amp(phsp_rec)
    w = np.clip(w, 1e-6, 1e6)

np.savetxt("phsp_weight_iter.dat", w)
