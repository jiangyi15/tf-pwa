import sys

import numpy as np

from tf_pwa.config_loader import ConfigLoader

if len(sys.argv) == 1:
    phsp_rec = np.load("../data/phsp_rec.dat")
    np.savetxt("phsp_weight_iter.dat", np.ones(phsp_rec.shape[0]))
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
