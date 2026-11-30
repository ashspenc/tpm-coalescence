import numpy as np
from relevon import Parameters

parameters = Parameters(
    values=np.array([
        np.log(1.0),     # log_Dx     D_x   = 1      um^4/s
        np.log(9e-4),    # log_s      s     = 9e-4
        np.log(100.0),   # log_Jinj   J_inj = 100    cm^-3 s^-1
        np.log(0.065),   # log_r_dry  r_dry = 0.065  um (NaCl)
        np.log(1.0),     # log_h      h     = 1      m
        np.log(1.0),     # log_eta    eta   = 1      (Hall kernel as tabulated)
    ]),
    model_id="full_coal",
    metadata={
        "description": "Initial parameter guess: FP-Smol steady benchmark with the "
                       "Hall coalescence kernel at full strength; also the true values "
                       "of the synthetic coalescence dataset",
        "source": "manual",
    },
)
