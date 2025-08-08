# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from sympy import Symbol, Number, Function
from physicsnemo.sym.eq.pde import PDE

import physicsnemo.sym
from physicsnemo.sym.hydra import instantiate_arch, PhysicsNeMoConfig
from physicsnemo.sym.solver import Solver
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.geometry.primitives_1d import Line1D
from physicsnemo.sym.domain.constraint import (
    PointwiseBoundaryConstraint,
    PointwiseInteriorConstraint,
    PointwiseConstraint,
)

from physicsnemo.sym.domain.validator import PointwiseValidator
from physicsnemo.sym.key import Key

import time
from custom_plotter_primary_reaction import CustomValidatorPlotter

@physicsnemo.sym.main(config_path="conf", config_name="config_primary_reaction")
def run(cfg: PhysicsNeMoConfig) -> None:
    class Primary_Reaction_PDE(PDE):
        def __init__(self, A0=2.5, B0=6.3, C0=8.75, k1 =1.0, k2 = 0.2):
            # coordinates
            x = Symbol("x")

            # make input variables
            input_variables = {"x": x}

            # make u function
            R = Function("R")(*input_variables)

            # source term
            if type(A0) is str:
                A0 = Function(A0)(*input_variables)
            elif type(A0) in [float, int]:
                A0 = Number(A0)
            
            if type(B0) is str:
                B0 = Function(B0)(*input_variables)
            elif type(B0) in [float, int]:
                B0 = Number(B0)

            if type(C0) is str:
                C0 = Function(C0)(*input_variables)
            elif type(C0) in [float, int]:
                C0 = Number(C0)

            if type(k1) is str:
                k1 = Function(k1)(*input_variables)
            elif type(k1) in [float, int]:
                k1 = Number(k1)
            
            if type(k2) is str:
                k2 = Function(k2)(*input_variables)
            elif type(k2) in [float, int]:
                k2 = Number(k2)
            
            # set equations
            self.equations = {
                "reaction_R": R.diff(x) - k1*(A0-R)*(B0-R)+k2*(C0+R)
            }

    # Setup PDE and network
    k1, k2, c = Symbol("k1"), Symbol("k2"), Symbol("c") #will take k1 = k1c, k2=k2c, c=1
    Primary_Reaction = Primary_Reaction_PDE(A0=2.5, B0=6.3, C0=8.75, k1 =k1, k2 = k2)
    FC = instantiate_arch(
        input_keys=[Key("x")],
        output_keys=[Key("R")],
        cfg=cfg.arch.fully_connected,
    )
    rate_constant = instantiate_arch(
        input_keys=[Key("c")],
        output_keys=[Key("k1"),Key("k2")],
        cfg=cfg.arch.linear,
    )
    nodes = Primary_Reaction.make_nodes() + [FC.make_node(name="FC")]  + [rate_constant.make_node(name="rate_constant")]

    # make geometry
    x = Symbol("x")
    x_max = 6.0
    total_sample = 4000
    geo = Line1D(0, x_max)  # 時間區間 [0, 3] 

    # make domain
    domain = Domain()

    # add constraints to solver
    # initial condition
    IC = PointwiseBoundaryConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"R": 0},
        batch_size=cfg.batch_size.IC,
        parameterization={x: 0.0, c:1.0},
    )
    domain.add_constraint(IC, "IC")

    # interior
    interior = PointwiseInteriorConstraint(
        nodes=nodes,
        geometry=geo,
        outvar={"reaction_R": 0},
        batch_size=cfg.batch_size.interior,
        parameterization={c:1.0},
    )
    domain.add_constraint(interior, "interior")

    openfoam_invar_numpy = {
        "x": np.linspace(0, x_max, total_sample)[:, None],
    }
    openfoam_outvar_numpy = {
        "R": (2 + 10 / (2 - 7 * np.exp(5 * openfoam_invar_numpy["x"]))
        +np.random.normal(loc=0.0, scale=0.005, size=openfoam_invar_numpy["x"].shape)),
    }

    data = PointwiseConstraint.from_numpy(
        nodes=nodes,
        invar=openfoam_invar_numpy,
        outvar=openfoam_outvar_numpy,
        batch_size=cfg.batch_size.data,
    )
    domain.add_constraint(data, "interior_data")

    # add validation data
    total_point = 10000 

    X_flat = np.linspace(0, x_max, total_point)[:, None] # total_point points in x direction

    c = np.full(X_flat.shape, 1.0)
    

    # Analytical solution
    R = 2 + 10 / (2 - 7 * np.exp(5 * X_flat))
    k1 = np.full(X_flat.shape, 1.0)
    k2 = np.full(X_flat.shape, 0.2)
    
    
    # Build invar and outvar
    invar_numpy = {   #dict of input variables
        "x": X_flat,  # shape=(total_point, 1)
        "c": c, #shape=(1,1)
    }
    outvar_numpy = {  #dict of output variables
        "R": R,        # shape=(total_point, 1)
        "k1": k1, #shape=(1,1)
        "k2": k2, #shape=(1,1)
    }

    _plotter = None
    if cfg.run_mode == 'eval':
        _plotter = CustomValidatorPlotter(sample_input=openfoam_invar_numpy["x"],sample_output=openfoam_outvar_numpy["R"])

    validator = PointwiseValidator(
        nodes=nodes, invar=invar_numpy, true_outvar=outvar_numpy, batch_size=10000,plotter=_plotter,
    )

    domain.add_validator(validator)

    # make solver
    slv = Solver(cfg, domain)

    # start solver
    slv.solve()


if __name__ == "__main__":
    start_time = time.time()  # record start time
    run()
    end_time = time.time()    # record end time
    elapsed_time = end_time - start_time
    print(f"Total training time: {elapsed_time:.2f} seconds")
