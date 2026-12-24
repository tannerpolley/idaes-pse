#################################################################################
# The Institute for the Design of Advanced Energy Systems Integrated Platform
# Framework (IDAES IP) was produced under the DOE Institute for the
# Design of Advanced Energy Systems (IDAES).
#
# Copyright (c) 2018-2026 by the software owners: The Regents of the
# University of California, through Lawrence Berkeley National Laboratory,
# National Technology & Engineering Solutions of Sandia, LLC, Carnegie Mellon
# University, West Virginia University Research Corporation, et al.
# All rights reserved.  Please see the files COPYRIGHT.md and LICENSE.md
# for full copyright and license information.
#################################################################################
"""
Phase flows of the activity coefficient property package compared to an independent
flash calculation.
"""

from math import exp

import pytest
from scipy.optimize import brentq
from pyomo.common.errors import InfeasibleConstraintException
from pyomo.contrib.solver.common.util import NoSolutionError
from pyomo.environ import ConcreteModel, value

from idaes.core import FlowsheetBlock
from idaes.core.initialization import BlockTriangularizationInitializer
from idaes.core.solvers import get_solver
from idaes.core.util.exceptions import InitializationError
from idaes.models.unit_models import Flash, Mixer
from idaes.models.properties.activity_coeff_models.BTX_activity_coeff_VLE import (
    BTXParameterBlock,
)

# Critical pressure [Pa], critical temperature [K] and vapor pressure coefficients
BENZENE = (48.9e5, 562.2, -6.98273, 1.33213, -2.62863, -3.33399)
TOLUENE = (41e5, 591.8, -7.28607, 1.38091, -2.83433, -2.79168)
ALPHA, TAU_BT, TAU_TB = 0.3, 0.2, 0.15
# With this critical temperature and tau, the mixture has a minimum-boiling azeotrope at a
# benzene mole fraction of about 0.83
TC_AZEOTROPE, TAU_AZEOTROPE = 575, 0.45

solver_available = get_solver("ipopt_v2").available()
pytestmark = [
    pytest.mark.component,
    pytest.mark.solver,
    pytest.mark.skipif(not solver_available, reason="Solver not available"),
]


def p_sat(data, T):
    Pc, Tc, a, b, c, d = data
    x = 1 - T / Tc
    return Pc * exp((a * x + b * x**1.5 + c * x**3 + d * x**6) / (1 - x))


def gamma(model, x):
    if model == "Ideal":
        return 1, 1
    y = 1 - x
    G_bt, G_tb = exp(-ALPHA * TAU_BT), exp(-ALPHA * TAU_TB)
    return (
        exp(
            y**2
            * (
                TAU_TB * (G_tb / (x + y * G_tb)) ** 2
                + TAU_BT * G_bt / (y + x * G_bt) ** 2
            )
        ),
        exp(
            x**2
            * (
                TAU_BT * (G_bt / (y + x * G_bt)) ** 2
                + TAU_TB * G_tb / (x + y * G_tb) ** 2
            )
        ),
    )


def vapor_fraction(z, T, P=101325, model="Ideal"):
    def bubble_pressure(x):
        g = gamma(model, x)
        return x * g[0] * p_sat(BENZENE, T) + (1 - x) * g[1] * p_sat(TOLUENE, T)

    if P >= bubble_pressure(z):
        return 0
    if P <= p_sat(TOLUENE, T):
        return 1
    x = brentq(lambda x: bubble_pressure(x) - P, 0, 1)
    y = x * gamma(model, x)[0] * p_sat(BENZENE, T) / P
    return min(1, (z - x) / (y - x))


def initialize(state, method):
    if method == "initialize":
        state.initialize()
    else:
        state.default_initializer().initialize(state)


def make_flowsheet(state_vars="FTPz", model="Ideal"):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = BTXParameterBlock(
        activity_coeff_model="NRTL" if model == "azeotrope" else model,
        state_vars=state_vars,
    )
    if model == "azeotrope":
        m.fs.properties.temperature_critical["toluene"] = TC_AZEOTROPE
        m.fs.properties.alpha.fix(ALPHA)
        m.fs.properties.tau.fix(0)
        m.fs.properties.tau["benzene", "toluene"].fix(TAU_AZEOTROPE)
        m.fs.properties.tau["toluene", "benzene"].fix(TAU_AZEOTROPE)
    if model == "NRTL":
        m.fs.properties.alpha.fix(ALPHA)
        m.fs.properties.tau.fix(0)
        m.fs.properties.tau["benzene", "toluene"].fix(TAU_BT)
        m.fs.properties.tau["toluene", "benzene"].fix(TAU_TB)
    if model == "Wilson":
        m.fs.properties.vol_mol_comp["benzene"].fix(89.4e-6)
        m.fs.properties.vol_mol_comp["toluene"].fix(106.8e-6)
        m.fs.properties.tau.fix(0)
        m.fs.properties.tau["benzene", "toluene"].fix(0.5)
        m.fs.properties.tau["toluene", "benzene"].fix(0.4)
    return m


def fix_feed(state, z, T, P, flow=1):
    state.temperature.fix(T)
    state.pressure.fix(P)
    if state.params.config.state_vars == "FTPz":
        state.flow_mol.fix(flow)
        state.mole_frac_comp["benzene"].fix(z)
        state.mole_frac_comp["toluene"].fix(1 - z)
    else:
        state.flow_mol_comp["benzene"].fix(z * flow)
        state.flow_mol_comp["toluene"].fix((1 - z) * flow)


def make_state(z, T, P=101325, state_vars="FTPz", model="Ideal", flow=1):
    m = make_flowsheet(state_vars, model)
    m.fs.state = m.fs.properties.build_state_block(
        [0], defined_state=True, has_phase_equilibrium=True
    )
    fix_feed(m.fs.state[0], z, T, P, flow)
    return m


def phase_flow(state, p):
    if state.params.config.state_vars == "FTPz":
        return value(state.flow_mol_phase[p])
    return value(sum(state.flow_mol_phase_comp[p, j] for j in ("benzene", "toluene")))


def component_flow(state, p, j):
    if state.params.config.state_vars == "FTPz":
        return value(state.flow_mol_phase[p] * state.mole_frac_phase_comp[p, j])
    return value(state.flow_mol_phase_comp[p, j])


def check_state(state, vapor, flow=1, abs_tol=1e-4, z=None, negative_tol=1e-6):
    # Tolerances are relative to the total flow
    assert phase_flow(state, "Vap") / flow == pytest.approx(vapor, abs=abs_tol)
    for p in ("Liq", "Vap"):
        assert phase_flow(state, p) / flow >= -negative_tol
        assert value(
            sum(state.mole_frac_phase_comp[p, j] for j in ("benzene", "toluene"))
        ) == pytest.approx(1, abs=1e-6)
    if z is not None:
        # From the specified feed, not from any constraint
        for j, feed in (("benzene", z), ("toluene", 1 - z)):
            assert (
                component_flow(state, "Vap", j) + component_flow(state, "Liq", j)
            ) / flow == pytest.approx(feed, abs=1e-6)


METHODS = pytest.mark.parametrize("method", ["initialize", "initializer"])
STATE_VARS = pytest.mark.parametrize("state_vars", ["FTPz", "FcTP"])


@METHODS
@pytest.mark.parametrize(
    "z, T",
    [
        (0.3303014009001861, 369.28606730361054),
        (0.32955948445821864, 369.7051705031722),
    ],
)
def test_subcooled(z, T, method):
    m = make_state(z, T)
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], 0, z=z)


@METHODS
@STATE_VARS
@pytest.mark.parametrize(
    # Dew and bubble points are less than eps_2 apart. A relative error of 1e-6 (the
    # solver tolerance) in the fugacities changes the vapor fraction by about 0.1,
    # and a negative flow of 1e-4 changes the equilibrium temperature by 1e-4 K
    "z, T, vapor",
    [(1e-5, 380, 0), (1e-5, 405, 1), (1 - 1e-5, 350, 0), (1 - 1e-5, 375, 1)],
)
def test_near_pure(z, T, vapor, state_vars, method):
    m = make_state(z, T, 130000, state_vars)
    # Phase enthalpies are added in the last step of the initialization
    assert m.fs.state[0].enth_mol_phase is not None
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor, abs_tol=0.1, z=z, negative_tol=1e-4)


@METHODS
@STATE_VARS
@pytest.mark.parametrize(
    "z, T, vapor", [(0, 370, 0), (0, 390, 1), (1, 340, 0), (1, 360, 1)]
)
def test_pure(z, T, vapor, state_vars, method):
    m = make_state(z, T, state_vars=state_vars)
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor, z=z)


@METHODS
@STATE_VARS
@pytest.mark.parametrize("model", ["Ideal", "NRTL"])
@pytest.mark.parametrize("T", [355, 364, 366, 368, 370, 372, 380, 416])
def test_vapor_fraction(T, model, state_vars, method):
    m = make_state(0.5, T, state_vars=state_vars, model=model)
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor_fraction(0.5, T, model=model), z=0.5)


def test_equilibrium_temperature_jump():
    # An estimate of T_dew passes 2*T_bubble - T1 here during initialization
    m = make_state(0.6771760085864343, 416.00213041335616)
    m.fs.state.initialize()
    check_state(m.fs.state[0], 1)


@METHODS
@STATE_VARS
@pytest.mark.parametrize(
    # The equations also have solutions near the azeotrope, with a calculated dew point
    # below the bubble point. Vapor fractions are from an independent flash calculation.
    "z, T, P, vapor",
    [
        (0.7008456539192626, 332.8848163946221, 294671.49762195465, 0),
        (0.785654551450012, 390.0964835885682, 269732.4876449093, 0.115877),
    ],
)
def test_wilson_azeotrope(z, T, P, vapor, state_vars, method):
    m = make_state(z, T, P, state_vars, "Wilson")
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor, abs_tol=1e-3, z=z)


@METHODS
@STATE_VARS
@pytest.mark.parametrize(
    # Single phase between the pure component and azeotrope boiling points
    "z, T, P, vapor",
    [
        (0.7463782741209374, 383.4182126671366, 229389.13901723595, 1),
        (0.781022533277045, 362.10186359706586, 129230.69854463919, 1),
        (0.8807401962716949, 388.8291273605569, 269818.199171731, 1),
        (0.7463782741209374, 375, 229389.13901723595, 0),
    ],
)
def test_azeotrope(z, T, P, vapor, state_vars, method):
    m = make_state(z, T, P, state_vars, "azeotrope")
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor, abs_tol=1e-3, z=z)


@METHODS
@STATE_VARS
@pytest.mark.parametrize("flow", [1e-6, 1e-5])
@pytest.mark.parametrize("T", [360, 368, 385])
def test_small_flow(T, flow, state_vars, method):
    m = make_state(0.5, T, state_vars=state_vars, flow=flow)
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor_fraction(0.5, T), flow, z=0.5)


@METHODS
def test_empty_stream(method):
    m = make_state(0.5, 350, flow=0)
    initialize(m.fs.state, method)
    state = m.fs.state[0]
    for p in ("Liq", "Vap"):
        assert phase_flow(state, p) == pytest.approx(0, abs=1e-6)
        assert value(sum(state.mole_frac_phase_comp[p, :])) == pytest.approx(
            1, abs=1e-6
        )


@METHODS
@STATE_VARS
def test_retry_after_failed_first_solve(state_vars, method):
    m = make_state(0.5, 368, -5, state_vars)
    with pytest.raises((InfeasibleConstraintException, NoSolutionError)):
        initialize(m.fs.state, method)
    m.fs.state[0].pressure.fix(101325)
    initialize(m.fs.state, method)
    check_state(m.fs.state[0], vapor_fraction(0.5, 368), z=0.5)


@STATE_VARS
def test_failed_first_solve_releases_phase_flows(state_vars):
    # InitializerBase.initialize would restore the phase flows in any case
    m = make_state(0.5, 368, -5, state_vars)
    state = m.fs.state[0]
    with pytest.raises(NoSolutionError):
        m.fs.state.default_initializer().initialization_routine(m.fs.state)
    flows = state.flow_mol_phase if state_vars == "FTPz" else state.flow_mol_phase_comp
    assert not any(v.fixed for v in flows.values())


@METHODS
@STATE_VARS
def test_fixed_phase_enthalpy(state_vars, method):
    m = make_state(0.5, 368, state_vars=state_vars)
    state = m.fs.state[0]
    # Calculate the enthalpy of benzene from that of the vapor
    state.enth_mol_phase["Vap"].fix(90000)
    state.eq_enth_mol_phase_comp["Vap", "benzene"].deactivate()
    initialize(m.fs.state, method)
    assert state.enth_mol_phase["Vap"].fixed
    assert value(state.enth_mol_phase["Vap"]) == 90000
    assert value(
        sum(
            state.mole_frac_phase_comp["Vap", j] * state.enth_mol_phase_comp["Vap", j]
            for j in ("benzene", "toluene")
        )
    ) == pytest.approx(90000, rel=1e-6)


@STATE_VARS
@pytest.mark.parametrize(
    "name, index, fixed_value",
    [
        ("enth_mol_phase", "Vap", 90000),
        ("entr_mol_phase", "Liq", -200),
        ("mole_frac_phase_comp", ("Vap", "benzene"), 0.6),
    ],
)
def test_overspecified_keeps_fixed_value(name, index, fixed_value, state_vars):
    m = make_state(0.5, 368, state_vars=state_vars)
    var = getattr(m.fs.state[0], name)[index]
    var.fix(fixed_value)
    with pytest.raises(InitializationError):
        m.fs.state.initialize()
    assert var.fixed
    assert value(var) == fixed_value


@METHODS
def test_flash_azeotrope(method):
    m = make_flowsheet(model="azeotrope")
    m.fs.unit = Flash(property_package=m.fs.properties, ideal_separation=False)
    z, T, P = 0.8823813389933263, 355.0735448662005, 118171.31329001485
    fix_feed(m.fs.unit.control_volume.properties_in[0], z, T + 5, P)
    m.fs.unit.deltaP.fix(0)
    m.fs.unit.vap_outlet.temperature.fix(T)
    initialize(m.fs.unit, method)
    for j, feed in (("benzene", z), ("toluene", 1 - z)):
        product = [
            value(o.flow_mol[0] * o.mole_frac_comp[0, j])
            for o in (m.fs.unit.vap_outlet, m.fs.unit.liq_outlet)
        ]
        assert min(product) >= -1e-6
        assert sum(product) == pytest.approx(feed, abs=1e-6)
    assert value(m.fs.unit.vap_outlet.flow_mol[0]) == pytest.approx(0, abs=1e-2)


@STATE_VARS
@pytest.mark.parametrize("T", [366, 367.9, 368, 368.1, 369, 370])
def test_flash_block_triangularization(T, state_vars):
    # This initializer starts from the values set when the state blocks are constructed
    m = make_flowsheet(state_vars)
    m.fs.unit = Flash(property_package=m.fs.properties, ideal_separation=False)
    fix_feed(m.fs.unit.control_volume.properties_in[0], 0.5, T, 101325)
    m.fs.unit.heat_duty.fix(0)
    m.fs.unit.deltaP.fix(0)
    BlockTriangularizationInitializer().initialize(m.fs.unit)
    state = m.fs.unit.control_volume.properties_out[0]
    assert value(state.temperature) == pytest.approx(T, abs=1e-3)
    check_state(state, vapor_fraction(0.5, T), z=0.5)


@STATE_VARS
def test_construct_supercritical(state_vars):
    # There is no bubble point at the default temperature for the start values
    m = make_flowsheet(state_vars)
    m.fs.properties.temperature_critical["benzene"] = 190
    m.fs.state = m.fs.properties.build_state_block([0], defined_state=True)
    assert value(m.fs.state[0].temperature_bubble) == 298.15


@METHODS
@STATE_VARS
@pytest.mark.parametrize("phase", ["Liq", "Vap"])
def test_single_phase_package(phase, state_vars, method):
    # There are no flash equations, so the first solve is skipped
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = BTXParameterBlock(valid_phase=phase, state_vars=state_vars)
    m.fs.state = m.fs.properties.build_state_block(
        [0], defined_state=True, has_phase_equilibrium=False
    )
    fix_feed(m.fs.state[0], 0.3, 368, 101325)
    initialize(m.fs.state, method)
    for j, feed in (("benzene", 0.3), ("toluene", 0.7)):
        assert component_flow(m.fs.state[0], phase, j) == pytest.approx(feed, rel=1e-6)


def test_mixer_near_pure():
    z = 1e-5
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = BTXParameterBlock()
    m.fs.unit = Mixer(property_package=m.fs.properties)
    for inlet, benzene, T, P in (
        (m.fs.unit.inlet_1, 1 - z, 370, 101325),
        (m.fs.unit.inlet_2, z, 380, 1.3e5),
    ):
        inlet.flow_mol.fix(1)
        inlet.mole_frac_comp[0, "benzene"].fix(benzene)
        inlet.mole_frac_comp[0, "toluene"].fix(1 - benzene)
        inlet.temperature.fix(T)
        inlet.pressure.fix(P)
    m.fs.unit.initialize()
    check_state(m.fs.unit.inlet_1_state[0], 1, abs_tol=1e-2)
    check_state(m.fs.unit.inlet_2_state[0], 0, abs_tol=1e-2)
    T = value(m.fs.unit.mixed_state[0].temperature)
    check_state(m.fs.unit.mixed_state[0], vapor_fraction(0.5, T), 2, 1e-3)
