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
Tests for Flash unit model.
Authors: Jaffer Ghouse, Douglas Allan
"""

from copy import deepcopy
from unittest.mock import MagicMock, patch

import pytest

from pyomo.environ import (
    check_optimal_termination,
    ComponentMap,
    Block,
    ConcreteModel,
    Constraint,
    Expression,
    Param,
    TransformationFactory,
    value,
    units as pyunits,
    Var,
)
from pyomo.common.config import ConfigValue
from pyomo.common.errors import IterationLimitError
from pyomo.network import Arc
from pyomo.opt import SolverResults, TerminationCondition

from idaes.core import (
    Component,
    declare_process_block_class,
    FlowsheetBlock,
    FlowsheetCostingBlockData,
    LiquidPhase,
    MaterialBalanceType,
    EnergyBalanceType,
    MomentumBalanceType,
    PhysicalParameterBlock,
    register_idaes_currency_units,
    SolidPhase,
    StateBlock,
    StateBlockData,
    UnitModelBlockData,
    UnitModelCostingBlock,
    VaporPhase,
)
from idaes.models.unit_models import Product
from idaes.models.unit_models.flash import (
    _outlet_guess,
    EnergySplittingType,
    Flash,
    FlashInitializer,
    FlashScaler,
)
from idaes.models.properties.activity_coeff_models.BTX_activity_coeff_VLE import (
    BTXParameterBlock,
)
from idaes.models.properties import iapws95
from idaes.models.properties.modular_properties import GenericParameterBlock
from idaes.models.properties.modular_properties.eos.ideal import Ideal
from idaes.models.properties.modular_properties.phase_equil import SmoothVLE
from idaes.models.properties.modular_properties.state_definitions import (
    FcTP,
    FpcTP,
    FTPx,
)
from idaes.models.properties.modular_properties.examples.BT_ideal import (
    configuration as BTIdeal_config,
)
from idaes.models.properties.modular_properties.examples.BT_PR import (
    configuration as BT_PR_config,
)
from idaes.core.util.model_statistics import (
    degrees_of_freedom,
    number_variables,
    number_total_constraints,
    number_unused_variables,
)
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.initialization import (
    fix_state_vars,
    propagate_state,
    revert_state_vars,
)
from idaes.core.util.testing import PhysicalParameterTestBlock, initialization_tester
from idaes.core.solvers import get_solver
import idaes.core.util.scaling as iscale
from idaes.core.initialization import (
    BlockTriangularizationInitializer,
    SingleControlVolumeUnitInitializer,
    InitializationStatus,
)
from idaes.core.util import DiagnosticsToolbox
from idaes.core.util.scaling import (
    get_jacobian,
    jacobian_cond,
)

# -----------------------------------------------------------------------------
# Get default solver for testing
solver = get_solver("ipopt_v2")


# -----------------------------------------------------------------------------
@pytest.mark.unit
def test_config():
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)

    m.fs.properties = PhysicalParameterTestBlock()

    m.fs.unit = Flash(property_package=m.fs.properties)

    # Check unit config arguments
    assert len(m.fs.unit.config) == 12
    assert m.fs.unit.config.phase_outlet_map is None

    assert not m.fs.unit.config.dynamic
    assert not m.fs.unit.config.has_holdup
    assert m.fs.unit.config.material_balance_type == MaterialBalanceType.useDefault
    assert m.fs.unit.config.energy_balance_type == EnergyBalanceType.useDefault
    assert m.fs.unit.config.momentum_balance_type == MomentumBalanceType.pressureTotal
    assert m.fs.unit.config.ideal_separation
    assert m.fs.unit.config.has_heat_transfer
    assert m.fs.unit.config.has_pressure_change
    assert m.fs.unit.config.property_package is m.fs.properties
    assert m.fs.unit.config.energy_split_basis == EnergySplittingType.equal_temperature


# -----------------------------------------------------------------------------
def _three_phase_flash(phase_outlet_map, ideal_separation):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = PhysicalParameterTestBlock()
    m.fs.params.Sol = SolidPhase()
    m.fs.unit = Flash(
        property_package=m.fs.params,
        phase_outlet_map=phase_outlet_map,
        ideal_separation=ideal_separation,
    )
    return m


def _assert_zero_split_fractions(flash, excluded):
    assert set(flash.split_fraction_eq) == {(0, o, p) for o, p in excluded}
    for index, con in flash.split_fraction_eq.items():
        assert con.equality is True
        assert value(con.lower) == value(con.upper) == 0
        assert con.body is flash.split.split_fraction[index]


@pytest.mark.unit
def test_three_phase_ideal_routing():
    outlets = {"p1": "gas", "p2": "liquid", "Sol": "crystals"}
    m = _three_phase_flash(outlets, True)
    flash = m.fs.unit
    state = flash.control_volume.properties_out[0]
    for i, (phase, name) in enumerate(outlets.items(), start=1):
        port = getattr(flash, name)
        state.flow_mol_phase_comp[phase, "c1"].set_value(i)
        assert value(port.component_flow_phase[0, phase, "c1"]) == i
        for other in set(outlets) - {phase}:
            assert value(port.component_flow_phase[0, other, "c1"]) < 1e-6
    assert list(flash._get_stream_table_contents()) == [
        "Units",
        "Inlet",
        *outlets.values(),
    ]
    flash.report()


@pytest.mark.unit
def test_three_phase_non_ideal_routing():
    outlets = {"p1": "gas", "p2": "liquid", "Sol": "crystals"}
    m = _three_phase_flash(outlets, False)
    flash = m.fs.unit
    _assert_zero_split_fractions(
        flash,
        [
            ("liquid", "p1"),
            ("crystals", "p1"),
            ("gas", "p2"),
            ("crystals", "p2"),
            ("gas", "Sol"),
            ("liquid", "Sol"),
        ],
    )
    assert list(flash._get_stream_table_contents()) == [
        "Units",
        "Inlet",
        *outlets.values(),
    ]
    flash.report()


@pytest.mark.unit
@pytest.mark.parametrize("ideal", [True, False])
@pytest.mark.parametrize(
    "outlets",
    [
        {"p1": "gas", "p2": "liquid"},
        {"p1": "gas", "p2": "liquid", "foo": "crystals"},
        {"p1": "gas", "p2": "liquid", "Sol": "crystals", "foo": "other"},
    ],
    ids=["incomplete", "unknown_in_place_of_phase", "unknown_extra"],
)
def test_invalid_phase_outlet_map(outlets, ideal):
    with pytest.raises(ConfigurationError, match="every phase"):
        _three_phase_flash(outlets, ideal)


@pytest.mark.unit
@pytest.mark.parametrize(
    "outlet",
    [
        "",
        "_gas",
        "gas-outlet",
        "class",
        [],
        "heat_duty",
        "deltaP",
        "split",
        "split_fraction_eq",
        "control_volume",
        "config",
        "inlet",
        "Inlet",
        "Units",
        "uNiTs",
    ],
)
def test_invalid_phase_outlet_name(outlet):
    with pytest.raises(ConfigurationError, match="phase_outlet_map outlet name"):
        _three_phase_flash({"p1": outlet, "p2": "liquid", "Sol": "crystals"}, True)


@pytest.mark.unit
def test_shared_outlet_rejected_for_ideal_separation():
    outlets = {"p1": "gas", "p2": "slurry", "Sol": "slurry"}
    with pytest.raises(ConfigurationError, match="Cannot perform ideal separation"):
        _three_phase_flash(outlets, True)


@pytest.mark.unit
def test_shared_outlet_merges_phases():
    m = _three_phase_flash({"p1": "gas", "p2": "slurry", "Sol": "slurry"}, False)
    assert list(m.fs.unit.split.outlet_idx) == ["gas", "slurry"]
    _assert_zero_split_fractions(
        m.fs.unit, [("slurry", "p1"), ("gas", "p2"), ("gas", "Sol")]
    )


def _default_outlet_flash(phases, ideal_separation):
    """Flash without phase_outlet_map and one component in each phase."""
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = GenericParameterBlock(
        components={f"{name}_comp": {"type": Component} for name in phases},
        phases={
            name: {
                "type": phase_type,
                "equation_of_state": Ideal,
                "component_list": [f"{name}_comp"],
            }
            for name, phase_type in phases.items()
        },
        base_units={
            "time": pyunits.s,
            "length": pyunits.m,
            "mass": pyunits.kg,
            "amount": pyunits.mol,
            "temperature": pyunits.K,
        },
        state_definition=FpcTP,
        state_bounds={
            "flow_mol_phase_comp": (0, 1, 100, pyunits.mol / pyunits.s),
            "temperature": (273.15, 300, 500, pyunits.K),
            "pressure": (5e4, 1e5, 1e6, pyunits.Pa),
        },
        pressure_ref=(1e5, pyunits.Pa),
        temperature_ref=(300, pyunits.K),
    )
    m.fs.unit = Flash(
        property_package=m.fs.params,
        ideal_separation=ideal_separation,
        energy_balance_type=EnergyBalanceType.none,
    )
    return m


@pytest.mark.unit
@pytest.mark.parametrize("ideal", [True, False])
def test_solid_without_vapor_requires_phase_outlet_map(ideal):
    with pytest.raises(ConfigurationError, match="Set phase_outlet_map"):
        _default_outlet_flash({"Liq": LiquidPhase, "Sol": SolidPhase}, ideal)


@pytest.mark.unit
@pytest.mark.iapws
@pytest.mark.skipif(not iapws95.iapws95_available(), reason="IAPWS not available")
@pytest.mark.parametrize("presentation", ["MIX", "L", "G"])
def test_default_outlet_without_phase_rejected(presentation):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = iapws95.Iapws95ParameterBlock(
        phase_presentation=iapws95.PhaseType[presentation]
    )
    with pytest.raises(ConfigurationError, match="do not supply both default outlets"):
        m.fs.unit = Flash(property_package=m.fs.params, ideal_separation=False)


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize(
    "phases",
    [
        {"Liq": LiquidPhase, "Vap": VaporPhase, "Sol": SolidPhase},
        {"Vap": VaporPhase, "Sol": SolidPhase},
    ],
    ids=["liquid_vapor_solid", "vapor_solid"],
)
def test_default_outlets_solid_balance(phases):
    m = _default_outlet_flash(phases, False)
    flash = m.fs.unit
    feed = {name: i for i, name in enumerate(phases, start=2)}
    for name, flow in feed.items():
        flash.inlet.flow_mol_phase_comp[0, name, f"{name}_comp"].fix(flow)
    flash.inlet.temperature.fix(350)
    flash.inlet.pressure.fix(1e5)
    flash.control_volume.properties_out[0].temperature.fix(350)
    flash.deltaP.fix(0)

    assert degrees_of_freedom(m) == 0
    assert check_optimal_termination(solver.solve(m))

    for name, flow in feed.items():
        to_vapor = flow if name == "Vap" else 0
        for port, expected in (
            (flash.vap_outlet, to_vapor),
            (flash.liq_outlet, flow - to_vapor),
        ):
            assert value(
                port.flow_mol_phase_comp[0, name, f"{name}_comp"]
            ) == pytest.approx(expected, abs=1e-6)


_TWO_LIQUIDS = {"aq": (LiquidPhase, ["A", "B"]), "org": (LiquidPhase, ["B"])}


def _component_state_params(phases, state_definition, flow_name):
    """Property parameters for components A and B with a chosen state definition."""
    return GenericParameterBlock(
        components={"A": {"type": Component}, "B": {"type": Component}},
        phases={
            name: {
                "type": phase_type,
                "equation_of_state": Ideal,
                "component_list": component_list,
            }
            for name, (phase_type, component_list) in phases.items()
        },
        base_units={
            "time": pyunits.s,
            "length": pyunits.m,
            "mass": pyunits.kg,
            "amount": pyunits.mol,
            "temperature": pyunits.K,
        },
        state_definition=state_definition,
        state_bounds={
            flow_name: (0, 1, 100, pyunits.mol / pyunits.s),
            "temperature": (273.15, 300, 500, pyunits.K),
            "pressure": (5e4, 1e5, 1e6, pyunits.Pa),
        },
        pressure_ref=(1e5, pyunits.Pa),
        temperature_ref=(300, pyunits.K),
    )


def _component_state_flash(phases, state_definition, flow_name, phase_outlet_map=None):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = _component_state_params(phases, state_definition, flow_name)
    m.fs.unit = Flash(
        property_package=m.fs.params,
        phase_outlet_map=phase_outlet_map,
        energy_balance_type=EnergyBalanceType.none,
    )
    return m


@pytest.mark.unit
@pytest.mark.parametrize(
    "state_definition, flow_name", [(FcTP, "flow_mol_comp"), (FTPx, "flow_mol")]
)
@pytest.mark.parametrize("phase_type", [LiquidPhase, VaporPhase])
def test_ideal_shared_default_outlet_rejected(phase_type, state_definition, flow_name):
    phases = {"p1": (phase_type, ["A", "B"]), "p2": (phase_type, ["B"])}
    with pytest.raises(ConfigurationError, match="Set phase_outlet_map"):
        _component_state_flash(phases, state_definition, flow_name)


@pytest.mark.unit
def test_ideal_shared_default_outlet_with_phase_flows():
    m = _component_state_flash(_TWO_LIQUIDS, FpcTP, "flow_mol_phase_comp")
    state = m.fs.unit.control_volume.properties_out[0]
    liquid = m.fs.unit.liq_outlet.flow_mol_phase_comp
    for i, (p, j) in enumerate([("aq", "A"), ("aq", "B"), ("org", "B")], start=1):
        state.flow_mol_phase_comp[p, j].set_value(i)
        assert value(liquid[0, p, j]) == i


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
def test_two_liquid_outlet_map_balance_with_connected_units():
    m = _component_state_flash(
        _TWO_LIQUIDS, FcTP, "flow_mol_comp", {"aq": "raffinate", "org": "extract"}
    )
    flash = m.fs.unit
    m.fs.single = _component_state_params(
        {"Liq": (LiquidPhase, ["A", "B"])}, FcTP, "flow_mol_comp"
    )
    for name in ("raffinate", "extract"):
        product = Product(property_package=m.fs.single)
        m.fs.add_component(f"{name}_product", product)
        arc = Arc(source=getattr(flash, name), destination=product.inlet)
        m.fs.add_component(f"{name}_arc", arc)
    TransformationFactory("network.expand_arcs").apply_to(m)

    flash.inlet.flow_mol_comp[0, "A"].fix(7.5)
    flash.inlet.flow_mol_comp[0, "B"].fix(2.5)
    flash.inlet.temperature.fix(350)
    flash.inlet.pressure.fix(1e5)
    flash.deltaP.fix(0)
    flash.control_volume.properties_out[0].temperature.fix(350)
    # The property package leaves the distribution of B between liquids free.
    flash.control_volume.properties_in[0].flow_mol_phase["org"].fix(2)
    flash.control_volume.properties_out[0].flow_mol_phase["org"].fix(2)

    assert degrees_of_freedom(m) == 0
    assert check_optimal_termination(solver.solve(m))

    for name, expected in (
        ("raffinate", {"A": 7.5, "B": 0.5}),
        ("extract", {"A": 0, "B": 2}),
    ):
        inlet = getattr(m.fs, f"{name}_product").inlet
        for j, flow in expected.items():
            assert value(inlet.flow_mol_comp[0, j]) == pytest.approx(flow, abs=1e-6)


@declare_process_block_class("SaltParameterBlock")
class SaltParameterData(PhysicalParameterBlock):
    """Isothermal brine and salt with 25% of the salt in the solid phase."""

    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare("isobaric", ConfigValue(domain=bool))

    def build(self):
        super().build()
        self._state_block_class = SaltStateBlock
        self.Liq = LiquidPhase()
        self.Sol = SolidPhase()
        self.water = Component()
        self.salt = Component()

    @classmethod
    def define_metadata(cls, obj):
        obj.add_default_units(
            {
                "time": pyunits.s,
                "length": pyunits.m,
                "mass": pyunits.kg,
                "amount": pyunits.mol,
                "temperature": pyunits.K,
            }
        )


class _SaltStateBlock(StateBlock):
    def initialize(self, state_vars_fixed=False, hold_state=False, **kwargs):
        if not state_vars_fixed:
            flags = fix_state_vars(self)
            if hold_state:
                return flags
            self.release_state(flags)

    def release_state(self, flags, **kwargs):
        revert_state_vars(self, flags)


@declare_process_block_class("SaltStateBlock", block_class=_SaltStateBlock)
class SaltStateData(StateBlockData):
    def build(self):
        super().build()
        self.flow_mol_comp = Var(
            self.params.component_list, initialize=1, units=pyunits.mol / pyunits.s
        )
        if self.params.config.isobaric:
            # As an Expression of a Param, pressure still has no variables.
            self.pressure_param = Param(initialize=1e5, units=pyunits.Pa)
            self.pressure = Expression(expr=self.pressure_param)
        else:
            self.pressure = Var(initialize=1e5, units=pyunits.Pa)

        solid_fraction = {"water": 0, "salt": 0.25}

        @self.Expression(self.params.phase_list, self.params.component_list)
        def flow_mol_phase_comp(b, p, j):
            fraction = solid_fraction[j] if p == "Sol" else 1 - solid_fraction[j]
            return fraction * b.flow_mol_comp[j]

    def get_material_flow_terms(self, p, j):
        return self.flow_mol_phase_comp[p, j]

    def default_material_balance_type(self):
        return MaterialBalanceType.componentTotal

    def define_state_vars(self):
        state_vars = {"flow_mol_comp": self.flow_mol_comp}
        if not self.params.config.isobaric:
            state_vars["pressure"] = self.pressure
        return state_vars


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize("ideal", [True, False])
@pytest.mark.parametrize("isobaric", [True, False])
def test_no_momentum_balance_with_connected_units(isobaric, ideal):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.params = SaltParameterBlock(isobaric=isobaric)
    outlets = {"Liq": "brine", "Sol": "crystals"}
    m.fs.unit = Flash(
        property_package=m.fs.params,
        phase_outlet_map=outlets,
        ideal_separation=ideal,
        energy_balance_type=EnergyBalanceType.none,
        energy_split_basis=EnergySplittingType.none,
        momentum_balance_type=MomentumBalanceType.none,
    )
    flash = m.fs.unit
    for name in outlets.values():
        product = Product(property_package=m.fs.params)
        m.fs.add_component(f"{name}_product", product)
        arc = Arc(source=getattr(flash, name), destination=product.inlet)
        m.fs.add_component(f"{name}_arc", arc)
    TransformationFactory("network.expand_arcs").apply_to(m)

    # Only outlet pressure variables need equalities to close the model.
    equalities = getattr(flash.split, "pressure_equality_eqn", {})
    assert len(equalities) == (0 if ideal or isobaric else 2)

    flash.inlet.flow_mol_comp[0, "water"].fix(10)
    flash.inlet.flow_mol_comp[0, "salt"].fix(4)
    if not isobaric:
        flash.inlet.pressure.fix(1e5)
        flash.control_volume.properties_out[0].pressure.fix(2e5)
    assert degrees_of_freedom(m) == 0

    flash.initialize()
    for name in outlets.values():
        propagate_state(getattr(m.fs, f"{name}_arc"))
        getattr(m.fs, f"{name}_product").initialize()
    assert check_optimal_termination(solver.solve(m))

    for name, expected in (
        ("brine", {"water": 10, "salt": 3}),
        ("crystals", {"water": 0, "salt": 1}),
    ):
        state = getattr(m.fs, f"{name}_product").properties[0]
        for j, flow in expected.items():
            assert value(state.flow_mol_comp[j]) == pytest.approx(flow, abs=1e-6)
        assert value(state.pressure) == pytest.approx(1e5 if isobaric else 2e5)


def _benzene_toluene_flash(cubic, ideal, momentum_balance=None):
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    if cubic:
        m.fs.params = GenericParameterBlock(**BT_PR_config)
    else:
        m.fs.params = BTXParameterBlock(
            valid_phase=("Liq", "Vap"),
            activity_coeff_model="Ideal",
            state_vars="FTPz",
        )
    momentum_balance = momentum_balance or MomentumBalanceType.pressureTotal
    m.fs.unit = Flash(
        property_package=m.fs.params,
        ideal_separation=ideal,
        momentum_balance_type=momentum_balance,
    )
    m.fs.unit.inlet.flow_mol.fix(1)
    m.fs.unit.inlet.mole_frac_comp.fix(0.5)
    m.fs.unit.inlet.temperature.fix(368)
    m.fs.unit.inlet.pressure.fix(101325)
    m.fs.unit.heat_duty.fix(0)
    if momentum_balance == MomentumBalanceType.none:
        m.fs.unit.control_volume.properties_out[0].pressure.fix(101325)
    else:
        m.fs.unit.deltaP.fix(0)
    return m


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize(
    "momentum_balance", [MomentumBalanceType.none, MomentumBalanceType.pressureTotal]
)
@pytest.mark.parametrize("cubic", [True, False])
def test_initialize_non_ideal_separation(cubic, momentum_balance, legacy):
    m = _benzene_toluene_flash(cubic, False, momentum_balance)
    if legacy:
        m.fs.unit.initialize()
    else:
        m.fs.unit.default_initializer().initialize(m.fs.unit)
    assert degrees_of_freedom(m) == 0
    assert check_optimal_termination(solver.solve(m))

    # Splitting a phase into its own stream should not change it
    ideal = _benzene_toluene_flash(cubic, True, momentum_balance)
    ideal.fs.unit.initialize()
    assert check_optimal_termination(solver.solve(ideal))
    for name in ("vap_outlet", "liq_outlet"):
        expected = getattr(ideal.fs.unit, name)
        assert 0.3 < value(expected.flow_mol[0]) < 0.7
        for var, member in getattr(m.fs.unit, name).vars.items():
            for k, v in member.items():
                assert value(v) == pytest.approx(value(expected.vars[var][k]), rel=1e-5)


@pytest.mark.unit
def test_estimate_separator_outlets():
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    mixed = flash.control_volume.properties_out[0]
    mixed.temperature.set_value(360)
    mixed.pressure.set_value(1e5)
    mixed.flow_mol_phase["Vap"].set_value(-1e-9)
    mixed.flow_mol_phase["Liq"].set_value(2)
    mixed.mole_frac_phase_comp["Liq", "benzene"].set_value(0.4)
    mixed.mole_frac_phase_comp["Liq", "toluene"].set_value(0.6)
    flash.split.Liq_state[0].temperature.fix(355)

    assert flash.estimate_separator_outlets() == [
        flash.split.Vap_state,
        flash.split.Liq_state,
    ]
    assert value(flash.split.Vap_state[0].flow_mol) == 1e-8
    liquid = flash.split.Liq_state[0]
    assert value(liquid.flow_mol) == 2
    assert value(liquid.mole_frac_comp["benzene"]) == 0.4
    assert value(liquid.mole_frac_comp["toluene"]) == 0.6
    assert value(liquid.temperature) == 355
    assert value(liquid.pressure) == 1e5

    ideal = _benzene_toluene_flash(cubic=False, ideal=True)
    assert ideal.fs.unit.estimate_separator_outlets() == []


@pytest.mark.unit
def test_estimate_separator_outlets_missing_property():
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    with patch(
        "idaes.models.unit_models.flash._outlet_guess", return_value=None
    ) as guess:
        assert m.fs.unit.estimate_separator_outlets() == []
    guess.assert_called()


@pytest.mark.unit
def test_outlet_guess():
    mixed = Block(concrete=True)
    mixed.mole_frac_phase_comp = Var(
        [("Liq", "a"), ("Liq", "b"), ("Sol", "b")],
        initialize={("Liq", "a"): 0.25, ("Liq", "b"): 0.75, ("Sol", "b"): 1},
    )
    shared = ["Liq", "Sol"]

    # Cannot average without phase flows, or if there is no flow
    assert _outlet_guess(mixed, "mole_frac_comp", "a", shared) is None
    mixed.flow_mol_phase = Var(["Liq", "Sol", "Vap"], initialize=0)
    assert _outlet_guess(mixed, "mole_frac_comp", "a", shared) is None

    mixed.flow_mol_phase["Liq"].set_value(3)
    mixed.flow_mol_phase["Sol"].set_value(1)
    mixed.flow_mol_phase["Vap"].set_value(5)
    assert _outlet_guess(mixed, "flow_mol", None, shared) == 4
    assert _outlet_guess(mixed, "mole_frac_comp", "a", shared) == 0.1875
    assert _outlet_guess(mixed, "mole_frac_comp", "b", shared) == 0.8125
    assert _outlet_guess(mixed, "flow_mol_phase", "Liq", shared) == 3
    assert _outlet_guess(mixed, "flow_mol_phase", "Vap", shared) == 1e-8
    assert _outlet_guess(mixed, "mole_frac_phase_comp", ("Liq", "a"), ["Sol"]) == 0.25

    # Missing properties should not be constructed
    assert _outlet_guess(mixed, "enth_mol", None, ["Liq"]) is None


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize("method", ["legacy", "default", "always_estimate"])
@pytest.mark.parametrize(
    "legacy_package, feed_temperature", [(False, 350), (True, 350), (True, 385)]
)
def test_initialize_fixed_outlet_temperature(legacy_package, feed_temperature, method):
    # The feed is a subcooled liquid or superheated vapor, but there are two phases
    # at the outlet temperature
    if legacy_package:
        m = _benzene_toluene_flash(cubic=False, ideal=False)
    else:
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.params = GenericParameterBlock(**BTIdeal_config)
        m.fs.unit = Flash(property_package=m.fs.params, ideal_separation=False)
        m.fs.unit.inlet.flow_mol.fix(1)
        m.fs.unit.inlet.mole_frac_comp.fix(0.5)
        m.fs.unit.inlet.pressure.fix(101325)
        m.fs.unit.deltaP.fix(0)
    m.fs.unit.inlet.temperature.fix(feed_temperature)
    m.fs.unit.heat_duty.unfix()
    m.fs.unit.vap_outlet.temperature.fix(368)
    assert degrees_of_freedom(m) == 0

    if method == "legacy":
        m.fs.unit.initialize()
    else:
        initializer = m.fs.unit.default_initializer(
            always_estimate_states=method == "always_estimate"
        )
        initializer.initialize(m.fs.unit)
        assert initializer.config.always_estimate_states == (
            method == "always_estimate"
        )

    assert degrees_of_freedom(m) == 0
    assert value(m.fs.unit.vap_outlet.flow_mol[0]) == pytest.approx(0.39612, rel=1e-4)
    assert value(m.fs.unit.vap_outlet.mole_frac_comp[0, "benzene"]) == pytest.approx(
        0.63398, rel=1e-4
    )
    assert value(m.fs.unit.liq_outlet.temperature[0]) == pytest.approx(368, rel=1e-6)


@pytest.mark.unit
def test_estimate_outlet_temperature():
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    mixed = flash.control_volume.properties_out[0].temperature
    mixed.set_value(360)
    assert flash.estimate_outlet_temperature() == []

    flash.liq_outlet.temperature.fix(368)
    assert flash.estimate_outlet_temperature() == [mixed]
    assert value(mixed) == 368
    assert not mixed.fixed

    mixed.fix(365)
    assert flash.estimate_outlet_temperature() == []
    assert value(mixed) == 365

    # Outlet temperatures are not equal with other energy splitting types
    mixed.unfix()
    flash.config.energy_split_basis = EnergySplittingType.enthalpy_split
    assert flash.estimate_outlet_temperature() == []

    ideal = _benzene_toluene_flash(cubic=False, ideal=True).fs.unit
    assert ideal.estimate_outlet_temperature() == []


@declare_process_block_class("ConstantCosting")
class ConstantCostingData(FlowsheetCostingBlockData):
    def build_global_params(self):
        register_idaes_currency_units()
        self.base_currency = pyunits.USD_2018
        self.base_period = pyunits.year

    def build_process_costs(self):
        pass

    def initialize_build(self):
        pass


def _add_costing(m):
    def constant_cost(blk):
        blk.capital_cost = Var(initialize=1, units=pyunits.USD_2018)
        blk.capital_cost_eq = Constraint(
            expr=blk.capital_cost == 1000 * pyunits.USD_2018
        )

    m.fs.costing = ConstantCosting()
    m.fs.unit.costing = UnitModelCostingBlock(
        flowsheet_costing_block=m.fs.costing, costing_method=constant_cost
    )
    m.fs.unit.initialization_order.append(m.fs.unit.costing)


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize(
    "solver_name, always_estimate, feed, benzene, outlet, heat_duty",
    [
        (
            "ipopt",
            False,
            438.6153003776807,
            0.24347576979221425,
            350.3124829033438,
            -46031.97,
        ),
        (
            "ipopt_v2",
            True,
            428.5196955600072,
            0.5995507453885485,
            348.9838003440585,
            -42509.44,
        ),
    ],
)
def test_initialize_no_vapor_with_costing(
    solver_name, always_estimate, feed, benzene, outlet, heat_duty
):
    # The outlet is a subcooled liquid. The Jacobian is close to singular without any
    # vapor, so solving again with costing may fail from a converged point.
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    flash.inlet.temperature.fix(feed)
    flash.inlet.mole_frac_comp[0, "benzene"].fix(benzene)
    flash.inlet.mole_frac_comp[0, "toluene"].fix(1 - benzene)
    flash.heat_duty.unfix()
    flash.vap_outlet.temperature.fix(outlet)
    _add_costing(m)
    assert degrees_of_freedom(m) == 0

    initializer = flash.default_initializer(
        solver=solver_name, always_estimate_states=always_estimate
    )
    initializer.add_submodel_initializer(
        flash.costing, BlockTriangularizationInitializer()
    )
    initializer.initialize(flash)

    liquid = flash.split.Liq_state[0]
    assert value(liquid.temperature_bubble) > outlet + 10
    assert abs(value(flash.vap_outlet.flow_mol[0])) < 1e-5
    assert value(flash.liq_outlet.flow_mol[0]) == pytest.approx(1, abs=1e-5)
    for j in ("benzene", "toluene"):
        assert value(liquid.mole_frac_comp[j]) == pytest.approx(
            value(flash.inlet.mole_frac_comp[0, j]), abs=1e-5
        )
    assert value(flash.control_volume.enthalpy_balances[0].body) == pytest.approx(
        0, abs=0.01
    )
    assert value(flash.heat_duty[0]) == pytest.approx(heat_duty, rel=1e-5)
    assert flash.costing.capital_cost_eq.active
    assert value(flash.costing.capital_cost) == pytest.approx(1000)


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
def test_initialize_failure_restores_model():
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    # Initializing an outlet with this fixed leaves too few degrees of freedom
    m.fs.unit.split.Vap_state[0].flow_mol_phase["Vap"].fix(0.4)
    m.fs.unit.heat_duty.unfix()

    def model_state():
        return {v.name: (v.fixed, v.value) for v in m.component_data_objects(Var)}, {
            c.name: c.active for c in m.component_data_objects(Constraint)
        }

    # Bounds should stay linked to parameters
    m.max_temperature = Param(initialize=400, mutable=True, units=pyunits.K)
    m.fs.unit.vap_outlet.temperature[0].setub(m.max_temperature)
    start = model_state()
    with patch.object(
        UnitModelBlockData, "initialize_build", side_effect=InitializationError
    ):
        with pytest.raises(InitializationError, match="Vap_state"):
            m.fs.unit.initialize()
    assert model_state() == start
    m.max_temperature.set_value(369)
    assert m.fs.unit.vap_outlet.temperature[0].ub == 369


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
def test_initialize_unreachable_heat_duty():
    # This would need an outlet temperature above the upper bound
    m = _benzene_toluene_flash(cubic=True, ideal=False)
    m.fs.unit.heat_duty.fix(1e6)
    start = {v.name: (v.fixed, v.value) for v in m.component_data_objects(Var)}
    with pytest.raises(InitializationError, match="fs.unit failed to initialize"):
        m.fs.unit.initialize()
    end = {v.name: (v.fixed, v.value) for v in m.component_data_objects(Var)}
    assert end == start


def _solver_results(optimal):
    results = SolverResults()
    results.solver.termination_condition = (
        TerminationCondition.optimal if optimal else TerminationCondition.infeasible
    )
    return results


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize(
    "feed, benzene, heat_duty, outlet, vapor",
    [
        (416.0384063464876, 0.6771410369270869, -11585.210781974765, None, 0.82840),
        (327.19608093425916, 0.05091488500973499, 26767.053869162817, None, 0.51235),
        (386.7361306457413, 0.856785574434351, None, 375.4963492113443, 1),
    ],
)
def test_initialize_repeats_control_volume(feed, benzene, heat_duty, outlet, vapor):
    # These converge if the control volume is initialized again before the last solve
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    flash.inlet.temperature.fix(feed)
    flash.inlet.mole_frac_comp[0, "benzene"].fix(benzene)
    flash.inlet.mole_frac_comp[0, "toluene"].fix(1 - benzene)
    if outlet is None:
        flash.heat_duty.fix(heat_duty)
    else:
        flash.heat_duty.unfix()
        flash.vap_outlet.temperature.fix(outlet)
    assert degrees_of_freedom(m) == 0

    flash.initialize()

    assert degrees_of_freedom(m) == 0
    assert value(flash.vap_outlet.flow_mol[0]) == pytest.approx(vapor, abs=1e-4)
    assert value(flash.liq_outlet.flow_mol[0]) == pytest.approx(1 - vapor, abs=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize(
    "general, direct, attempts, error",
    [
        ([None], None, 1, None),
        ([InitializationError, None], None, 2, None),
        ([ValueError, ValueError], True, 3, None),
        ([InitializationError, InitializationError], False, 3, InitializationError),
        ([InitializationError, InitializationError], ValueError, 3, ValueError),
        # Unexpected errors are not hidden by trying again
        ([InitializationError, RuntimeError], None, 2, RuntimeError),
    ],
)
def test_initialize_attempts(general, direct, attempts, error):
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    flash.heat_duty.unfix()
    flash.heat_duty[0].set_value(5)
    flash.vap_outlet.temperature.fix(370)
    mixed = flash.control_volume.properties_out[0].temperature
    mixed.set_value(360)
    flash.control_volume.release_state = MagicMock()
    flash.estimate_separator_outlets = MagicMock(return_value=[])

    # Record the start of each attempt, then change it
    starts = []

    def initialize_control_volume(**kwargs):
        starts.append((value(flash.heat_duty[0]), value(mixed), mixed.fixed))
        flash.heat_duty[0].fix(1000)

    flash.control_volume.initialize = initialize_control_volume
    outcomes = list(general)

    def routine(self, **kwargs):
        if len(outcomes) == len(general):
            initialize_control_volume()
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    direct_solver = MagicMock()
    if direct is ValueError:
        direct_solver.solve.side_effect = ValueError
    else:
        direct_solver.solve.return_value = _solver_results(direct)

    with patch.object(UnitModelBlockData, "initialize_build", routine), patch(
        "idaes.models.unit_models.flash.get_solver", return_value=direct_solver
    ):
        if error is None:
            flash.initialize()
        else:
            with pytest.raises(error):
                flash.initialize()

    # Only the last attempt uses the fixed outlet temperature
    assert starts == [(5, 360, False), (5, 360, False), (5, 370, True)][:attempts]
    assert outcomes == []
    assert direct_solver.solve.call_count == (attempts == 3)
    assert not mixed.fixed
    if error is not None:
        assert value(flash.heat_duty[0]) == 5
        assert value(mixed) == 360
        assert not flash.heat_duty[0].fixed


@pytest.mark.solver
@pytest.mark.skipif(solver is None, reason="Solver not available")
@pytest.mark.component
@pytest.mark.parametrize("submodels", ["solve", "skip", "fail"])
@pytest.mark.parametrize("first", [False, ValueError])
def test_initializer_retry(submodels, first):
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    flash.heat_duty.unfix()
    # Bounds should stay linked to parameters
    m.max_temperature = Param(initialize=400, mutable=True, units=pyunits.K)
    flash.vap_outlet.temperature[0].setub(m.max_temperature)
    initializer = FlashInitializer(always_estimate_states=True)
    if submodels == "skip":
        initializer.get_submodel_initializer = lambda submodel: None
    elif submodels == "fail":
        # Leaves too few degrees of freedom when the outlet state is fixed
        flash.split.Vap_state[0].flow_mol_phase["Vap"].fix(0.4)

    # Replace the general routine, recording the starting point of each attempt
    outcomes = [first, True]
    starts = []

    def routine(self, model, copy_inlet_state=False):
        starts.append((model.heat_duty[0].value, self.config.always_estimate_states))
        model.heat_duty[0].set_value(1000)
        outcome = outcomes.pop(0)
        if outcome is ValueError:
            raise ValueError
        return _solver_results(outcome)

    start = (flash.heat_duty[0].value, True)
    with patch.object(
        SingleControlVolumeUnitInitializer, "initialize_main_model", routine
    ):
        if submodels == "fail":
            with pytest.raises(InitializationError, match="Vap_state"):
                initializer.initialization_routine(flash)
            assert starts == [start]
        else:
            assert check_optimal_termination(initializer.initialization_routine(flash))
            assert starts == [start, (start[0], False)]

    assert initializer.config.always_estimate_states
    m.max_temperature.set_value(369)
    assert flash.vap_outlet.temperature[0].ub == 369


@pytest.mark.unit
@pytest.mark.parametrize(
    "plugin_results, full_results, attempts",
    [
        ([None], [True], 1),
        ([None, None], [False, True], 2),
        ([IterationLimitError, None], [True], 2),
        ([InitializationError, None], [True], 2),
    ],
)
def test_initializer_includes_plugins_in_each_attempt(
    plugin_results, full_results, attempts
):
    # Solving with plug-ins may recover if the main model does not converge, so
    # this should not be replaced by estimates of the outlet states
    m = _benzene_toluene_flash(cubic=False, ideal=False)
    flash = m.fs.unit
    _add_costing(m)
    plugin = MagicMock()
    plugin.plugin_initialize.side_effect = plugin_results
    initializer = FlashInitializer()
    initializer.initialize_control_volume = MagicMock()
    initializer.add_submodel_initializer(flash.costing, plugin)
    initializer.get_submodel_initializer = initializer.submodel_initializers.get

    with patch.object(
        SingleControlVolumeUnitInitializer,
        "initialize_main_model",
        return_value=_solver_results(False),
    ) as main, patch.object(
        SingleControlVolumeUnitInitializer,
        "solve_full_model",
        side_effect=[_solver_results(r) for r in full_results],
    ):
        assert check_optimal_termination(initializer.initialization_routine(flash))
    assert main.call_count == attempts
    assert plugin.plugin_initialize.call_count == attempts


@pytest.mark.unit
def test_initializer_does_not_retry_ideal_separation():
    flash = _benzene_toluene_flash(cubic=False, ideal=True).fs.unit
    with patch.object(
        SingleControlVolumeUnitInitializer,
        "initialization_routine",
        side_effect=InitializationError,
    ) as routine:
        with pytest.raises(InitializationError):
            FlashInitializer().initialization_routine(flash)
    routine.assert_called_once()


@pytest.mark.unit
def test_legacy_scaling():
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = PhysicalParameterTestBlock()
    m.fs.unit = Flash(property_package=m.fs.properties)
    iscale.calculate_scaling_factors(m)


@pytest.mark.unit
def test_scaler_object():
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = PhysicalParameterTestBlock()
    m.fs.unit = Flash(property_package=m.fs.properties)

    assert m.fs.unit.default_scaler is FlashScaler

    scaler_obj = m.fs.unit.default_scaler()
    scaler_obj.scale_model(m.fs.unit)

    assert m.fs.unit.control_volume.properties_in[0].variables_scaled
    assert m.fs.unit.control_volume.properties_in[0].constraints_scaled

    assert m.fs.unit.control_volume.properties_out[0].variables_scaled
    assert m.fs.unit.control_volume.properties_out[0].constraints_scaled


# -----------------------------------------------------------------------------
class TestBTXIdeal(object):
    @pytest.fixture(scope="class")
    def btx(self):
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)

        m.fs.properties = BTXParameterBlock(
            valid_phase=("Liq", "Vap"), activity_coeff_model="Ideal"
        )

        m.fs.unit = Flash(property_package=m.fs.properties)

        m.fs.unit.inlet.flow_mol.fix(1)
        m.fs.unit.inlet.temperature.fix(368)
        m.fs.unit.inlet.pressure.fix(101325)
        m.fs.unit.inlet.mole_frac_comp[0, "benzene"].fix(0.5)
        m.fs.unit.inlet.mole_frac_comp[0, "toluene"].fix(0.5)

        m.fs.unit.heat_duty.fix(0)
        m.fs.unit.deltaP.fix(0)

        # Legacy property package, does not bound many variables which triggers
        # warnings for potential evaluation errors.
        # Fixing property package is out of scope for now.
        m.fs.unit.control_volume.properties_in[0.0].temperature_bubble.setlb(300)
        m.fs.unit.control_volume.properties_in[0.0].temperature_bubble.setub(550)
        m.fs.unit.control_volume.properties_in[0.0].temperature_dew.setlb(300)
        m.fs.unit.control_volume.properties_in[0.0].temperature_dew.setub(550)
        m.fs.unit.control_volume.properties_in[0.0]._temperature_equilibrium.setlb(300)
        m.fs.unit.control_volume.properties_in[0.0]._temperature_equilibrium.setub(550)
        m.fs.unit.control_volume.properties_in[0.0].pressure_sat_comp.setlb(1e4)
        m.fs.unit.control_volume.properties_in[0.0].pressure_sat_comp.setub(5e6)

        m.fs.unit.control_volume.properties_out[0.0].temperature_bubble.setlb(300)
        m.fs.unit.control_volume.properties_out[0.0].temperature_bubble.setub(550)
        m.fs.unit.control_volume.properties_out[0.0].temperature_dew.setlb(300)
        m.fs.unit.control_volume.properties_out[0.0].temperature_dew.setub(550)
        m.fs.unit.control_volume.properties_out[0.0]._temperature_equilibrium.setlb(300)
        m.fs.unit.control_volume.properties_out[0.0]._temperature_equilibrium.setub(550)
        m.fs.unit.control_volume.properties_out[0.0].pressure_sat_comp.setlb(1e4)
        m.fs.unit.control_volume.properties_out[0.0].pressure_sat_comp.setub(5e6)

        return m

    @pytest.mark.build
    @pytest.mark.unit
    def test_build(self, btx):
        assert hasattr(btx.fs.unit.inlet, "flow_mol")
        assert hasattr(btx.fs.unit.inlet, "mole_frac_comp")
        assert hasattr(btx.fs.unit.inlet, "temperature")
        assert hasattr(btx.fs.unit.inlet, "pressure")

        assert hasattr(btx.fs.unit, "vap_outlet")
        assert len(btx.fs.unit.vap_outlet.vars) == 4
        assert hasattr(btx.fs.unit.vap_outlet, "flow_mol")
        assert hasattr(btx.fs.unit.vap_outlet, "mole_frac_comp")
        assert hasattr(btx.fs.unit.vap_outlet, "temperature")
        assert hasattr(btx.fs.unit.vap_outlet, "pressure")

        assert hasattr(btx.fs.unit, "liq_outlet")
        assert len(btx.fs.unit.liq_outlet.vars) == 4
        assert hasattr(btx.fs.unit.liq_outlet, "flow_mol")
        assert hasattr(btx.fs.unit.liq_outlet, "mole_frac_comp")
        assert hasattr(btx.fs.unit.liq_outlet, "temperature")
        assert hasattr(btx.fs.unit.liq_outlet, "pressure")

        assert hasattr(btx.fs.unit, "split")
        assert hasattr(btx.fs.unit, "heat_duty")
        assert hasattr(btx.fs.unit, "deltaP")

        assert number_variables(btx) == 48
        assert number_total_constraints(btx) == 41
        assert number_unused_variables(btx) == 0

    @pytest.mark.component
    def test_structural_issues(self, btx):
        dt = DiagnosticsToolbox(btx)
        dt.assert_no_structural_warnings()

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_performance_contents(self, btx):
        perf_dict = btx.fs.unit._get_performance_contents()

        assert perf_dict == {
            "vars": {
                "Heat Duty": btx.fs.unit.heat_duty[0],
                "Pressure Change": btx.fs.unit.deltaP[0],
            }
        }

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_stream_table_contents(self, btx):
        stable = btx.fs.unit._get_stream_table_contents()

        expected = {
            "Units": {
                "flow_mol": getattr(pyunits.pint_registry, "mole/s"),
                "mole_frac_comp benzene": getattr(
                    pyunits.pint_registry, "dimensionless"
                ),
                "mole_frac_comp toluene": getattr(
                    pyunits.pint_registry, "dimensionless"
                ),
                "temperature": getattr(pyunits.pint_registry, "K"),
                "pressure": getattr(pyunits.pint_registry, "Pa"),
            },
            "Inlet": {
                "flow_mol": pytest.approx(1.00, rel=1e-4),
                "mole_frac_comp benzene": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp toluene": pytest.approx(0.5, rel=1e-4),
                "temperature": pytest.approx(368, rel=1e-4),
                "pressure": pytest.approx(101325, rel=1e-4),
            },
            "Vapor Outlet": {
                "flow_mol": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp benzene": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp toluene": pytest.approx(0.5, rel=1e-4),
                "temperature": pytest.approx(298.15, rel=1e-4),
                "pressure": pytest.approx(101325.0, rel=1e-4),
            },
            "Liquid Outlet": {
                "flow_mol": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp benzene": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp toluene": pytest.approx(0.5, rel=1e-4),
                "temperature": pytest.approx(298.15, rel=1e-4),
                "pressure": pytest.approx(101325.0, rel=1e-4),
            },
        }
        assert stable.to_dict() == expected

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_initialize(self, btx):
        initialization_tester(btx)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solve(self, btx):
        results = solver.solve(btx)

        # Check for optimal solution
        assert check_optimal_termination(results)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solution(self, btx):
        assert pytest.approx(0.603, abs=1e-3) == value(
            btx.fs.unit.liq_outlet.flow_mol[0]
        )
        assert pytest.approx(0.396, abs=1e-3) == value(
            btx.fs.unit.vap_outlet.flow_mol[0]
        )
        assert pytest.approx(368, abs=1e-3) == value(
            btx.fs.unit.liq_outlet.temperature[0]
        )
        assert pytest.approx(101325, abs=1e-3) == value(
            btx.fs.unit.liq_outlet.pressure[0]
        )

        assert pytest.approx(0.412, abs=1e-3) == value(
            btx.fs.unit.liq_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.588, abs=1e-3) == value(
            btx.fs.unit.liq_outlet.mole_frac_comp[0, "toluene"]
        )
        assert pytest.approx(0.634, abs=1e-3) == value(
            btx.fs.unit.vap_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.366, abs=1e-3) == value(
            btx.fs.unit.vap_outlet.mole_frac_comp[0, "toluene"]
        )

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_conservation(self, btx):
        assert (
            abs(
                value(
                    btx.fs.unit.inlet.flow_mol[0]
                    - (
                        btx.fs.unit.vap_outlet.flow_mol[0]
                        + btx.fs.unit.liq_outlet.flow_mol[0]
                    )
                )
            )
            <= 1e-6
        )

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_numerical_issues(self, btx):
        dt = DiagnosticsToolbox(btx)
        dt.assert_no_numerical_warnings()


# -----------------------------------------------------------------------------
class TestBTIdealModular(object):
    @pytest.fixture(scope="class")
    def bt_modular(self):
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)

        m.fs.properties = GenericParameterBlock(**BTIdeal_config)

        m.fs.unit = Flash(property_package=m.fs.properties)

        m.fs.unit.inlet.flow_mol.fix(1)
        m.fs.unit.inlet.temperature.fix(368)
        m.fs.unit.inlet.pressure.fix(101325)
        m.fs.unit.inlet.mole_frac_comp[0, "benzene"].fix(0.5)
        m.fs.unit.inlet.mole_frac_comp[0, "toluene"].fix(0.5)

        m.fs.unit.heat_duty.fix(0)
        m.fs.unit.deltaP.fix(0)

        # Legacy property package, does not bound many variables which triggers
        # warnings for potential evaluation errors.
        # Fixing property package is out of scope for now.
        m.fs.unit.control_volume.properties_in[0.0]._teq.setlb(300)
        m.fs.unit.control_volume.properties_in[0.0]._teq.setub(550)

        m.fs.unit.control_volume.properties_out[0.0]._teq.setlb(300)
        m.fs.unit.control_volume.properties_out[0.0]._teq.setub(550)

        return m

    @pytest.mark.build
    @pytest.mark.unit
    def test_build(self, bt_modular):
        assert hasattr(bt_modular.fs.unit.inlet, "flow_mol")
        assert hasattr(bt_modular.fs.unit.inlet, "mole_frac_comp")
        assert hasattr(bt_modular.fs.unit.inlet, "temperature")
        assert hasattr(bt_modular.fs.unit.inlet, "pressure")

        assert hasattr(bt_modular.fs.unit, "vap_outlet")
        assert len(bt_modular.fs.unit.vap_outlet.vars) == 4
        assert hasattr(bt_modular.fs.unit.vap_outlet, "flow_mol")
        assert hasattr(bt_modular.fs.unit.vap_outlet, "mole_frac_comp")
        assert hasattr(bt_modular.fs.unit.vap_outlet, "temperature")
        assert hasattr(bt_modular.fs.unit.vap_outlet, "pressure")

        assert hasattr(bt_modular.fs.unit, "liq_outlet")
        assert len(bt_modular.fs.unit.liq_outlet.vars) == 4
        assert hasattr(bt_modular.fs.unit.liq_outlet, "flow_mol")
        assert hasattr(bt_modular.fs.unit.liq_outlet, "mole_frac_comp")
        assert hasattr(bt_modular.fs.unit.liq_outlet, "temperature")
        assert hasattr(bt_modular.fs.unit.liq_outlet, "pressure")

        assert hasattr(bt_modular.fs.unit, "split")
        assert hasattr(bt_modular.fs.unit, "heat_duty")
        assert hasattr(bt_modular.fs.unit, "deltaP")

        assert number_variables(bt_modular.fs.unit) == 44
        assert number_total_constraints(bt_modular) == 37
        assert number_unused_variables(bt_modular) == 0

    @pytest.mark.component
    def test_structural_issues(self, bt_modular):
        dt = DiagnosticsToolbox(bt_modular)
        dt.assert_no_structural_warnings()

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_performance_contents(self, bt_modular):
        perf_dict = bt_modular.fs.unit._get_performance_contents()

        assert perf_dict == {
            "vars": {
                "Heat Duty": bt_modular.fs.unit.heat_duty[0],
                "Pressure Change": bt_modular.fs.unit.deltaP[0],
            }
        }

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_stream_table_contents(self, bt_modular):
        stable = bt_modular.fs.unit._get_stream_table_contents()

        expected = {
            "Units": {
                "flow_mol": getattr(pyunits.pint_registry, "mole/s"),
                "mole_frac_comp benzene": getattr(
                    pyunits.pint_registry, "dimensionless"
                ),
                "mole_frac_comp toluene": getattr(
                    pyunits.pint_registry, "dimensionless"
                ),
                "temperature": getattr(pyunits.pint_registry, "K"),
                "pressure": getattr(pyunits.pint_registry, "Pa"),
            },
            "Inlet": {
                "flow_mol": pytest.approx(
                    1.00, rel=1e-4
                ),  # This is different from its property package's (BT_ideal) properties_out value of 100
                "mole_frac_comp benzene": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp toluene": pytest.approx(0.5, rel=1e-4),
                "temperature": pytest.approx(368, rel=1e-4),
                "pressure": pytest.approx(101325, rel=1e-4),
            },
            "Vapor Outlet": {
                "flow_mol": pytest.approx(50, rel=1e-4),
                "mole_frac_comp benzene": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp toluene": pytest.approx(0.5, rel=1e-4),
                "temperature": pytest.approx(300.0, rel=1e-4),
                "pressure": pytest.approx(100000.0, rel=1e-4),
            },
            "Liquid Outlet": {
                "flow_mol": pytest.approx(50, rel=1e-4),
                "mole_frac_comp benzene": pytest.approx(0.5, rel=1e-4),
                "mole_frac_comp toluene": pytest.approx(0.5, rel=1e-4),
                "temperature": pytest.approx(300.0, rel=1e-4),
                "pressure": pytest.approx(100000.0, rel=1e-4),
            },
        }
        assert stable.to_dict() == expected

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_initialize(self, bt_modular):
        initialization_tester(bt_modular)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solve(self, bt_modular):
        results = solver.solve(bt_modular)

        # Check for optimal solution
        assert check_optimal_termination(results)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solution(self, bt_modular):
        assert pytest.approx(0.603, abs=1e-3) == value(
            bt_modular.fs.unit.liq_outlet.flow_mol[0]
        )
        assert pytest.approx(0.396, abs=1e-3) == value(
            bt_modular.fs.unit.vap_outlet.flow_mol[0]
        )
        assert pytest.approx(368, abs=1e-3) == value(
            bt_modular.fs.unit.liq_outlet.temperature[0]
        )
        assert pytest.approx(101325, abs=1e-3) == value(
            bt_modular.fs.unit.liq_outlet.pressure[0]
        )

        assert pytest.approx(0.412, abs=1e-3) == value(
            bt_modular.fs.unit.liq_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.588, abs=1e-3) == value(
            bt_modular.fs.unit.liq_outlet.mole_frac_comp[0, "toluene"]
        )
        assert pytest.approx(0.634, abs=1e-3) == value(
            bt_modular.fs.unit.vap_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.366, abs=1e-3) == value(
            bt_modular.fs.unit.vap_outlet.mole_frac_comp[0, "toluene"]
        )

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_conservation(self, bt_modular):
        assert (
            abs(
                value(
                    bt_modular.fs.unit.inlet.flow_mol[0]
                    - (
                        bt_modular.fs.unit.vap_outlet.flow_mol[0]
                        + bt_modular.fs.unit.liq_outlet.flow_mol[0]
                    )
                )
            )
            <= 1e-6
        )

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_numerical_issues(self, bt_modular):
        dt = DiagnosticsToolbox(bt_modular)
        dt.assert_no_numerical_warnings()

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_scaler_object(self, bt_modular):
        jac, _ = get_jacobian(bt_modular, scaled=False)
        assert (jacobian_cond(jac=jac, scaled=False)) == pytest.approx(
            7.028667e7, rel=1e-3
        )

        property_scaler = bt_modular.fs.unit.control_volume.properties_in[
            0
        ].default_scaler()
        property_scaler.default_scaling_factors["flow_mol_phase"] = 1

        submodel_scalers = ComponentMap()
        submodel_scalers[bt_modular.fs.unit.control_volume.properties_in] = (
            property_scaler
        )
        submodel_scalers[bt_modular.fs.unit.control_volume.properties_out] = (
            property_scaler
        )

        scaler_object = bt_modular.fs.unit.default_scaler()
        scaler_object.scale_model(bt_modular.fs.unit, submodel_scalers=submodel_scalers)

        sm = TransformationFactory("core.scale_model").create_using(
            bt_modular, rename=False
        )
        jac, _ = get_jacobian(sm, scaled=False)
        assert (jacobian_cond(jac=jac, scaled=False)) == pytest.approx(
            6.7221e4, rel=1e-3
        )


# -----------------------------------------------------------------------------
@pytest.mark.iapws
@pytest.mark.skipif(not iapws95.iapws95_available(), reason="IAPWS not available")
class TestIAPWS(object):
    @pytest.fixture(scope="class")
    def iapws(self):
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)

        m.fs.properties = iapws95.Iapws95ParameterBlock(
            phase_presentation=iapws95.PhaseType.LG
        )

        m.fs.unit = Flash(
            property_package=m.fs.properties,
            ideal_separation=False,
            energy_split_basis=EnergySplittingType.enthalpy_split,
        )

        m.fs.unit.inlet.flow_mol.fix(100)
        m.fs.unit.inlet.enth_mol.fix(24000)
        m.fs.unit.inlet.pressure.fix(101325)

        m.fs.unit.heat_duty.fix(0)
        m.fs.unit.deltaP.fix(0)

        return m

    @pytest.mark.build
    @pytest.mark.unit
    def test_build(self, iapws):
        assert len(iapws.fs.unit.inlet.vars) == 3
        assert hasattr(iapws.fs.unit.inlet, "flow_mol")
        assert hasattr(iapws.fs.unit.inlet, "enth_mol")
        assert hasattr(iapws.fs.unit.inlet, "pressure")

        assert hasattr(iapws.fs.unit, "vap_outlet")
        assert len(iapws.fs.unit.vap_outlet.vars) == 3
        assert hasattr(iapws.fs.unit.vap_outlet, "flow_mol")
        assert hasattr(iapws.fs.unit.vap_outlet, "enth_mol")
        assert hasattr(iapws.fs.unit.vap_outlet, "pressure")

        assert hasattr(iapws.fs.unit, "liq_outlet")
        assert len(iapws.fs.unit.liq_outlet.vars) == 3
        assert hasattr(iapws.fs.unit.liq_outlet, "flow_mol")
        assert hasattr(iapws.fs.unit.liq_outlet, "enth_mol")
        assert hasattr(iapws.fs.unit.liq_outlet, "pressure")

        assert hasattr(iapws.fs.unit, "split")
        assert hasattr(iapws.fs.unit, "heat_duty")
        assert hasattr(iapws.fs.unit, "deltaP")

        assert number_variables(iapws) == 18
        assert number_total_constraints(iapws) == 13
        assert number_unused_variables(iapws) == 0

    @pytest.mark.component
    def test_structural_issues(self, iapws):
        dt = DiagnosticsToolbox(iapws)
        dt.assert_no_structural_warnings()

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_performance_contents(self, iapws):
        perf_dict = iapws.fs.unit._get_performance_contents()

        assert perf_dict == {
            "vars": {
                "Heat Duty": iapws.fs.unit.heat_duty[0],
                "Pressure Change": iapws.fs.unit.deltaP[0],
            }
        }

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_stream_table_contents(self, iapws):
        stable = iapws.fs.unit._get_stream_table_contents()

        expected = {
            "Units": {
                "Molar Flow": getattr(pyunits.pint_registry, "mole/second"),
                "Mass Flow": getattr(pyunits.pint_registry, "kg/second"),
                "T": getattr(pyunits.pint_registry, "K"),
                "P": getattr(pyunits.pint_registry, "Pa"),
                "Vapor Fraction": getattr(pyunits.pint_registry, "dimensionless"),
                "Molar Enthalpy": getattr(pyunits.pint_registry, "J/mole"),
            },
            "Inlet": {
                "Molar Flow": pytest.approx(100, rel=1e-4),
                "Mass Flow": pytest.approx(1.8015, rel=1e-4),
                "T": pytest.approx(373.12429584768876, rel=1e-4),
                "P": pytest.approx(101325.0, rel=1e-4),
                "Vapor Fraction": pytest.approx(0.40467852502291135, abs=1e-4),
                "Molar Enthalpy": pytest.approx(24000.0, rel=1e-4),
            },
            "Vapor Outlet": {
                "Molar Flow": pytest.approx(1, rel=1e-4),
                "Mass Flow": pytest.approx(1.8015e-2, rel=1e-4),
                "T": pytest.approx(270.4877112932641, rel=1e-4),
                "P": pytest.approx(11032305.8275, rel=1e-4),
                "Vapor Fraction": pytest.approx(0, abs=1e-4),
                "Molar Enthalpy": pytest.approx(0.01102138712926277, rel=1e-4),
            },
            "Liquid Outlet": {
                "Molar Flow": pytest.approx(1, rel=1e-4),
                "Mass Flow": pytest.approx(1.8015e-2, rel=1e-4),
                "T": pytest.approx(270.4877112932641, rel=1e-4),
                "P": pytest.approx(11032305.8275, rel=1e-4),
                "Vapor Fraction": pytest.approx(0, abs=1e-4),
                "Molar Enthalpy": pytest.approx(0.01102138712926277, rel=1e-4),
            },
        }

        assert stable.to_dict() == expected

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_initialize(self, iapws):
        initialization_tester(iapws)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solve(self, iapws):
        results = solver.solve(iapws)

        # Check for optimal solution
        assert check_optimal_termination(results)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solution(self, iapws):
        t_in = value(iapws.fs.unit.control_volume.properties_in[0].temperature)
        assert pytest.approx(373.12, abs=1e-2) == t_in
        assert pytest.approx(t_in, abs=1e-2) == value(
            iapws.fs.unit.control_volume.properties_out[0].temperature
        )
        assert pytest.approx(t_in, abs=1e-2) == value(
            iapws.fs.unit.split.Vap_state[0].temperature
        )
        assert pytest.approx(t_in, abs=1e-2) == value(
            iapws.fs.unit.split.Liq_state[0].temperature
        )

        assert pytest.approx(101325.0, abs=1e3) == value(
            iapws.fs.unit.vap_outlet.pressure[0]
        )
        assert pytest.approx(48200, abs=1e3) == value(
            iapws.fs.unit.vap_outlet.enth_mol[0]
        )
        assert pytest.approx(40.467, abs=1e-3) == value(
            iapws.fs.unit.vap_outlet.flow_mol[0]
        )

        assert pytest.approx(101325.0, abs=1e3) == value(
            iapws.fs.unit.liq_outlet.pressure[0]
        )
        assert pytest.approx(7549.4, abs=1) == value(
            iapws.fs.unit.liq_outlet.enth_mol[0]
        )
        assert pytest.approx(59.532, abs=1e-3) == value(
            iapws.fs.unit.liq_outlet.flow_mol[0]
        )

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_conservation(self, iapws):
        assert (
            abs(
                value(
                    iapws.fs.unit.inlet.flow_mol[0]
                    - (
                        iapws.fs.unit.vap_outlet.flow_mol[0]
                        + iapws.fs.unit.liq_outlet.flow_mol[0]
                    )
                )
            )
            <= 1e-6
        )
        assert (
            abs(
                value(
                    iapws.fs.unit.inlet.flow_mol[0] * iapws.fs.unit.inlet.enth_mol[0]
                    - (
                        iapws.fs.unit.vap_outlet.flow_mol[0]
                        * iapws.fs.unit.vap_outlet.enth_mol[0]
                        + iapws.fs.unit.liq_outlet.flow_mol[0]
                        * iapws.fs.unit.liq_outlet.enth_mol[0]
                    )
                )
            )
            <= 1e-6
        )

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_numerical_issues(self, iapws):
        dt = DiagnosticsToolbox(iapws)
        dt.assert_no_numerical_warnings()


# -----------------------------------------------------------------------------
@pytest.mark.iapws
@pytest.mark.skipif(not iapws95.iapws95_available(), reason="IAPWS not available")
class TestIAPWSPhaseOutletMap(object):
    @pytest.fixture(scope="class")
    def iapws(self):
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)

        m.fs.properties = iapws95.Iapws95ParameterBlock(
            phase_presentation=iapws95.PhaseType.LG
        )

        m.fs.unit = Flash(
            property_package=m.fs.properties,
            ideal_separation=False,
            phase_outlet_map={"Vap": "steam", "Liq": "water"},
            energy_split_basis=EnergySplittingType.enthalpy_split,
        )

        m.fs.unit.inlet.flow_mol.fix(100)
        m.fs.unit.inlet.enth_mol.fix(24000)
        m.fs.unit.inlet.pressure.fix(101325)

        m.fs.unit.heat_duty.fix(0)
        m.fs.unit.deltaP.fix(0)

        return m

    @pytest.mark.build
    @pytest.mark.unit
    def test_build(self, iapws):
        assert hasattr(iapws.fs.unit, "steam")
        assert hasattr(iapws.fs.unit, "water")
        assert not hasattr(iapws.fs.unit, "vap_outlet")
        assert not hasattr(iapws.fs.unit, "liq_outlet")
        assert degrees_of_freedom(iapws) == 0

    @pytest.mark.component
    def test_structural_issues(self, iapws):
        dt = DiagnosticsToolbox(iapws)
        dt.assert_no_structural_warnings()

    @pytest.mark.ui
    @pytest.mark.unit
    def test_get_stream_table_contents(self, iapws):
        stable = iapws.fs.unit._get_stream_table_contents()
        assert list(stable.columns) == ["Units", "Inlet", "steam", "water"]

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_initialize(self, iapws):
        initialization_tester(iapws)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solve(self, iapws):
        results = solver.solve(iapws)

        # Check for optimal solution
        assert check_optimal_termination(results)

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_solution(self, iapws):
        assert pytest.approx(101325.0, abs=1e3) == value(
            iapws.fs.unit.steam.pressure[0]
        )
        assert pytest.approx(48200, abs=1e3) == value(iapws.fs.unit.steam.enth_mol[0])
        assert pytest.approx(40.467, abs=1e-3) == value(iapws.fs.unit.steam.flow_mol[0])

        assert pytest.approx(101325.0, abs=1e3) == value(
            iapws.fs.unit.water.pressure[0]
        )
        assert pytest.approx(7549.4, abs=1) == value(iapws.fs.unit.water.enth_mol[0])
        assert pytest.approx(59.532, abs=1e-3) == value(iapws.fs.unit.water.flow_mol[0])

    @pytest.mark.solver
    @pytest.mark.skipif(solver is None, reason="Solver not available")
    @pytest.mark.component
    def test_numerical_issues(self, iapws):
        dt = DiagnosticsToolbox(iapws)
        dt.assert_no_numerical_warnings()


class TestInitializersIAPWS:
    @pytest.fixture
    def model(self):
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)

        m.fs.properties = iapws95.Iapws95ParameterBlock(
            phase_presentation=iapws95.PhaseType.LG
        )

        m.fs.unit = Flash(
            property_package=m.fs.properties,
            ideal_separation=False,
            energy_split_basis=EnergySplittingType.enthalpy_split,
        )

        m.fs.unit.inlet.flow_mol.fix(100)
        m.fs.unit.inlet.enth_mol.fix(24000)
        m.fs.unit.inlet.pressure.fix(101325)

        m.fs.unit.heat_duty.fix(0)
        m.fs.unit.deltaP.fix(0)

        return m

    @pytest.mark.integration
    def test_general_hierarchical(self, model):
        initializer = SingleControlVolumeUnitInitializer()
        initializer.initialize(model.fs.unit)

        assert initializer.summary[model.fs.unit]["status"] == InitializationStatus.Ok

        t_in = value(model.fs.unit.control_volume.properties_in[0].temperature)
        assert pytest.approx(373.12, abs=1e-2) == t_in
        assert pytest.approx(t_in, abs=1e-2) == value(
            model.fs.unit.control_volume.properties_out[0].temperature
        )
        assert pytest.approx(t_in, abs=1e-2) == value(
            model.fs.unit.split.Vap_state[0].temperature
        )
        assert pytest.approx(t_in, abs=1e-2) == value(
            model.fs.unit.split.Liq_state[0].temperature
        )

        assert pytest.approx(101325.0, abs=1e3) == value(
            model.fs.unit.vap_outlet.pressure[0]
        )
        assert pytest.approx(48200, abs=1e3) == value(
            model.fs.unit.vap_outlet.enth_mol[0]
        )
        assert pytest.approx(40.467, abs=1e-3) == value(
            model.fs.unit.vap_outlet.flow_mol[0]
        )

        assert pytest.approx(101325.0, abs=1e3) == value(
            model.fs.unit.liq_outlet.pressure[0]
        )
        assert pytest.approx(7549.4, abs=1) == value(
            model.fs.unit.liq_outlet.enth_mol[0]
        )
        assert pytest.approx(59.532, abs=1e-3) == value(
            model.fs.unit.liq_outlet.flow_mol[0]
        )

    @pytest.mark.integration
    def test_block_triangularization(self, model):
        initializer = BlockTriangularizationInitializer(constraint_tolerance=2e-5)
        initializer.initialize(model.fs.unit)

        assert initializer.summary[model.fs.unit]["status"] == InitializationStatus.Ok

        t_in = value(model.fs.unit.control_volume.properties_in[0].temperature)
        assert pytest.approx(373.12, abs=1e-2) == t_in
        assert pytest.approx(t_in, abs=1e-2) == value(
            model.fs.unit.control_volume.properties_out[0].temperature
        )
        assert pytest.approx(t_in, abs=1e-2) == value(
            model.fs.unit.split.Vap_state[0].temperature
        )
        assert pytest.approx(t_in, abs=1e-2) == value(
            model.fs.unit.split.Liq_state[0].temperature
        )

        assert pytest.approx(101325.0, abs=1e3) == value(
            model.fs.unit.vap_outlet.pressure[0]
        )
        assert pytest.approx(48200, abs=1e3) == value(
            model.fs.unit.vap_outlet.enth_mol[0]
        )
        assert pytest.approx(40.467, abs=1e-3) == value(
            model.fs.unit.vap_outlet.flow_mol[0]
        )

        assert pytest.approx(101325.0, abs=1e3) == value(
            model.fs.unit.liq_outlet.pressure[0]
        )
        assert pytest.approx(7549.4, abs=1) == value(
            model.fs.unit.liq_outlet.enth_mol[0]
        )
        assert pytest.approx(59.532, abs=1e-3) == value(
            model.fs.unit.liq_outlet.flow_mol[0]
        )


class TestInitializersCubicModularBTX:
    @pytest.fixture
    def model(self):
        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)

        config = deepcopy(BT_PR_config)
        config["phase_equilibrium_state"][("Vap", "Liq")] = SmoothVLE

        m.fs.properties = GenericParameterBlock(**config)

        m.fs.unit = Flash(property_package=m.fs.properties)

        props_scaler = m.fs.unit.control_volume.properties_in[0].default_scaler()
        props_scaler.default_scaling_factors["flow_mol_phase"] = 1

        submodel_scalers = ComponentMap()
        submodel_scalers[m.fs.unit.control_volume.properties_in] = props_scaler
        submodel_scalers[m.fs.unit.control_volume.properties_out] = props_scaler

        unit_scaler = m.fs.unit.default_scaler()
        unit_scaler.scale_model(m.fs.unit, submodel_scalers=submodel_scalers)

        m.fs.unit.inlet.flow_mol[0].set_value(1)
        m.fs.unit.inlet.temperature[0].set_value(368)
        m.fs.unit.inlet.pressure[0].set_value(101325)
        m.fs.unit.inlet.mole_frac_comp[0, "benzene"].set_value(0.5)
        m.fs.unit.inlet.mole_frac_comp[0, "toluene"].set_value(0.5)

        m.fs.unit.heat_duty.fix(0)
        m.fs.unit.deltaP.fix(0)

        return m

    @pytest.mark.component
    def test_general_hierarchical(self, model):
        initializer = SingleControlVolumeUnitInitializer()
        initializer.initialize(model.fs.unit)

        assert initializer.summary[model.fs.unit]["status"] == InitializationStatus.Ok

        assert pytest.approx(0.6033, abs=1e-3) == value(
            model.fs.unit.liq_outlet.flow_mol[0]
        )
        assert pytest.approx(0.3967, abs=1e-3) == value(
            model.fs.unit.vap_outlet.flow_mol[0]
        )
        assert pytest.approx(368, abs=1e-3) == value(
            model.fs.unit.liq_outlet.temperature[0]
        )
        assert pytest.approx(101325, abs=1e-3) == value(
            model.fs.unit.liq_outlet.pressure[0]
        )

        assert pytest.approx(0.4157, abs=1e-3) == value(
            model.fs.unit.liq_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.5843, abs=1e-3) == value(
            model.fs.unit.liq_outlet.mole_frac_comp[0, "toluene"]
        )
        assert pytest.approx(0.6282, abs=1e-3) == value(
            model.fs.unit.vap_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.3718, abs=1e-3) == value(
            model.fs.unit.vap_outlet.mole_frac_comp[0, "toluene"]
        )

        assert not model.fs.unit.inlet.flow_mol[0].fixed
        assert not model.fs.unit.inlet.temperature[0].fixed
        assert not model.fs.unit.inlet.pressure[0].fixed
        assert not model.fs.unit.inlet.mole_frac_comp[0, "benzene"].fixed
        assert not model.fs.unit.inlet.mole_frac_comp[0, "toluene"].fixed

    @pytest.mark.component
    def test_block_triangularization(self, model):
        initializer = BlockTriangularizationInitializer(
            constraint_tolerance=2e-5,
        )
        initializer.initialize(model.fs.unit)

        assert initializer.summary[model.fs.unit]["status"] == InitializationStatus.Ok

        assert pytest.approx(0.6033, abs=1e-3) == value(
            model.fs.unit.liq_outlet.flow_mol[0]
        )
        assert pytest.approx(0.3967, abs=1e-3) == value(
            model.fs.unit.vap_outlet.flow_mol[0]
        )
        assert pytest.approx(368, abs=1e-3) == value(
            model.fs.unit.liq_outlet.temperature[0]
        )
        assert pytest.approx(101325, abs=1e-3) == value(
            model.fs.unit.liq_outlet.pressure[0]
        )

        assert pytest.approx(0.4157, abs=1e-3) == value(
            model.fs.unit.liq_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.5843, abs=1e-3) == value(
            model.fs.unit.liq_outlet.mole_frac_comp[0, "toluene"]
        )
        assert pytest.approx(0.6282, abs=1e-3) == value(
            model.fs.unit.vap_outlet.mole_frac_comp[0, "benzene"]
        )
        assert pytest.approx(0.3718, abs=1e-3) == value(
            model.fs.unit.vap_outlet.mole_frac_comp[0, "toluene"]
        )

        assert not model.fs.unit.inlet.flow_mol[0].fixed
        assert not model.fs.unit.inlet.temperature[0].fixed
        assert not model.fs.unit.inlet.pressure[0].fixed
        assert not model.fs.unit.inlet.mole_frac_comp[0, "benzene"].fixed
        assert not model.fs.unit.inlet.mole_frac_comp[0, "toluene"].fixed
