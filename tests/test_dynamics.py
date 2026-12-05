# MIT License
#
# Copyright (c) 2023-2025 omni-mcp
# Copyright (c) 2026 whats2000
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Joint dynamics and contact reads: an unmeasured value is labelled, never zero."""

import types

from isaac_sim_mcp_extension.adapters import dynamics
from isaac_sim_mcp_extension.adapters.base import IsaacAdapterBase


class _Arr:
    def __init__(self, flat):
        self._flat = flat

    def numpy(self):
        return self

    def reshape(self, _shape):
        return self

    def tolist(self):
        return list(self._flat)


def test_to_flat_list_handles_warp_like_and_plain():
    assert dynamics.to_flat_list(_Arr([1, 2, 3])) == [1.0, 2.0, 3.0]
    assert dynamics.to_flat_list([1, 2]) == [1.0, 2.0]
    assert dynamics.to_flat_list(None) is None
    assert dynamics.to_flat_list(object()) is None


def test_joint_dynamics_pairs_names_with_values():
    out = dynamics.joint_dynamics(["a", "b"], [0.1, 0.2], [5.0, 6.0])
    assert out == {"joint_velocities": {"a": 0.1, "b": 0.2}, "joint_efforts": {"a": 5.0, "b": 6.0}}


def test_joint_dynamics_drops_length_mismatch_instead_of_truncating():
    out = dynamics.joint_dynamics(["a", "b", "c"], [0.1, 0.2], [1.0, 2.0, 3.0])
    assert "joint_velocities" not in out
    assert out["joint_efforts"] == {"a": 1.0, "b": 2.0, "c": 3.0}
    assert "joint_velocities" in out["dynamics_warning"]


def test_joint_dynamics_unreadable_is_warned_not_zero():
    out = dynamics.joint_dynamics(["a"], None, None)
    assert "joint_velocities" not in out and "joint_efforts" not in out
    assert "dynamics_warning" in out


def test_summarize_contact_force():
    touching = dynamics.summarize_contact_force([0.0, 3.0, 4.0])
    assert touching["net_force_magnitude"] == 5.0
    assert touching["in_contact"] is True
    assert touching["status"] == dynamics.CONTACT_MEASURED
    assert dynamics.summarize_contact_force([0.0, 0.0, 0.0])["in_contact"] is False


def test_read_net_contact_reports_view_failure_as_unavailable():
    class _View:
        def create_rigid_contact_view(self, *a, **k):
            raise RuntimeError("Simulation view object is invalidated")

    out = dynamics.read_net_contact(_View(), "/World/Cube", 1 / 60)
    assert out["status"] == dynamics.CONTACT_UNAVAILABLE
    assert "invalidated" in out["message"]
    assert "net_force" not in out


def test_read_net_contact_measures():
    class _ContactView:
        def get_net_contact_forces(self, dt):
            assert dt == 0.5
            return _Arr([0.0, 0.0, 9.81])

    class _View:
        def create_rigid_contact_view(self, path, **kwargs):
            assert path == "/World/Cube"
            return _ContactView()

    out = dynamics.read_net_contact(_View(), "/World/Cube", 0.5)
    assert out["net_force"] == [0.0, 0.0, 9.81]
    assert out["in_contact"] is True


def _fake_adapter(engine="physx", view=None, dt=1 / 60):
    return types.SimpleNamespace(
        engine=engine,
        ENGINE_NEWTON=IsaacAdapterBase.ENGINE_NEWTON,
        CONTACT_REPORT_SCHEMA=IsaacAdapterBase.CONTACT_REPORT_SCHEMA,
        _contact_sim_view=lambda: view,
        get_simulation_state=lambda: {"physics_dt": dt},
        _physics_dt=lambda: dt,
        _refresh_stale_physics_view=lambda: True,
    )


class _Prim:
    def __init__(self, schemas=()):
        self._schemas = list(schemas)

    def GetAppliedSchemas(self):
        return self._schemas


def test_contact_state_newton_is_unsupported():
    out = IsaacAdapterBase.contact_state(_fake_adapter("newton"), _Prim(), "/p")
    assert out["status"] == dynamics.CONTACT_UNSUPPORTED


def test_contact_state_not_enabled_says_how_to_enable():
    out = IsaacAdapterBase.contact_state(_fake_adapter(), _Prim(), "/p")
    assert out["status"] == dynamics.CONTACT_NOT_ENABLED
    assert "enable_contacts" in out["message"]
    assert "net_force" not in out


def test_contact_state_without_view_is_unavailable():
    out = IsaacAdapterBase.contact_state(_fake_adapter(view=None), _Prim(["PhysxContactReportAPI"]), "/p")
    assert out["status"] == dynamics.CONTACT_UNAVAILABLE


def test_contact_state_measures_when_enabled_and_view_present():
    class _ContactView:
        def get_net_contact_forces(self, dt):
            return _Arr([1.0, 2.0, 2.0])

    class _View:
        def create_rigid_contact_view(self, path, **kwargs):
            return _ContactView()

    out = IsaacAdapterBase.contact_state(_fake_adapter(view=_View()), _Prim(["PhysxContactReportAPI"]), "/p")
    assert out["status"] == dynamics.CONTACT_MEASURED
    assert out["net_force_magnitude"] == 3.0


def test_contact_state_static_collider_is_unsupported_even_when_enabling():
    out = IsaacAdapterBase.contact_state(_fake_adapter(), _Prim(), "/World/Table", enable=True, rigid_body=False)
    assert out["status"] == dynamics.CONTACT_UNSUPPORTED
    assert "rigid" in out["message"]


def test_contact_state_enable_refreshes_view_without_stop(monkeypatch):
    refreshed = []
    adapter = _fake_adapter()
    adapter._refresh_stale_physics_view = lambda: refreshed.append(1) or True

    class _EnablePrim(_Prim):
        pass

    class _Api:
        @staticmethod
        def Apply(prim):
            return types.SimpleNamespace(GetThresholdAttr=lambda: None)

    fake_pxr = types.SimpleNamespace(PhysxSchema=types.SimpleNamespace(PhysxContactReportAPI=_Api))
    monkeypatch.setitem(__import__("sys").modules, "pxr", fake_pxr)
    out = IsaacAdapterBase.contact_state(adapter, _EnablePrim(), "/p", enable=True)
    assert out["status"] == dynamics.CONTACT_PENDING
    assert refreshed == [1]
    assert "resets the scene" in out["message"]
