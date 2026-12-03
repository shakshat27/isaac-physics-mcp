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

"""Joint dynamics and contact reads, kept free of Kit imports so they unit-test.

Two things agents could not see before: how fast and how hard a joint is being
driven, and whether a body is touching anything. The adapters own the engine
calls (they differ per Isaac Sim version); this module owns the shape of the
answer, and above all the rule that an unmeasured value is *absent or labelled*,
never a plausible-looking zero.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

# Net contact force below this magnitude (newtons) counts as "not touching".
CONTACT_FORCE_EPSILON = 1e-6

CONTACT_MEASURED = "measured"
CONTACT_NOT_ENABLED = "not_enabled"
CONTACT_PENDING = "pending_view_rebuild"
CONTACT_UNAVAILABLE = "unavailable"
CONTACT_UNSUPPORTED = "unsupported"


def to_flat_list(values: Any) -> Optional[List[float]]:
    """Flatten a numpy / warp / list result to a list of floats, or None."""
    if values is None:
        return None
    try:
        if hasattr(values, "numpy"):
            values = values.numpy()
        if hasattr(values, "reshape"):
            values = values.reshape(-1)
        if hasattr(values, "tolist"):
            values = values.tolist()
        return [float(v) for v in values]
    except Exception:
        return None


def joint_dynamics(
    names: Sequence[str],
    velocities: Optional[Sequence[float]],
    efforts: Optional[Sequence[float]],
) -> Dict[str, Any]:
    """Pair joint names with velocity / effort reads.

    A read whose length does not match the joint names is dropped and named in
    ``dynamics_warning`` rather than zipped: zip() would silently truncate and
    hand the wrong value to the wrong joint.
    """
    out: Dict[str, Any] = {}
    problems: List[str] = []
    for key, values in (("joint_velocities", velocities), ("joint_efforts", efforts)):
        if values is None:
            continue
        if len(values) != len(names):
            problems.append(f"{key}: got {len(values)} values for {len(names)} joints, dropped")
            continue
        out[key] = dict(zip(names, values))
    if velocities is None and efforts is None:
        problems.append("the physics view could not serve joint velocities or efforts")
    if problems:
        out["dynamics_warning"] = "; ".join(problems)
    return out


def summarize_contact_force(force: Sequence[float], epsilon: float = CONTACT_FORCE_EPSILON) -> Dict[str, Any]:
    """Net contact force on a body as a vector, magnitude and in_contact flag."""
    vec = [float(v) for v in list(force)[:3]]
    magnitude = sum(v * v for v in vec) ** 0.5
    return {
        "status": CONTACT_MEASURED,
        "net_force": vec,
        "net_force_magnitude": magnitude,
        "in_contact": magnitude > epsilon,
        "force_units": "N",
    }


def contact_status(status: str, message: str) -> Dict[str, Any]:
    """A contact result that carries no measurement, and says why."""
    return {"status": status, "message": message}


def read_net_contact(sim_view: Any, prim_path: str, dt: float) -> Dict[str, Any]:
    """Net contact force on one rigid body through the tensor API.

    The body must already carry PhysxContactReportAPI -- the caller checks. Any
    failure comes back as an ``unavailable`` result, not an exception and not a
    zero force.
    """
    try:
        view = sim_view.create_rigid_contact_view(prim_path, filter_patterns=[], max_contact_data_count=0)
        forces = to_flat_list(view.get_net_contact_forces(dt))
    except Exception as exc:
        return contact_status(CONTACT_UNAVAILABLE, f"contact view could not serve this read: {exc}")
    if not forces or len(forces) < 3:
        return contact_status(CONTACT_UNAVAILABLE, "contact view returned no force data")
    return summarize_contact_force(forces[:3])
