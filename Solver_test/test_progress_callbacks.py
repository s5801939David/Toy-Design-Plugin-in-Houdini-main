from types import SimpleNamespace

import numpy as np
import pytest

from inflatable import energy, optimize, solver_energy


class FakeProgress:
    def __init__(self, fail_after=None):
        self.events = []
        self.fail_after = fail_after

    def update(self, fraction=None, status=None):
        self.events.append((fraction, status))
        if self.fail_after is not None and len(self.events) >= self.fail_after:
            raise RuntimeError("interrupted")

    def check(self, status=None):
        self.update(None, status)


def test_ramp_newton_reports_progress_events(unit_triangle):
    x0, X, faces, mat_to_world = unit_triangle
    progress = FakeProgress()

    solver_energy.inflate_with_ramp_newton(
        x0,
        X,
        faces,
        mat_to_world,
        pressure_target=0.0,
        pinned=[0],
        energy_fn=energy.standard_neo_hookean,
        steps=2,
        max_iter=2,
        progress=progress,
    )

    fractions = [fraction for fraction, _ in progress.events if fraction is not None]
    statuses = [status for _, status in progress.events if status]
    assert fractions
    assert min(fractions) == pytest.approx(0.0)
    assert max(fractions) == pytest.approx(1.0)
    assert any("Pressure ramp" in status for status in statuses)
    assert any("Newton" in status for status in statuses)


def test_progress_exception_propagates_from_newton(unit_triangle):
    x0, X, faces, mat_to_world = unit_triangle

    with pytest.raises(RuntimeError, match="interrupted"):
        solver_energy.inflate_with_ramp_newton(
            x0,
            X,
            faces,
            mat_to_world,
            pressure_target=0.0,
            pinned=[0],
            energy_fn=energy.standard_neo_hookean,
            steps=1,
            max_iter=1,
            progress=FakeProgress(fail_after=1),
        )


def test_optimization_callback_reports_sqp_progress(monkeypatch, unit_triangle):
    x0, X, faces, mat_to_world = unit_triangle
    normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(x0), 1))
    progress = FakeProgress()

    problem = optimize.InflatableProblem(
        X,
        faces,
        mat_to_world,
        x0,
        normals,
        pressure=0.0,
        pinned=[0],
        weights={"target": 0.0, "length": 0.0, "smooth": 0.0, "laplace": 0.0},
        energy_fn=energy.standard_neo_hookean,
    )

    def fake_forward(X_flat, warm=True, progress=None):
        if progress is not None:
            progress.check("fake forward")
        return x0

    def fake_minimize(fun, x_initial, jac=None, method=None, constraints=(),
                      callback=None, options=None):
        fun(x_initial)
        if jac is not None:
            jac(x_initial)
        if callback is not None:
            callback(intermediate_result=SimpleNamespace(
                x=x_initial.copy(),
                fun=0.0,
                nit=1,
            ))
        return SimpleNamespace(x=x_initial.copy(), nit=1, success=True)

    monkeypatch.setattr(problem, "forward", fake_forward)
    monkeypatch.setattr(optimize, "minimize", fake_minimize)

    problem.run(max_iter=3, verbose=False, progress=progress)

    statuses = [status for _, status in progress.events if status]
    assert any("SQP iteration 1/3" in status for status in statuses)
    assert any("Evaluating objective" in status for status in statuses)
    assert any("Evaluating gradient" in status for status in statuses)
