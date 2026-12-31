"""The tooltip of the scan graph, drawn by the real matplotlib."""

import importlib.util
import os
import subprocess
import sys
import unittest

_MODULE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "pyscf_calculator",
    "graph_tooltip.py",
)


def _check():
    """Run in a process of its own, as other tests replace matplotlib by stubs."""
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    spec = importlib.util.spec_from_file_location("graph_tooltip", _MODULE)
    tooltip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tooltip)

    figure = Figure(figsize=(5, 4), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0.1, 0.1, 0.85, 0.8))
    points = [(x, y) for x in (0, 1, 2, 3) for y in (0, 1, 2, 3)]
    scatter = axes.scatter(*zip(*points), clip_on=False)
    axes.set(xlim=(0, 3), ylim=(0, 3))  # the outer points lie on the frame
    box = axes.annotate(
        "",
        xy=(0, 0),
        xytext=(0, 0),
        textcoords="offset points",
        bbox={"boxstyle": "round"},
        arrowprops={"arrowstyle": "->"},
    )
    canvas.draw()

    def under(point, dx=0, dy=0):
        x, y = axes.transData.transform(point)
        event = MouseEvent("motion_notify_event", canvas, x + dx, y + dy)
        return tooltip.point_under_mouse(axes, scatter, event)

    for text in ("Step 1", "Step 10\nCoord: 1.5\n-100.12345678 kJ/mol\n(Abs: -1 Eh)"):
        for number, point in enumerate(points):
            assert under(point) == number, point
            tooltip.place_tooltip(box, point, text)
            canvas.draw()
            frame = box.get_bbox_patch().get_window_extent()
            assert box.get_visible() and box.get_text() == text
            assert frame.x0 >= 0 and frame.y0 >= 0, (point, frame)
            assert frame.x1 <= 500 and frame.y1 <= 400, (point, frame)
            x, y = axes.transData.transform(point)
            assert not frame.contains(x, y), (point, frame)
            # Room on the right and above: that side is kept.
            assert (frame.x0 > x) == (x + 20 / 0.72 + frame.width < 498), point
    # From outside the frame too, but not beside a point.
    assert under((3, 1), dx=2) == points.index((3, 1))
    assert under((1.5, 1.5)) is None
    # A point zoomed out of view is not there.
    axes.set_xlim(0, 2.95)
    assert under((3, 1)) is None
    assert under((2, 1)) == points.index((2, 1))


class TestGraphTooltip(unittest.TestCase):
    def test_point_under_mouse_guards_none_event_or_coords(self):
        spec = importlib.util.spec_from_file_location("graph_tooltip_unit", _MODULE)
        tooltip = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tooltip)

        class _ExplodingScatter:
            def contains(self, event):
                raise AssertionError("contains() must not be called for invalid event")

        class _Event:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        scatter = _ExplodingScatter()
        self.assertIsNone(tooltip.point_under_mouse(None, scatter, None))
        self.assertIsNone(tooltip.point_under_mouse(None, scatter, _Event(None, 10)))
        self.assertIsNone(tooltip.point_under_mouse(None, scatter, _Event(10, None)))

    def test_box_stays_inside_the_figure(self):
        run = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        if run.returncode == 77:
            self.skipTest("matplotlib is not installed")
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        if importlib.util.find_spec("matplotlib") is None:
            sys.exit(77)
        _check()
    else:
        unittest.main()
