"""The tooltip of a plotted point, kept inside the figure."""

GAP = 20  # points between the plotted point and the box
PAD = 5  # points around the text: the frame of the box, and some room


def point_under_mouse(axes, scatter, event):
    """The number of the plotted point at a mouse *event*, or None.

    A point on the frame of the axes counts from either side of the frame, but
    not one that zooming has moved out of view.
    """
    if (
        event is None
        or getattr(event, "x", None) is None
        or getattr(event, "y", None) is None
    ):
        return None
    found, details = scatter.contains(event)
    if not found:
        return None
    box = axes.bbox
    for number in details["ind"]:
        x, y = axes.transData.transform(scatter.get_offsets()[number])
        if box.x0 - 1 <= x <= box.x1 + 1 and box.y0 - 1 <= y <= box.y1 + 1:
            return number
    return None


def _start(point, size, limit, gap):
    """Where a box of *size* begins: after *point*, else before it, never outside."""
    start = point + gap
    if start + size > limit:
        start = point - gap - size
    return max(0, min(start, limit - size))


def place_tooltip(tooltip, xy, text):
    """Show *text* for the data point *xy*, on the side where the box fits."""
    figure = tooltip.figure
    tooltip.set_text(text)
    tooltip.xy = xy
    tooltip.xyann = (0, 0)
    tooltip.set_visible(True)
    scale = figure.dpi / 72
    pad, gap = PAD * scale, GAP * scale
    # The class method: that of an annotation also covers its arrow.
    size = super(type(tooltip), tooltip).get_window_extent()
    x, y = tooltip.axes.transData.transform(xy)
    left = _start(x, size.width + 2 * pad, figure.bbox.width, gap)
    bottom = _start(y, size.height + 2 * pad, figure.bbox.height, gap)
    tooltip.xyann = ((left + pad - x) / scale, (bottom + pad - y) / scale)
