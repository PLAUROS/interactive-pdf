SOLID_PROMPT = '''The image is a figure cut from a lecture page on multiple integrals, as printed: a solid or a surface drawn in 3D.

The words printed on the same page (may include the integral, its bounds, and the equations of the surfaces):
<page>
%s
</page>

Describe the solid the figure shows as a region of integration. Return only this JSON.

{
 "title_ko": "a short Korean title naming the solid, e.g. 포물면 z = 16 - x^2 - 2y^2 아래, 정사각형 [0,2]x[0,2] 위의 입체",
 "printed": "the equations and point labels printed in the figure, as printed",
 "solid": one of
   {"type": "z_between", "over": DOMAIN, "z_from": "expression in x, y", "z_to": "expression in x, y"}
   {"type": "spherical", "rho": ["from", "to"], "phi": ["from", "to"], "theta": ["from", "to"]},
 "source": "printed_in_figure, page_text or unknown",
 "note": "one short phrase"
}

DOMAIN is one of
 {"type": "rect", "x": ["a", "b"], "y": ["c", "d"]}
 {"type": "x_simple", "x": ["a", "b"], "y": ["g1(x)", "g2(x)"]}
 {"type": "y_simple", "y": ["c", "d"], "x": ["h1(y)", "h2(y)"]}
 {"type": "polar", "theta": ["a", "b"], "r": ["h1(theta)", "h2(theta)"]}

Rules:
- Expressions use Python syntax with x, y, z, r, theta, phi, rho, numbers, pi, sqrt, exp, log, sin, cos, tan and their inverses; bounds that are numbers are written as strings ("0", "pi/2").
- Use the equations and bounds printed in the figure or stated on the page. If the figure is a general picture without equations (z = f(x, y) over R, u1(x, y) <= z <= u2(x, y)), write "solid": null and source unknown.
- For a surface over a region (the figure shows the graph of f above R), give the solid between z = 0 and that surface: "z_from": "0", "z_to": f, written as the page integrates it. Keep this order even where f is negative (the surface below the xy-plane): the page's double integral of f is then a signed volume, and the spec must give that same signed value, not the positive volume.
- For a solid bounded by a cone and a sphere or other surfaces symmetric about the z axis, prefer "spherical" or a "polar" domain when that is how the page sets it up.'''


# Route A, the model's part (2026-11-28, not run yet): the figure spec. The model reads the picture, the candidate lines with their
# tags (for the axes) and the words of the page, and says what the figure draws in mathematical terms. It writes an equation only
# where the figure or the page gives it, or where the curve is a standard function the page names; otherwise it says unknown, and
# the figure goes to the tracing route instead. The equations are then drawn again and fitted to the ink by replot.py, which
# also scores them; a fresh verification call looks at the result as before.
SPEC_PROMPT = '''The first image is a figure cut from a lecture page, as printed. The second image is the same figure with straight lines found by image processing redrawn in colour, each with a numbered tag (magenta horizontal, green vertical).

The candidate lines:
%s

The words printed on the same page (may include the equations, the integral and its bounds, or the name of the function):
<page>
%s
</page>

Describe the figure in mathematical terms. Return only this JSON.

{
 "kind": "function_plot, region_2d, solid_3d, signal_or_measured, circuit, or other",
 "x_axis": "a tag such as L3, or none",
 "y_axis": "a tag such as L5, or none",
 "origin_at_crossing": true,
 "curves": [
  {"id": "C1", "form": "y, x or implicit", "expr": "an expression, or null", "source": "printed_in_figure, page_text, named_standard_function or unknown",
   "printed_label": "the label as printed, or null", "line": "solid or dashed", "role": "main, asymptote, guide or boundary",
   "x_range": ["from", "to"] or null}
 ],
 "params": [{"name": "a", "printed_as": "a", "typical": null}],
 "regions": [{"id": "R1", "between": ["C1", "C2 or x_axis"], "x_from": "an expression or null", "x_to": "an expression or null", "shaded": true, "printed_label": "e.g. area = 2sqrt(3), or null"}],
 "points": [{"printed_label": "(1, 1)", "x": "1", "y": "1"}]
}

Rules:
- "kind": region_2d if the figure is about an area or region (shading, an area label, strips); solid_3d if it shows a solid or surface in space; signal_or_measured if its curves are data or signals with no formula; circuit if it is an electric circuit schematic or a diagram of logic gates.
- One entry in "curves" for each curve drawn, including dashed asymptotes and boundary lines (role asymptote, guide or boundary). For a closed or many-valued curve (a circle, an ellipse, y^2 = x^3) use form "implicit" so that one entry covers all its branches.
- "form": "y" means y = expr(x); "x" means x = expr(y) (a vertical line x = 2 is form "x", expr "2"); "implicit" means expr(x, y) = 0.
- "expr": Python syntax with x, y, numbers, pi, e, sqrt, exp, log, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, asinh, acosh, atanh, abs, and the names in "params". Write it only if the figure prints it, the page states it, or the page names a standard function that the curve is (then source named_standard_function). Never fit a guess to the shape: if you cannot tell the equation, write null with source unknown.
- "x_range": only when the figure draws just one piece of a curve whose formula goes on beyond it (the principal branch of tan x between -pi/2 and pi/2, a curve drawn only for x >= 0): the bounds of that piece in x as expressions; otherwise null.
- "params": letters printed in the figure or the equations that stand for unknown numbers (a, b, t, c). Their values are found later from the drawing. "typical": a value the page, the figure or the physics makes likely (a printed value; gamma = 1.4 for air; a damping ratio that gives the drawn overshoot; the x where a printed peak sits), as a number, or null if nothing points to one. It is only where the search starts.
- Several curves of one form with different constants (lines for different inhibitor amounts, responses for different damping): write each with constant names of its own (Km1, Vmax1, Km2, Vmax2), not one equation for all.
- "x_from", "x_to": the bounds of a shaded or marked region as printed (numbers, pi/2, or a param name).
- Labels and coordinates must be copied as printed; do not compute new ones.'''


# (2026-11-28) Textbooks are often scanned pages whose text layer is garbled OCR: the equations of a figure in the body text never
# reached the model. The page itself now goes along as the last image (formula_route.page_image), with this note added to either prompt.
PAGE_NOTE = '''

The last image is the whole page the figure was cut from. Use it to read the equations, bounds and labels printed in the body text near the figure. The words in <page> come from the PDF's text layer, which can be garbled (a scanned book with a broken text layer): when they disagree with the page image, trust the page image.'''
