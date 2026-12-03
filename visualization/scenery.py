"""Display-only decoration for the viewer and videos. Nothing here collides: the physics model is unchanged.

Adds a gradient colour per step, light treads with bright edge strips, handrails and posts, a tiled floor
and a sky. Called from environments.stairs_environment.build_model(visual=True).
"""
import mujoco
import numpy as np

GROUP = 1                      # decoration geom group (shown by default, separate from terrain group 0)
RAIL = [0.62, 0.64, 0.68, 1.0]
EDGE = [1.0, 0.80, 0.18, 1.0]


def _lerp(a, b, t):
    return list(np.array(a) * (1 - t) + np.array(b) * t)


def _tint(top, course_top, paper=False):
    t = float(np.clip(top / max(course_top, 1e-6), 0, 1))
    if paper:
        return _lerp([0.40, 0.40, 0.41], [0.68, 0.68, 0.69], t) + [1.0]
    return _lerp([0.30, 0.30, 0.31], [0.55, 0.55, 0.56], t) + [1.0]      # dark gray at the bottom, light gray at the top


def _box(body, center, half, rgba):
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(center), rgba=rgba,
                  contype=0, conaffinity=0, group=GROUP, density=0)


def _bar(body, p, q, radius, rgba):
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*p, *q], size=[radius, 0, 0], rgba=rgba,
                  contype=0, conaffinity=0, group=GROUP, density=0)


def _rail_line(body, boxes, y, rise=0.9, rail=None):
    rail = rail or RAIL
    """Sloped rail over one flight, on the straight line through the treads' centres, plus posts."""
    xc = np.array([(b[0] + b[1]) / 2 for b in boxes])
    top = np.array([b[4] for b in boxes])
    h = abs(top[-1] - top[0]) / max(len(boxes) - 1, 1)
    z = top + h / 2 + rise
    slope, icpt = np.polyfit(xc, z, 1) if len(boxes) > 1 else (0.0, z[0])
    x_lo, x_hi = min(b[0] for b in boxes), max(b[1] for b in boxes)
    f = lambda x: slope * x + icpt
    _bar(body, (x_lo, y, f(x_lo)), (x_hi, y, f(x_hi)), 0.017, rail)
    for x, t in zip(xc, top):
        _bar(body, (x, y, t), (x, y, f(x)), 0.011, rail)
    return f(x_lo), f(x_hi)


def decorate(spec, course, paper=False):
    boxes = [b for b in course.boxes()]
    if not boxes:
        return
    rail_c = [0.26, 0.26, 0.28, 1.0] if paper else RAIL
    edge_c = [0.06, 0.06, 0.06, 1.0] if paper else EDGE
    world = spec.worldbody
    terrain = [g for g in spec.geoms if g.name.startswith("box")]
    deco = world.add_body(name="scenery")
    # floor and sky
    floor_rgb = ([0.93, 0.93, 0.93], [0.80, 0.80, 0.80]) if paper else ([0.30, 0.36, 0.45], [0.37, 0.44, 0.54])
    sky_rgb = ([1.0, 1.0, 1.0], [0.86, 0.86, 0.86]) if paper else ([0.60, 0.76, 0.95], [0.20, 0.25, 0.40])
    try:
        spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=floor_rgb[0], rgb2=floor_rgb[1],
                         width=512, height=512)
        mat = spec.add_material(name="floor_mat")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
        mat.texrepeat, mat.texuniform, mat.reflectance = [1, 1], True, 0.0 if paper else 0.06
        spec.geom("floor").material = "floor_mat"
        if paper:
            spec.geom("floor").rgba = [1, 1, 1, 1]
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=sky_rgb[0], rgb2=sky_rgb[1],
                         width=512, height=3072)
    except Exception as err:       # an older MuJoCo without these options: keep the plain floor
        print("scenery: floor/sky texture skipped:", err)
    # steps: gradient colour, light cap and edge strips
    n = course.num_steps
    for g, (x0, x1, y0, y1, top) in zip(terrain, boxes):
        g.rgba = _tint(top, course.top, paper)
        cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        _box(deco, (cx, cy, top + 0.004), (hx, hy, 0.004), _lerp(_tint(top, course.top, paper), [1, 1, 1, 1], 0.05))
        for xe in (x0 + 0.012, x1 - 0.012):
            _box(deco, (xe, cy, top + 0.0085), (0.012, hy, 0.0045), edge_c)
    # rails
    w, c = course.width / 2, course.lane_separation
    up, landing, down = boxes[:n - 1], boxes[n - 1], boxes[n:]
    out = w + 0.07
    mid = c / 2
    uturn = course.layout == "uturn"
    ys_up = [-out, mid if uturn else out]
    ys_down = [mid, c + out] if uturn else [-out, out]
    for y in ys_up:
        _rail_line(deco, up, y, rail=rail_c)
    for y in ys_down:
        if down:
            _rail_line(deco, down, y, rail=rail_c)
    # landing: side rails, and a back rail where the round-trip turns
    z = landing[4] + 0.9
    xa, xb = landing[0], landing[1]
    y_far = landing[3] + 0.07
    for y in (-out, y_far if uturn else out):
        _bar(deco, (xa, y, z), (xb, y, z), 0.017, rail_c)
        for x in np.arange(xa, xb + 1e-6, 0.4):
            _bar(deco, (x, y, landing[4]), (x, y, z), 0.011, rail_c)
    if uturn:
        _bar(deco, (xb, -out, z), (xb, y_far, z), 0.017, rail_c)
        for y in np.arange(-out, y_far + 1e-6, 0.4):
            _bar(deco, (xb, y, landing[4]), (xb, y, z), 0.011, rail_c)
    # lights
    world.add_light(pos=[-3, 4, 6], dir=[0.5, -0.6, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[0.28, 0.28, 0.32], specular=[0, 0, 0], castshadow=False)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45] if paper else [0.30, 0.30, 0.33]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.map.shadowclip = 6.0
