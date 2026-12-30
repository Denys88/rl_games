"""The looks of G1 soccer for a video (`broadcast` in the scene config): mown grass with the lines of a pitch,
goals with frames and nets, boards, a patterned ball, glossy robots in their team's colour, and the lights.

Looks only. Nothing here can touch anything: every geom that is added has no contact bits, and the geoms that
were there keep their place, size and friction (a test holds the compiled model to that).
"""

import math

import mujoco
import numpy as np

GRASS = ((0.16, 0.38, 0.11), (0.22, 0.48, 0.15))       # the two greens of the mown stripes
APRON = (0.15, 0.33, 0.11)                              # the grass outside the lines
LINE, LINE_WIDTH = (0.96, 0.97, 0.94), 0.08             # m
STRIPE = 1.0                                            # m: the width of a mown stripe
PIXELS_PER_METRE = 96
CIRCLE, SPOT = 1.5, 0.1                                 # m: the centre circle's radius, a spot's radius
AREA = (2.2, 5.6)                                       # the penalty area: its depth and width; the pitch is 14 m by 10 m
SMALL_AREA = (0.8, 3.6)
PENALTY_SPOT, CORNER = 1.6, 0.4
BOARD, BOARD_TRIM = (0.05, 0.07, 0.13, 1.0), (0.85, 0.9, 1.0, 1.0)
NET, NET_PANEL, NET_MESH, NET_THREAD = (0.95, 0.95, 0.95, 1.0), (1.0, 1.0, 1.0, 0.07), 0.2, 0.007
POST = 0.045                                            # m: the radius of a goal's posts and bars
TEAM = {'home': (0.10, 0.33, 0.95, 1.0), 'away': (0.93, 0.15, 0.12, 1.0)}
DARK_PARTS = (0.07, 0.07, 0.08, 1.0)
SURROUND = (0.05, 0.07, 0.10, 1.0)                      # the floor outside the boards
SKY = ((0.30, 0.47, 0.72), (0.03, 0.05, 0.10))
FLOOD = (-6.0, -13.0, 19.0)                             # m: where the key light hangs; it is aimed at the centre spot
NEAR_BOARD = 5                                          # the geom group of the board between the main camera and the pitch
GRASS_BEYOND = 4.0                                      # m: the turf goes on this far outside the boards
HIDDEN = 4                                              # the geom group of what a video does not show


def _smooth(distance, half_width, pixel):
    """How much of a pixel `distance` from a line's middle the line covers (1 inside, 0 outside)."""
    return np.clip((half_width - distance) / pixel + 0.5, 0.0, 1.0)


def grass_texture(pitch, half, pixels_per_metre=PIXELS_PER_METRE, seed=0, grain=0.012):
    """The turf from above as an image (rows along y, columns along x; uint8 RGB): `half` (x, y) metres from the
    centre to the image's edges, `pitch` (length, width) between the lines. The same seen from either end (but for
    the `grain`, a pixel's own brightness: 0 for a turf of even stripes, which a compressed film wants)."""
    width, height = (int(round(2 * h * pixels_per_metre)) for h in half)
    pixel = 1.0 / pixels_per_metre
    x = (np.arange(width) + 0.5) * pixel - half[0]
    y = (np.arange(height) + 0.5) * pixel - half[1]
    x, y = np.meshgrid(x, y)
    ax, ay = np.abs(x), np.abs(y)
    line_x, line_y = pitch[0] / 2, pitch[1] / 2
    stripe = (np.floor(ax / STRIPE) % 2)[..., None]
    image = stripe * np.array(GRASS[0]) + (1 - stripe) * np.array(GRASS[1])
    inside = (_smooth(ax, line_x, pixel) * _smooth(ay, line_y, pixel))[..., None]
    image = inside * image + (1 - inside) * np.array(APRON)
    if grain:                                                   # a fine grain; no patches: an even, mown field
        image = image * (1.0 + np.random.default_rng(seed).normal(0.0, grain, (height, width)))[..., None]

    w = LINE_WIDTH / 2
    box = lambda depth, across: np.maximum(np.abs(ax - (line_x - depth / 2)) - depth / 2, ay - across / 2)     # signed: < 0 inside
    outline = lambda signed: _smooth(np.abs(signed), w, pixel)
    to_spot = np.hypot(ax - (line_x - PENALTY_SPOT), y)
    lines = [
        outline(np.maximum(ax - line_x, ay - line_y)),                                          # the touch lines and goal lines
        _smooth(ax, w, pixel) * _smooth(ay, line_y, pixel),                                     # halfway
        outline(np.hypot(x, y) - CIRCLE), _smooth(np.hypot(x, y), SPOT, pixel),                 # the centre circle and spot
        outline(box(*AREA)), outline(box(*SMALL_AREA)),
        _smooth(to_spot, SPOT, pixel),
        outline(to_spot - CIRCLE) * (ax < line_x - AREA[0]),                                    # the arc outside the area
        outline(np.hypot(ax - line_x, ay - line_y) - CORNER) * (ax < line_x) * (ay < line_y),
    ]
    paint = np.clip(np.max(lines, axis=0), 0.0, 1.0)[..., None] * 0.93
    image = (1 - paint) * image + paint * np.array(LINE)
    return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


def ball_texture(size=256):
    """The classic ball, black pentagons on white with dark seams, as the six faces of a cube map stacked in one
    image (6 * size rows; uint8 RGB)."""
    phi = (1 + math.sqrt(5)) / 2
    corners = np.array([(s1 * a, s2 * b, 0.0)[k:] + (s1 * a, s2 * b, 0.0)[:k] for a, b in ((1.0, phi),) for s1 in (1, -1) for s2 in (1, -1)
                        for k in range(3)])
    corners /= np.linalg.norm(corners, axis=1, keepdims=True)                # 12: the pentagons' centres
    near = corners @ corners.T
    faces = [corners[i] + corners[j] + corners[k] for i in range(12) for j in range(i) for k in range(j)
             if min(near[i, j], near[j, k], near[i, k]) > 0.4]
    centres = np.concatenate([corners, np.array(faces) / np.linalg.norm(faces, axis=1, keepdims=True)])        # and 20 hexagons'
    t = (np.arange(size) + 0.5) / size * 2 - 1
    u, v = np.meshgrid(t, t)
    one = np.ones_like(u)
    sides = [(one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v), (u, -v, one), (-u, -v, -one)]      # +x -x +y -y +z -z
    out = []
    for side in sides:
        d = np.stack(side, axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        angle = np.arccos(np.clip(d @ centres.T, -1.0, 1.0))
        order = np.argsort(angle, axis=-1)[..., :2]
        first, second = np.take_along_axis(angle, order[..., :1], -1)[..., 0], np.take_along_axis(angle, order[..., 1:], -1)[..., 0]
        seam = np.clip((second - first) / 0.05, 0.0, 1.0)                    # 0 on the border between two panels
        shade = np.where(order[..., 0] < 12, 0.06, 0.97) * (0.25 + 0.75 * seam)
        out.append(np.repeat((shade[..., None] * 255).astype(np.uint8), 3, axis=-1))
    return np.concatenate(out, axis=0)


def _texture(spec, name, image, kind=mujoco.mjtTexture.mjTEXTURE_2D):
    texture = spec.add_texture(name=name, type=kind, width=image.shape[1], height=image.shape[0], nchannel=3)
    texture.data = image.tobytes()


def _material(spec, name, texture=None, **settings):
    material = spec.add_material(name=name, **settings)
    if texture is not None:
        textures = list(material.textures)
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
        material.textures = textures
    return material


def dress_pitch(spec, pitch, goal, goal_depth, wall_margin, teams):
    """Called with the scene's spec once the pitch stands in it (`scene._add_pitch`)."""
    line_x, line_y = pitch[0] / 2, pitch[1] / 2
    half = (line_x + wall_margin, line_y + wall_margin)
    turf = (half[0] + GRASS_BEYOND, half[1] + GRASS_BEYOND)
    world = spec.worldbody

    def look(name, kind, rgba=(1.0, 1.0, 1.0, 1.0), material=None, **where):
        geom = world.add_geom(name=f'look_{name}', type=kind, rgba=rgba, contype=0, conaffinity=0, mass=0.0, **where)
        if material is not None:
            geom.material = material
        return geom

    _texture(spec, 'look_grass', grass_texture(pitch, turf))
    _material(spec, 'look_grass', 'look_grass', texrepeat=(1.0, 1.0), texuniform=False, specular=0.03, shininess=0.05, reflectance=0.0)
    _material(spec, 'look_surround', rgba=SURROUND, specular=0.1, shininess=0.3, reflectance=0.0)
    _material(spec, 'look_gloss', specular=0.6, shininess=0.8, reflectance=0.0)
    spec.add_texture(name='look_sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=SKY[0], rgb2=SKY[1], width=512, height=3072)
    look('grass', mujoco.mjtGeom.mjGEOM_PLANE, material='look_grass', pos=(0.0, 0.0, 0.002), size=(turf[0], turf[1], 1.0))
    for geom in spec.geoms:
        name = geom.name or ''
        if name == 'terrain':
            geom.material = 'look_surround'
        elif name.startswith('wall_'):
            geom.rgba, geom.material = BOARD, 'look_gloss'
            if name == 'wall_neg_y':
                geom.group = NEAR_BOARD
        elif name.startswith('box_'):
            geom.group = HIDDEN          # the field box: glass in the plain scene; here it would throw a shadow
        elif name.startswith('goal_'):
            geom.rgba = NET_PANEL
    for light in spec.lights:
        if light.name == 'sun':                 # the key light: a flood light high on the camera's side. A spot, not the sun it was:
            light.type = mujoco.mjtLightType.mjLIGHT_SPOT       # MuJoCo fits a directional light's shadow map round the camera's
            light.pos = FLOOD                                   # target, and shadows come and go as the camera moves
            light.dir = tuple(-value for value in FLOOD)
            light.cutoff, light.exponent, light.attenuation = 34.0, 0.0, (1.0, 0.0, 0.0)
            light.diffuse, light.specular, light.castshadow = (0.80, 0.78, 0.72), (0.3, 0.3, 0.3), True
    for name, direction, strength in (('fill_left', (-0.6, -0.5, -1.0), 0.22), ('fill_right', (0.7, -0.3, -1.0), 0.16)):
        spec.worldbody.add_light(name=f'look_{name}', type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=(0.0, 0.0, 10.0), dir=direction,
                                 diffuse=(strength,) * 3, specular=(0.0, 0.0, 0.0), castshadow=False)

    trim = 0.03
    for sign, tag in ((1, 'pos'), (-1, 'neg')):         # a bright edge along the top of the boards
        for axis, centre, size in (('x', (sign * (half[0] + 0.1), 0.0), (0.11, half[1] + 0.2)), ('y', (0.0, sign * (half[1] + 0.1)), (half[0] + 0.2, 0.11))):
            edge = look(f'trim_{tag}_{axis}', mujoco.mjtGeom.mjGEOM_BOX, BOARD_TRIM, pos=(*centre, 1.0 + trim), size=(*size, trim))
            if (tag, axis) == ('neg', 'y'):
                edge.group = NEAR_BOARD

    width, height = goal
    side_y, top = width / 2 + 0.02, height + 0.02
    for sign, tag, team in ((1, 'pos', 'away'), (-1, 'neg', 'home')):
        colour = TEAM[team] if teams else NET
        front, back = sign * line_x, sign * (line_x + goal_depth + 0.02)
        bar = lambda name, start, end: look(f'post_{tag}_{name}', mujoco.mjtGeom.mjGEOM_CAPSULE, colour, material='look_gloss',
                                            fromto=(*start, *end), size=(POST, 0.0, 0.0))
        for y, side in ((side_y, 'left'), (-side_y, 'right')):
            bar(f'front_{side}', (front, y, 0.0), (front, y, top))
            bar(f'back_{side}', (back, y, 0.0), (back, y, top))
            bar(f'top_{side}', (front, y, top), (back, y, top))
        bar('crossbar', (front, -side_y, top), (front, side_y, top))
        bar('back_bar', (back, -side_y, top), (back, side_y, top))
        look(f'net_{tag}_roof', mujoco.mjtGeom.mjGEOM_BOX, NET_PANEL, pos=((front + back) / 2, 0.0, top), size=(abs(back - front) / 2, side_y, 0.004))
        thread = lambda name, start, end: look(f'net_{tag}_{name}', mujoco.mjtGeom.mjGEOM_CAPSULE, NET, fromto=(*start, *end),
                                               size=(NET_THREAD, 0.0, 0.0))
        deep = [front + (back - front) * k / round(goal_depth / NET_MESH) for k in range(1, round(goal_depth / NET_MESH))]
        across = [-side_y + 2 * side_y * k / round(width / NET_MESH) for k in range(1, round(width / NET_MESH))]
        up = [top * k / round(height / NET_MESH) for k in range(1, round(height / NET_MESH))]
        for k, x in enumerate(deep):                    # hoops from the foot of one side over the roof to the other
            thread(f'hoop_{k}_left', (x, side_y, 0.0), (x, side_y, top))
            thread(f'hoop_{k}_right', (x, -side_y, 0.0), (x, -side_y, top))
            thread(f'hoop_{k}_roof', (x, -side_y, top), (x, side_y, top))
        for k, y in enumerate(across):
            thread(f'back_up_{k}', (back, y, 0.0), (back, y, top))
            thread(f'roof_along_{k}', (front, y, top), (back, y, top))
        for k, z in enumerate(up):
            thread(f'back_across_{k}', (back, -side_y, z), (back, side_y, z))
            thread(f'left_along_{k}', (front, side_y, z), (back, side_y, z))
            thread(f'right_along_{k}', (front, -side_y, z), (back, -side_y, z))


def dress_player(spec, team):
    """A G1's own spec: the shell in its team's colour, the dark parts darker, both glossy; its lamp off."""
    for material in spec.materials:
        if material.name == 'silver' and team is not None:
            material.rgba = TEAM[team]
        elif material.name == 'black':
            material.rgba = DARK_PARTS
        material.specular, material.shininess = 0.7, 0.85
    for light in spec.lights:
        light.active = False


def dress_ball(spec):
    _texture(spec, 'look_ball', ball_texture(), mujoco.mjtTexture.mjTEXTURE_CUBE)
    _material(spec, 'look_ball', 'look_ball', specular=0.35, shininess=0.6, reflectance=0.0)
    for geom in spec.geoms:
        if geom.name == 'ball_geom':
            geom.material = 'look_ball'
