"""A match of G1 soccer filmed as a broadcast: the scene dressed by `looks`, a camera that follows the play
from the side line, the whole pitch from above in a corner, a scoreboard, a banner at every goal and a time line
of the match.

`Studio` draws one scene of the simulator with MuJoCo's renderer; `Director` aims the main camera; `Graphics`
draws what lies over the picture. `film` (in `mjlab_soccer_tools`) puts them together.
"""

import copy
import functools

import mujoco
import numpy as np

from rl_games.envs.mjlab_soccer.looks import HIDDEN, NEAR_BOARD
from rl_games.envs.mjlab_soccer.scene import PITCH

BLUE, RED = (38, 110, 235), (232, 62, 52)               # the teams on the graphics: home, away
INK, DIM, CARD = (245, 246, 248), (176, 182, 190), (14, 17, 24)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf'
BANNER_SECONDS = 2.2                    # a goal's banner stays this long; it fades over the last 0.4 s


class Studio:
    """MuJoCo's renderer on a copy of the simulator's model, set up for a film: anti-aliased, with shadows over
    the whole pitch. `sim_model` and `expanded_fields` (mjlab's `Simulation`) carry what differs between scenes."""

    def __init__(self, model, width=1920, height=1080, inset=(308, 230), sim_model=None, expanded_fields=None):
        from mjlab.viewer.model_sync import disable_model_sameframe_shortcuts
        self.model = copy.copy(model)
        self.sim_model, self.expanded_fields = sim_model, expanded_fields
        if sim_model is not None:
            disable_model_sameframe_shortcuts(self.model)
        m = self.model
        self.size, self.inset = (width, height), tuple(inset)
        m.vis.global_.offwidth, m.vis.global_.offheight = width, height
        m.vis.quality.offsamples, m.vis.quality.shadowsize = 8, 8192
        m.stat.center[:], m.stat.extent = (0.0, 0.0, 0.5), 16.0
        m.vis.map.shadowclip, m.vis.map.shadowscale = 1.0, 0.6
        m.vis.map.znear, m.vis.map.zfar = 0.015, 6.0                    # times the extent
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.36, 0.10, 0.0
        m.vis.map.haze, m.vis.rgba.haze[:] = 0.25, (0.20, 0.30, 0.46, 1.0)
        self.data = mujoco.MjData(m)
        mujoco.mj_forward(m, self.data)
        self._renderers = {}
        self.option = mujoco.MjvOption()                # the main camera stands behind the near board and looks over it
        self.option.geomgroup[HIDDEN], self.option.geomgroup[NEAR_BOARD] = 0, 0
        self.option_above = mujoco.MjvOption()
        self.option_above.geomgroup[HIDDEN], self.option_above.geomgroup[NEAR_BOARD] = 0, 1

    def read(self, data, scene=0):
        """Take the state of one scene of the simulator's (MuJoCo Warp's) `data`."""
        if self.sim_model is not None and self.expanded_fields is not None:
            from mjlab.viewer.model_sync import VIEWER_MODEL_FIELDS, sync_model_fields
            sync_model_fields(self.model, self.sim_model, self.expanded_fields & VIEWER_MODEL_FIELDS, scene)
        return self.pose(data.qpos[scene].cpu().numpy())

    def pose(self, qpos):
        """Put the scene into the positions `qpos` (nq,); returns them."""
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        return self.data.qpos.copy()

    def picture(self, camera, small=False):
        """(H, W, 3) uint8 from `camera`; `small`: the inset's size, every board in it, no shadows."""
        if small not in self._renderers:
            width, height = self.inset if small else self.size
            self._renderers[small] = mujoco.Renderer(self.model, height, width)
        renderer = self._renderers[small]
        renderer.update_scene(self.data, camera=camera, scene_option=self.option_above if small else self.option)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = not small
        return renderer.render()

    def save(self, path):
        """The model as it is drawn, for the processes that render a film's parts."""
        mujoco.mj_saveModel(self.model, path)

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}


def free_camera(lookat, distance, azimuth, elevation):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE.value
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = lookat, distance, azimuth, elevation
    return camera


def pitch_camera(pitch=PITCH):
    """The whole pitch (length, width) from high above its middle, the home goal on the left."""
    return free_camera((0.0, 0.0, 0.0), 20.5 * max(pitch[0] / PITCH[0], pitch[1] / PITCH[1]), 90.0, -89.0)


class Director:
    """The main camera: on the side line's side, turned and moved to keep the ball in the picture. It follows a
    point that trails the ball smoothly (a spring without overshoot), so a kick or a new ball swings the camera
    over; it does not jump."""
    DISTANCE, ELEVATION, STIFFNESS = 10.5, -27.0, 3.0

    def __init__(self, dt, pitch=PITCH):
        self.dt = dt
        self.reach = (pitch[0] / 2 - 3.5, pitch[1] / 2 - 2.5)       # the picture never centres beyond this: the ends stay in view
        self.at, self.speed = None, np.zeros(2)

    def aim(self, ball_xy):
        """Where the camera looks this frame, (x, y, z): call once a frame."""
        wish = np.clip(np.asarray(ball_xy, dtype=float) * (1.0, 0.6), (-self.reach[0], -self.reach[1]), self.reach)
        if self.at is None:
            self.at = wish.copy()
        k = self.STIFFNESS
        for _ in range(4):                                          # critically damped, four small steps a frame
            h = self.dt / 4
            self.speed += h * (k * k * (wish - self.at) - 2 * k * self.speed)
            self.at += h * self.speed
        return (float(self.at[0]), float(self.at[1]), 0.4)

    @classmethod
    def camera(cls, aim):
        return free_camera(aim, cls.DISTANCE, 90.0, cls.ELEVATION)


@functools.lru_cache(maxsize=None)
def _font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(FONT.format('-Bold' if bold else ''), size)


class Graphics:
    """What lies over the picture: the scoreboard (names, score, clock), a caption, the banner after a goal and
    the time line with every goal on it. `names`: home (blue) and away (red)."""

    def __init__(self, width, height, names, seconds, caption=''):
        self.width, self.height, self.names, self.seconds, self.caption = width, height, names, float(seconds), caption
        self.unit = height / 1080.0
        self._board = functools.lru_cache(maxsize=64)(self._draw_board)
        self._line = functools.lru_cache(maxsize=4)(self._draw_line)

    def _px(self, value):
        return int(round(value * self.unit))

    def _fit(self, text, size, bold, room):
        size = self._px(size)
        while size > 10 and _font(size, bold).getlength(text) > room:
            size -= 1
        return _font(size, bold)

    def _draw_board(self, home, away):
        from PIL import Image, ImageDraw
        px = self._px
        name_w, score_w, h, gap = px(330), px(150), px(64), px(4)
        image = Image.new('RGBA', (2 * name_w + score_w + 2 * gap, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(image)
        for name, colour, left in ((self.names[0], BLUE, 0), (self.names[1], RED, name_w + score_w + 2 * gap)):
            d.rounded_rectangle((left, 0, left + name_w, h), px(10), fill=(*colour, 240))
            d.text((left + name_w / 2, h / 2), name, font=self._fit(name, 30, True, name_w - px(28)), fill=(255, 255, 255, 255), anchor='mm')
        left = name_w + gap
        d.rounded_rectangle((left, 0, left + score_w, h), px(10), fill=(*CARD, 235))
        d.text((left + score_w / 2, h / 2 - px(2)), f'{home} : {away}', font=_font(px(44), True), fill=(*INK, 255), anchor='mm')
        return image

    def _draw_line(self, goals):
        """The time line under the picture's lower edge: a tick every ten seconds, a dot for every goal."""
        from PIL import Image, ImageDraw
        px = self._px
        w, h = self.width - 2 * px(60), px(40)
        image = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(image)
        y = h // 2
        d.rounded_rectangle((0, y - px(3), w, y + px(3)), px(3), fill=(255, 255, 255, 70))
        step = 10 if self.seconds <= 130 else 30
        for s in range(0, int(self.seconds) + 1, step):
            x = w * s / self.seconds
            d.line((x, y - px(8), x, y + px(8)), fill=(255, 255, 255, 110), width=max(1, px(2)))
        for when, home in goals:
            x = w * when / self.seconds
            d.ellipse((x - px(9), y - px(9), x + px(9), y + px(9)), fill=(*(BLUE if home else RED), 255), outline=(255, 255, 255, 255), width=max(1, px(2)))
        return image

    def compose(self, picture, inset, score, clock, goals, banner=None):
        """`picture` (H, W, 3) and `inset` (h, w, 3) uint8; `score` (home, away); `clock` s; `goals` a tuple of
        (second, by the home team); `banner` (by the home team, strength 0..1) while a goal is celebrated."""
        from PIL import Image, ImageDraw
        px = self._px
        frame = Image.fromarray(picture).convert('RGBA')
        layer = Image.new('RGBA', frame.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        board = self._board(*score)
        top = px(28)
        layer.alpha_composite(board, ((self.width - board.width) // 2, top))
        clock_w, clock_h = px(120), px(38)
        cx, cy = self.width // 2, top + board.height + px(6)
        d.rounded_rectangle((cx - clock_w // 2, cy, cx + clock_w // 2, cy + clock_h), px(8), fill=(*CARD, 215))
        d.text((cx, cy + clock_h / 2), f'{int(clock) // 60}:{int(clock) % 60:02d}', font=_font(px(24), True), fill=(*INK, 255), anchor='mm')
        if self.caption:
            font = self._fit(self.caption, 22, False, self.width // 2 - board.width // 2 - px(70))
            box = d.textbbox((px(36), px(44)), self.caption, font=font, anchor='lm')
            d.rounded_rectangle((box[0] - px(12), box[1] - px(9), box[2] + px(12), box[3] + px(9)), px(8), fill=(*CARD, 170))
            d.text((px(36), px(44)), self.caption, font=font, fill=(*INK, 235), anchor='lm')
        ih, iw = inset.shape[:2]
        edge = px(4)
        left, upper = self.width - iw - px(32), px(28)
        d.rounded_rectangle((left - edge, upper - edge, left + iw + edge, upper + ih + edge), px(10), fill=(*CARD, 235))
        layer.paste(Image.fromarray(inset), (left, upper))
        line = self._line(tuple(goals))
        lx, ly = px(60), self.height - px(58)
        d.rounded_rectangle((lx - px(24), ly - px(6), lx + line.width + px(24), ly + line.height + px(6)), px(12), fill=(*CARD, 150))
        layer.alpha_composite(line, (lx, ly))
        x = lx + line.width * min(clock, self.seconds) / self.seconds
        d.rounded_rectangle((x - px(3), ly + px(4), x + px(3), ly + line.height - px(4)), px(3), fill=(*INK, 255))
        if banner is not None:
            home, strength = banner
            colour, name = (BLUE, self.names[0]) if home else (RED, self.names[1])
            alpha = int(255 * max(0.0, min(1.0, strength)))
            bw, bh = px(760), px(92)
            bx, by = (self.width - bw) // 2, px(150)
            d.rounded_rectangle((bx, by, bx + bw, by + bh), px(16), fill=(*colour, int(0.88 * alpha)))
            text = f'GOAL   {name}'
            d.text((self.width / 2, by + bh / 2), text, font=self._fit(text, 50, True, bw - px(60)), fill=(255, 255, 255, alpha), anchor='mm')
        return np.asarray(Image.alpha_composite(frame, layer).convert('RGB'))


def inset_size(width):
    """The picture of the whole pitch in the corner of a film `width` wide: (width, height), even numbers."""
    return (int(width * 0.16) // 2 * 2, int(width * 0.12) // 2 * 2)


def save_match(path, frames, goals, names, seconds, caption, fps, pitch=PITCH):
    """A played match as an `.npz`: a row a step of `qpos`, `aim` (where the camera looks), `score`, `clock`,
    `goals_so_far` and `banner` (by the home team, strength; -1, 0 while none shows); `goals` (second, by the home team);
    `pitch` (length, width)."""
    qpos, aim, score, clock, so_far, banner = zip(*frames)
    np.savez_compressed(path, qpos=np.array(qpos), aim=np.array(aim), score=np.array(score), clock=np.array(clock), goals_so_far=np.array(so_far),
                        banner=np.array([(-1.0, 0.0) if b is None else (float(b[0]), b[1]) for b in banner]),
                        goals=np.array(goals, dtype=float).reshape(-1, 2), names=np.array(names), seconds=seconds, caption=caption, fps=fps,
                        pitch=np.array(pitch, dtype=float))


def match_pitch(path):
    """The pitch (length, width) of a match `save_match` kept; one kept before the `pitch` setting was played on the usual one."""
    m = np.load(path)
    return tuple(float(side) for side in m['pitch']) if 'pitch' in m else PITCH


def load_match(path):
    """`save_match`'s file back: (frames, goals, names, seconds, caption, fps)."""
    m = np.load(path)
    banner = [None if home < 0 else (bool(home), float(strength)) for home, strength in m['banner']]
    frames = [(q, tuple(a), (int(s[0]), int(s[1])), float(c), int(g), b)
              for q, a, s, c, g, b in zip(m['qpos'], m['aim'], m['score'], m['clock'], m['goals_so_far'], banner)]
    goals = [(float(when), bool(home)) for when, home in m['goals']]
    return frames, goals, tuple(str(name) for name in m['names']), float(m['seconds']), str(m['caption']), int(m['fps'])


def render_part(job):
    """One process's part of a film: the frames `job['frames']` (each: qpos, aim, score, clock, goals so far, banner)
    drawn and encoded into `job['out']`. Returns the number of frames."""
    import imageio_ffmpeg
    width, height = job['size']
    studio = Studio(mujoco.MjModel.from_binary_path(job['model']), width, height, job['inset'])
    graphics = Graphics(width, height, job['names'], job['seconds'], job['caption'])
    writer = imageio_ffmpeg.write_frames(job['out'], (width, height), fps=job['fps'], codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                         macro_block_size=2, output_params=['-crf', str(job['crf']), '-preset', 'slow', '-movflags', '+faststart'])
    writer.send(None)
    above = pitch_camera(job['pitch'])
    try:
        for qpos, aim, score, clock, goals, banner in job['frames']:
            studio.pose(qpos)
            picture = studio.picture(Director.camera(aim))
            writer.send(np.ascontiguousarray(graphics.compose(picture, studio.picture(above, small=True), score, clock, job['goals'][:goals], banner)))
    finally:
        writer.close()
        studio.close()
    return len(job['frames'])


def render(frames, goals, model_path, out, size, inset, fps, names, seconds, caption='', crf=22, workers=1, pitch=PITCH):
    """Draw the recorded `frames` into `out` (H.264). With several `workers` the film is cut into as many parts,
    each drawn and encoded by a process of its own (MuJoCo draws on the CPU here), and the parts are joined."""
    import os
    import subprocess
    import imageio_ffmpeg
    job = dict(model=model_path, size=tuple(size), inset=tuple(inset), fps=fps, names=tuple(names), seconds=seconds, caption=caption, crf=crf,
               goals=tuple(goals), pitch=tuple(pitch))
    workers = max(1, min(int(workers), len(frames) // 25 or 1))
    if workers == 1:
        return render_part({**job, 'out': out, 'frames': frames})
    import multiprocessing
    bounds = [round(len(frames) * k / workers) for k in range(workers + 1)]
    parts = [f'{out}.part{k:02d}.mp4' for k in range(workers)]
    jobs = [{**job, 'out': part, 'frames': frames[a:b]} for part, a, b in zip(parts, bounds, bounds[1:])]
    listing = f'{out}.parts.txt'
    try:
        with multiprocessing.get_context('spawn').Pool(workers) as pool:
            drawn = sum(pool.map(render_part, jobs))
        with open(listing, 'w') as handle:
            handle.writelines(f"file '{os.path.abspath(part)}'\n" for part in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', listing, '-c', 'copy',
                        '-movflags', '+faststart', out], check=True)
    finally:
        for path in (*parts, listing):
            if os.path.exists(path):
                os.remove(path)
    return drawn
