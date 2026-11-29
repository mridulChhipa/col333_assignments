import math
import time
from itertools import permutations

from pyrusgeom.geom_2d import Vector2D, AngleDeg
from src.student.interface import StarterAgent, Action, Tools, note


HL, HW = 52.5, 34.0
GOAL_Y = 7.01
BOX_X, BOX_Y = 36.0, 20.16
OWN_ZONE_X = -34.0

SHOT_YS = (-6.5, -5.3, -4.0, -2.7, -1.3, 0.0, 1.3, 2.7, 4.0, 5.3, 6.5)
SHOT_NOW = 0.42
SHOT_MISS = -0.08
SHOT_GK_SHIFT = 0.6
SHOT_FIELD_SHIFT = 0.3
SHOT_RANGE = 19.0
SHOT_RANGE_W = 1.8

PASS_K = 1.6
PASS_SHIFT = 0.6
RECV_REACT = 1
KEEP_CAP = 0.92
DRIBBLE_SPEED = 0.72
SELF_DISTS = (6.5, 9.5, 13.0)
SELF_ANGS = (0.0, 22.0, -22.0, 45.0, -45.0)
SELF_MIN_X = -20.0
SELF_STAMINA = 2550.0
SELF_COST = 58.0
SELF_GK_LATE = 2

TOP_K = 10
GAMMA = 0.97
OSC_K = 0.012
OSC_OFFSET = 0.6
OSC_CAP = 0.02
PLAN_BONUS = 0.02

MARK_WEIGHTS = (2.2, 1.7, 1.3)
SWEEP_WEIGHTS = (1.3, 1.0, 1.0)
GUARD_DEPTH = 5.5
TACKLE_LOOSE_P = 0.6
TACKLE_BEHIND = 115.0


def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def _angle(ax, ay, bx, by):
    return math.degrees(math.atan2(by - ay, bx - ax))


def _goal_angle(x, y):
    return math.atan2(-y, HL - x)


def _polar(x, y, r, rad):
    return x + r * math.cos(rad), y + r * math.sin(rad)


def _ring(x, y, r, n):
    return [(p.x(), p.y()) for p in Tools.points_around(Vector2D(x, y), r, n)]


def _nearest(players, x, y):
    best, best_d = None, math.inf
    for p in players:
        d = _dist(p[1], p[2], x, y)
        if d < best_d:
            best, best_d = p, d
    return best, best_d


def _sig(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _norm(a):
    a = math.fmod(a + 180.0, 360.0)
    if a < 0.0:
        a += 360.0
    return a - 180.0


def _sign(v):
    return 1.0 if v >= 0.0 else -1.0


def _toward(ax, ay, bx, by, length):
    d = math.hypot(bx - ax, by - ay)
    if d < 1e-6:
        return ax, ay
    return ax + (bx - ax) * length / d, ay + (by - ay) * length / d


def _seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * vx + (py - ay) * vy) / l2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - ax - vx * t, py - ay - vy * t)


def _min_opt(values):
    return min((v for v in values if v is not None), default=None)


def _in_pitch(x, y, margin):
    return abs(x) <= HL - margin and abs(y) <= HW - margin


def _clamp_pitch(x, y, margin=1.0):
    return (max(-HL + margin, min(HL - margin, x)),
            max(-HW + margin, min(HW - margin, y)))


def _onside(x, ol):
    return x <= 0.0 or x <= ol


def _in_own_zone(x, y):
    return x < -26.0 or (x < -18.0 and abs(y) > 20.0)


def _min_success(bx):
    return 0.60 if bx < -10.0 else 0.40


ATTACK_FIT = (-0.1381, -0.2116, 4.2498, -4.1468, 2.6395, -0.0365)
DANGER_FIT = (0.2846, -0.1268, -0.1888, 1.2126, -0.0584, -0.124)


def _value_fit(coef, x, y, gx):
    dg = math.hypot(gx - x, y)
    f = (1.0, x / HL, math.exp(-dg / 6.0), math.exp(-dg / 12.0),
         math.exp(-dg / 24.0), abs(y) / HW)
    return sum(c * v for c, v in zip(coef, f))


def attack_value(x, y):
    return min(0.9, _value_fit(ATTACK_FIT, x, y, HL))


def danger_value(x, y):
    return max(0.02, _value_fit(DANGER_FIT, x, y, -HL))


class Phys:
    BINS = 21

    def __init__(self, sp):
        def g(name, default):
            try:
                v = getattr(sp, name)
            except Exception:
                return default
            return float(v) if v else default

        self.bdecay = g("ball_decay", 0.94)
        self.bmax = g("ball_speed_max", 3.0)
        self.baccel = g("ball_accel_max", 2.7)
        self.pdecay = g("player_decay", 0.4)
        self.vmax = g("player_speed_max", 1.05)
        accel = g("max_dash_power", 100.0) * g("dash_power_rate", 0.006)
        self.inertia = g("inertia_moment", 5.0)
        self.kick_r = g("kickable_area", 1.085)
        self.kpr = g("kick_power_rate", 0.027)
        self.max_power = g("max_power", 100.0)
        self.kmargin = g("kickable_margin", 0.7)
        self.psize = g("player_size", 0.3)
        self.bsize = g("ball_size", 0.085)
        self.catch_r = 1.35
        back_rate = g("back_dash_rate", 0.7)

        def dash_table(v, acc, n):
            d, tab = 0.0, [0.0]
            for _ in range(n):
                v = min(v + acc, self.vmax)
                d += v
                v *= self.pdecay
                tab.append(d)
            return tab

        self.tables = [dash_table((b - 10) / 10.0, accel, 70) for b in range(self.BINS)]
        self.back = dash_table(0.0, accel * back_rate, 12)

    def reach(self, p, tx, ty, ctrl):
        dx, dy = tx - p[1], ty - p[2]
        d = math.hypot(dx, dy)
        if d <= ctrl:
            return 0
        vx, vy = p[3], p[4]
        ux, uy = dx / d, dy / d
        dist = d - ctrl
        along = vx * ux + vy * uy
        diff = abs(_norm(p[5] - math.degrees(math.atan2(dy, dx))))
        r = ctrl / d
        tol = 12.0 if r < 0.2079 else math.degrees(math.asin(min(1.0, r)))
        turns = 0
        if diff > tol:
            if dist <= 0.45:
                return 1
            if diff > 150.0 and dist < 2.5:
                back = self.back
                k = 1
                while k < 11 and back[k] < dist:
                    k += 1
                return k
            speed = math.hypot(vx, vy)
            drift = 0.0
            inertia, dec = self.inertia, self.pdecay
            while diff > tol and turns < 5:
                diff -= 180.0 / (1.0 + inertia * speed)
                drift += along
                along *= dec
                speed *= dec
                turns += 1
            dist -= drift
            if dist <= 0.0:
                return turns
            if dist <= 0.85 and turns >= 2:
                return 2
        b = int(round(along * 10.0)) + 10
        tab = self.tables[0 if b < 0 else (20 if b > 20 else b)]
        k = int(dist / 1.06)
        if k < 1:
            k = 1
        while k < 70 and tab[k] < dist:
            k += 1
        return turns + k

    def first_reach(self, p, path, ctrl, start, react, box=0):
        px, py = p[1], p[2]
        vm, catch, reach = self.vmax, self.catch_r, self.reach
        for t in range(start, len(path)):
            qx, qy = path[t]
            c = ctrl
            if box and abs(qy) < BOX_Y and (qx > BOX_X if box > 0 else qx < -BOX_X):
                c = catch
            avail = t - react
            d = math.hypot(qx - px, qy - py) - c
            if avail <= 0:
                if d <= 0.0:
                    return t
                continue
            if d > vm * avail + 1.2:
                continue
            if reach(p, qx, qy, c) <= avail:
                return t
        return None

    def min_slack(self, p, path, ctrl, start, end, react, box=0):
        px, py = p[1], p[2]
        vm, catch = self.vmax, self.catch_r
        best = None
        for t in range(start, min(end, len(path) - 1) + 1):
            qx, qy = path[t]
            c = ctrl
            if box and abs(qy) < BOX_Y and (qx > BOX_X if box > 0 else qx < -BOX_X):
                c = catch
            avail = t - react
            d = math.hypot(qx - px, qy - py) - c
            lb = (d - 1.2) / vm - avail
            if best is not None and lb >= best:
                continue
            if lb >= 4.0:
                continue
            s = self.reach(p, qx, qy, c) - avail
            if best is None or s < best:
                best = s
                if best <= -3:
                    break
        return best

    def flight(self, bx, by, ux, uy, speed, delay, horizon=40):
        path = [(bx, by)] * (delay + 1)
        x, y, v = bx, by, speed
        dec = self.bdecay
        for _ in range(horizon):
            x += ux * v
            y += uy * v
            v *= dec
            if x > HL or x < -HL or y > HW or y < -HW:
                return path, (x, y)
            path.append((x, y))
            if v < 0.2:
                break
        return path, None

    def coast(self, p):
        dec = self.pdecay
        return (p[0], p[1] + p[3], p[2] + p[4], p[3] * dec, p[4] * dec, p[5], p[6])

    def kick_rate(self, kicker, bx, by):
        d = math.hypot(bx - kicker[1], by - kicker[2])
        diff = abs(_norm(_angle(kicker[1], kicker[2], bx, by) - kicker[5]))
        r = self.kpr * (1.0 - 0.25 * diff / 180.0
                        - 0.25 * max(0.0, d - self.psize - self.bsize) / self.kmargin)
        return max(r, 0.0)

    def max_kick_speed(self, krate, bvx, bvy, ang):
        acc = min(self.max_power * krate, self.baccel)
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        uc = ux * bvx + uy * bvy
        disc = uc * uc - (bvx * bvx + bvy * bvy) + acc * acc
        if disc < 0.0:
            return 0.0
        s = uc + math.sqrt(disc)
        if s <= 0.0:
            return 0.0
        return min(s, self.bmax)

    def arrive_steps(self, speed, dist):
        q = self.bdecay
        rest = 1.0 - dist * (1.0 - q) / speed
        if rest <= 0.0:
            return None
        return max(1, int(math.ceil(math.log(rest) / math.log(q) - 1e-9)))


_A2D_KNOTS = (-0.5, -0.25, 0.25)
_A2D_FIT = {
    "dx2": (-18.08, 33.21, -0.35, 2.75, -0.64, 0.16, 1.39, 17.38, 2.4, -1.89, -9.14, -2.45, -4.72, -37.14, 0.71, 7.22),
    "dy2": (-3.9, -3.86, 14.05, -3.51, 5.21, 2.07, -6.65, -3.46, -7.51, -0.04, 3.82, 2.06, 2.26, 0.96, 5.11, -2.76),
    "x3": (-10.79, 42.27, -1.09, 5.76, 0.2, -7.14, 3.27, 14.53, -0.89, -4.37, -3.51, 18.99, -0.65, 0.25, -28.8, -7.23),
    "y3": (-12.83, -12.18, 13.74, -3.7, 5.03, 3.49, -0.08, 3.35, -12.3, -0.06, 2.31, 15.05, 10.36, 15.23, -1.19, -23.88),
    "x5": (5.26, 41.07, -0.16, 7.77, -0.25, -7.06, 0.54, -4.58, 2.41, 9.06, 18.8, -3.29, -23.44, -14.32, 0.72, 10.78),
    "y5": (0.73, 0.8, 5.54, -0.9, 10.49, -1.23, -6.18, -3.5, 5.95, 6.82, 2.31, 12.46, -7.1, 1.6, -20.76, 0.36),
}


def _a2d_basis(bx, by):
    u = max(-1.0, min(1.0, bx / HL))
    v = max(-1.0, min(1.0, by / HW))
    f = [1.0, u, v, abs(v), max(-0.45, min(0.45, v)), u ** 3, u * u * v]
    for k in _A2D_KNOTS:
        h = max(0.0, u - k)
        f += [h, h * v, h * abs(v)]
    return f


class A2DModel:
    BLOCK_DRIBBLE = 0.7

    def __init__(self):
        self.cache = {}

    def formation(self, bx, by):
        key = (int(round(bx * 2.0)), int(round(by * 2.0)))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        W = _A2D_FIT
        f, m = _a2d_basis(bx, by), _a2d_basis(bx, -by)
        dot = lambda w, g: sum(a * b for a, b in zip(w, g))
        out = [(dot(W["dx2"], f), dot(W["dy2"], f)),
               (dot(W["x3"], f), dot(W["y3"], f)),
               (dot(W["x3"], m), -dot(W["y3"], m)),
               (dot(W["x5"], f), dot(W["y5"], f))]
        if len(self.cache) > 6000:
            self.cache.clear()
        self.cache[key] = out
        return out

    def homes(self, bx, by, our_line):
        pts = self.formation(-bx, -by)
        lo = our_line + 0.5
        return {k + 2: (max(-px, lo), -py) for k, (px, py) in enumerate(pts)}

    def block_skip_x(self, bx, by, our_line):
        s2 = min(self.formation(-bx, -by)[0][0], -our_line - 0.5)
        return -(s2 + 10.0)

    def blocker(self, bx, by, opps, our_line):
        skip = self.block_skip_x(bx, by, our_line)
        d = math.hypot(HL - bx, by)
        if d < 1e-6:
            return None
        vx = self.BLOCK_DRIBBLE * (HL - bx) / d
        vy = self.BLOCK_DRIBBLE * (-by) / d
        field = [o for o in opps if not o[6]]
        fx, fy = bx, by
        for k in range(1, 40):
            fx += vx
            fy += vy
            if abs(fx) > HL or abs(fy) > HW:
                return None
            if fx < skip:
                continue
            for o in field:
                if int(math.hypot(o[1] - fx, o[2] - fy)) <= k:
                    return (o[0], fx, fy)
        return None

    @staticmethod
    def goalie_spot(rx, ry):
        d = math.hypot(rx - HL, ry)
        if d < 1e-6:
            return HL - 1.0, 0.0
        k = min(6.0, max(1.5, 0.15 * d))
        return HL + (rx - HL) * k / d, ry * k / d

    def respond(self, cx, rx, ry, T, chasers):
        homes = self.homes(rx, ry, cx.our_line)
        blk = self.blocker(rx, ry, cx.opps, cx.our_line)
        out = []
        for o in cx.opps:
            u, x, y = o[0], o[1], o[2]
            stop = 0.0
            if o[6]:
                gx, gy = self.goalie_spot(rx, ry)
                step = 0.6
            elif u in chasers:
                gx, gy, step, stop = rx, ry, 0.82, 1.85
            elif blk is not None and blk[0] == u:
                gx, gy, step, stop = blk[1], blk[2], 0.85, 1.5
            else:
                gx, gy = homes.get(u) or (x + o[3] * 1.6, y + o[4] * 1.6)
                step = 0.8
            d = math.hypot(gx - x, gy - y)
            mv = min(max(0.0, d - stop), step * T)
            if d > 1e-6:
                x += (gx - x) * mv / d
                y += (gy - y) * mv / d
            out.append((u, x, y, 0.0, 0.0, math.degrees(math.atan2(ry - y, rx - x)), o[6]))
        return out


class Snap:
    __slots__ = ("cycle", "bx", "by", "bvx", "bvy", "me", "mates", "keeper",
                 "opps", "gk", "path", "t_mate", "t_opp", "first_mate",
                 "first_opp", "t_us", "t_them", "kick_mate", "kick_opp",
                 "opp_d", "owner", "ol", "our_line", "pass_mate", "pass_t", "cache")


def _player(p, gk):
    pos, vel = p.position, p.velocity
    return (p.uniform_number, pos.x(), pos.y(), vel.x(), vel.y(), float(p.body_direction), gk)


def build_snap(agent, ph):
    wm = agent.wm
    s = Snap()
    s.cycle = wm.cycle
    b, v = wm.ball.position, wm.ball.velocity
    s.bx, s.by, s.bvx, s.bvy = b.x(), b.y(), v.x(), v.y()
    s.cache = {}

    our_gk = wm.our_goalie_uniform_number
    mates, seen, s.keeper = [], set(), None
    for p in [wm.self] + list(wm.teammates):
        u = p.uniform_number
        if u <= 0 or u in seen:
            continue
        seen.add(u)
        if p.is_goalie or u == our_gk:
            s.keeper = _player(p, True)
        else:
            mates.append(_player(p, False))
    mates.sort()
    s.mates = mates
    s.me = next((m for m in mates if m[0] == wm.self.uniform_number), None)

    their_gk = wm.their_goalie_uniform_number
    opps, seen, s.gk = [], set(), None
    for p in wm.opponents:
        u = p.uniform_number
        if u <= 0 or u in seen:
            continue
        seen.add(u)
        gk = bool(p.is_goalie) or u == their_gk
        t = _player(p, gk)
        opps.append(t)
        if gk:
            s.gk = t
    opps.sort()
    s.opps = opps

    path, x, y, vx, vy = [], s.bx, s.by, s.bvx, s.bvy
    for _ in range(41):
        path.append((x, y))
        x += vx
        y += vy
        vx *= ph.bdecay
        vy *= ph.bdecay
    s.path = path

    kr = ph.kick_r

    def reach(p, box):
        t = ph.first_reach(p, path, kr, 0, 0, box)
        return 99 if t is None else t

    def fastest(players, t):
        return min(players, key=lambda p: (t[p[0]], _dist(p[1], p[2], s.bx, s.by), p[0]))[0]

    s.t_mate = {m[0]: reach(m, 0) for m in mates}
    s.t_opp = {o[0]: reach(o, 1 if o[6] else 0) for o in opps}
    s.first_mate = fastest(mates, s.t_mate) if mates else None
    s.t_us = s.t_mate[s.first_mate] if mates else 99
    s.first_opp = fastest(opps, s.t_opp) if opps else None
    s.t_them = s.t_opp[s.first_opp] if opps else 99

    s.kick_mate = None
    if wm.self.is_kickable and s.me is not None:
        s.kick_mate = s.me[0]
    elif wm.kickable_teammate_existance:
        m, d = _nearest(mates, s.bx, s.by)
        if d <= kr + 0.2:
            s.kick_mate = m[0]
    near_opp, s.opp_d = _nearest(opps, s.bx, s.by)
    s.kick_opp = None
    if wm.kickable_opponent_existance and s.opp_d <= ph.catch_r + 0.2:
        s.kick_opp = near_opp[0]

    our_kick = (wm.last_kick_side == wm.our_side
                and math.hypot(s.bvx, s.bvy) > 0.6)
    s.pass_mate, s.pass_t = None, 99
    if our_kick and s.kick_mate is None and mates:
        kicker_u = wm.last_kicker_uniform_number
        runners = [m for m in mates if m[0] != kicker_u] or mates
        s.pass_mate = fastest(runners, s.t_mate)
        if s.t_mate.get(kicker_u, 99) < s.t_mate[s.pass_mate]:
            s.pass_mate = kicker_u
        s.pass_t = s.t_mate[s.pass_mate]

    contested = s.kick_opp is not None or (s.t_them <= 1 and s.opp_d < 2.2)
    pass_alive = our_kick and s.pass_mate is not None and s.pass_t <= s.t_them + 1
    if s.kick_mate is not None:
        s.owner = "them" if contested and s.bx < 0.0 else "us"
    elif s.kick_opp is not None:
        s.owner = "them"
    elif pass_alive:
        s.owner = "us"
    else:
        ctrl_x = s.path[min(s.t_us, len(s.path) - 1)][0]
        if ctrl_x < -12.0 and s.t_us > 2 and s.t_them <= s.t_us + 2:
            s.owner = "them"
        elif our_kick:
            s.owner = "us" if s.t_us <= s.t_them + 1 else "them"
        else:
            s.owner = "us" if s.t_us < s.t_them else "them"

    xs = sorted((o[1] for o in opps), reverse=True)
    second = xs[1] if len(xs) > 1 else (xs[0] if xs else 0.0)
    s.ol = max(second, s.bx, 0.0)
    ours = sorted([m[1] for m in mates] + ([s.keeper[1]] if s.keeper else []))
    deep = ours[1] if len(ours) > 1 else (ours[0] if ours else 0.0)
    s.our_line = min(deep, s.bx, 0.0)
    return s


class Ctx:
    __slots__ = ("bx", "by", "kicker", "recv", "recv_all", "opps", "keeper",
                 "ol", "our_line", "engaged", "pressured", "imm_press", "v1",
                 "zone", "hold_pen", "prev", "light", "weak", "plan", "cycle",
                 "prev_dec", "stamina")


class Cand:
    __slots__ = ("kind", "mode", "tx", "ty", "speed", "delay", "n", "recv",
                 "rx", "ry", "rt", "p", "vs", "vf", "value", "opps", "depth")

    def __init__(self, kind, mode, tx, ty, speed, delay):
        self.kind, self.mode, self.tx, self.ty = kind, mode, tx, ty
        self.speed, self.delay, self.n = speed, delay, 1
        self.recv, self.rx, self.ry, self.rt = None, tx, ty, 0
        self.p, self.vs, self.vf, self.value = 1.0, 0.0, 0.0, -1.0
        self.opps, self.depth = None, 1


class Planner:
    HOLD_T = 3

    def __init__(self, ph, a2d):
        self.ph = ph
        self.a2d = a2d

    def leaf(self, rx, ry, opps):
        near, crowd = 99.0, 0
        for o in opps:
            d = math.hypot(o[1] - rx, o[2] - ry)
            if d < near:
                near = d
            if d < 4.5:
                crowd += 1
        pk = KEEP_CAP * _sig(1.35 * (near - 2.1)) * (0.92 ** max(0, crowd - 1))
        return pk * attack_value(rx, ry) - 0.55 * (1.0 - pk) * danger_value(rx, ry)

    @staticmethod
    def lost_value(x, y, out=False):
        if out:
            if x >= HL:
                return -0.02
            if x <= -HL:
                return -0.15
            return -0.65 * danger_value(x, y)
        return -danger_value(x, y)

    def _race(self, cx, path, ctrl, t_r, gk_late=0):
        ph = self.ph
        p, t_fail, chasers = 1.0, None, set()
        for o in cx.opps:
            t_o = ph.first_reach(o, path, ctrl, 1, 0, 1 if o[6] else 0)
            if t_o is None:
                continue
            if t_fail is None or t_o < t_fail:
                t_fail = t_o
            if t_r is not None:
                m = t_o - t_r - (gk_late if o[6] else 0)
                if m < 6:
                    p *= _sig(PASS_K * (m + PASS_SHIFT))
                if m < 3 or t_o <= 3:
                    chasers.add(o[0])
        return p, t_fail, chasers

    def _settle(self, cx, c, path, recv, t_r, p, t_fail, chasers, back_pen):
        rx, ry = path[t_r]
        c.recv, c.rx, c.ry, c.rt, c.p = recv, rx, ry, t_r, p
        fail = path[min(t_fail, t_r)] if t_fail is not None else path[t_r]
        c.vf = self.lost_value(fail[0], fail[1])
        c.opps = self.a2d.respond(cx, rx, ry, t_r, chasers)
        c.vs = self.leaf(rx, ry, c.opps)
        gain = rx - cx.bx
        if gain > 2.0:
            c.vs += 0.0022 * min(25.0, gain)
        elif back_pen and gain < -3.0 and not cx.pressured:
            c.vs += 0.005 * max(-18.0, gain + 3.0)
        c.value = p * c.vs + (1.0 - p) * c.vf
        return c

    def eval_kick(self, cx, kind, tx, ty, speed, delay, mode):
        ph = self.ph
        bx, by = cx.bx, cx.by
        if delay > 0 and cx.imm_press:
            return None
        dx, dy = tx - bx, ty - by
        d = math.hypot(dx, dy)
        if d < 1.0 or speed < 0.5:
            return None
        path, out = ph.flight(bx, by, dx / d, dy / d, speed, delay)
        last = len(path) - 1
        t0 = delay + 1

        t_r, recv = None, None
        for m in cx.recv:
            t = ph.first_reach(ph.coast(m), path, ph.kick_r, t0, RECV_REACT)
            if t is not None and (t_r is None or t < t_r):
                t_r, recv = t, m
        if kind != "clear" and t_r is None:
            return None

        horizon = t_r if t_r is not None else last
        if cx.keeper is not None and horizon >= t0:
            tk = ph.first_reach(cx.keeper, path[:horizon + 1], ph.kick_r, t0, 0, -1)
            if tk is not None and path[tk][0] < -BOX_X + 2.0 and abs(path[tk][1]) < BOX_Y + 2.0:
                return None

        c = Cand(kind, mode, tx, ty, speed, delay)
        if mode == "kick":
            c.n = ph.arrive_steps(speed, d) or 1
        opp_ctrl = ph.kick_r if kind == "clear" else ph.kick_r + (0.20 if bx < 0.0 else 0.14)
        p, t_fail, chasers = self._race(cx, path, opp_ctrl, t_r)

        if t_r is None:
            if t_fail is not None:
                fx, fy = path[t_fail]
                c.vf = self.lost_value(fx, fy)
            elif out is not None:
                fx, fy = out
                c.vf = self.lost_value(fx, fy, True)
            else:
                fx, fy = path[-1]
                c.vf = 0.5 * attack_value(fx, fy) - 0.5 * danger_value(fx, fy)
            c.p, c.vs = 0.0, 0.0
            c.rx, c.ry, c.rt = path[-1][0], path[-1][1], last
            c.value = c.vf
            if (t_fail is None or t_fail >= 8) and fx - bx > 15.0:
                c.value += 0.006 * (fx - bx - 15.0)
            return c

        rx, ry = path[t_r]
        if kind != "clear" and (p < _min_success(bx)
                                or _dist(rx, ry, tx, ty) > 6.5
                                or path[min(t_r + 1, last)][0] - rx > 1.85):
            return None
        return self._settle(cx, c, path, recv[0], t_r, p, t_fail, chasers, True)

    def eval_shot(self, cx, ty, speed, delay, mode):
        ph = self.ph
        bx, by = cx.bx, cx.by
        if delay > 0 and cx.imm_press:
            return None
        dx, dy = HL - bx, ty - by
        d = math.hypot(dx, dy)
        if d < 1.0 or dx <= 0.5:
            return None
        ux, uy = dx / d, dy / d
        path = [(bx, by)] * (delay + 1)
        x, y, v = bx, by, speed
        t_goal = None
        for _ in range(40):
            x += ux * v
            y += uy * v
            v *= ph.bdecay
            path.append((x, y))
            if x >= HL:
                t_goal = len(path) - 1
                break
            if v < 0.3:
                break
        if t_goal is None:
            return None
        cross = by + uy * (HL - bx) / ux if abs(ux) > 1e-6 else by
        e = 0.25 + 0.04 * d
        p = max(0.0, min(1.0, (GOAL_Y - 0.14 - abs(cross) + e) / (2.0 * e)))
        if p <= 0.0:
            return None
        for o in cx.opps:
            if o[6]:
                if math.hypot(o[1] - bx, o[2] - by) <= ph.catch_r + 0.15:
                    return None
                gy_pred = o[2] + 2.5 * o[4] + 0.12 * by
                gk_p = (o[0], o[1] + 2.0 * o[3], o[2] + 2.0 * o[4], o[3], o[4], o[5], True)
                s = ph.min_slack(gk_p, path, ph.kick_r, 1, t_goal, 1, 1)
                if s is not None:
                    if abs(cross - gy_pred) > abs(-cross - gy_pred) + 1.0:
                        s += 0.75
                    elif abs(by) > 3.5 and _sign(cross) == _sign(by):
                        s -= 0.45
                    if s < 4:
                        p *= _sig(1.5 * (s + SHOT_GK_SHIFT))
            else:
                s = ph.min_slack(o, path, ph.kick_r, 1, t_goal, 1, 0)
                if s is not None and s < 4:
                    p *= _sig(1.5 * (s + SHOT_FIELD_SHIFT))
        p *= _sig(-(d - SHOT_RANGE) / SHOT_RANGE_W)
        if p < 0.12:
            return None
        c = Cand("shot", mode, HL, ty, speed, delay)
        c.p, c.vs, c.vf = p, 1.0, SHOT_MISS
        c.rx, c.ry, c.rt = HL, cross, t_goal
        c.value = p + (1.0 - p) * SHOT_MISS
        return c

    def eval_dribble(self, cx, ex, ey):
        ph = self.ph
        bx, by = cx.bx, cx.by
        if cx.imm_press:
            return None
        r = math.hypot(ex - bx, ey - by)
        if r < 1.0 or not _in_pitch(ex, ey, 1.5):
            return None
        k = cx.keeper
        if k is not None and ex < -BOX_X + 2.0 and abs(ey) < BOX_Y and _dist(k[1], k[2], ex, ey) < 4.5:
            return None
        turns = 0 if abs(_norm(_angle(bx, by, ex, ey) - cx.kicker[5])) <= 25.0 else 1
        H = min(int(math.ceil(r / DRIBBLE_SPEED)), 5) + turns
        ux, uy = (ex - bx) / r, (ey - by) / r
        pts = [(bx, by)] * turns
        for step in range(1, H - turns + 1):
            s = min(r, DRIBBLE_SPEED * step)
            pts.append((bx + ux * s, by + uy * s))

        ctrl = ph.kick_r + 0.3
        skip_x = self.a2d.block_skip_x(bx, by, cx.our_line)
        p, worst, wt, chasers = 1.0, None, 0, set()
        ahead_clear = True
        for o in cx.opps:
            if o[6]:
                continue
            eng = o[0] in cx.engaged
            ox, oy = o[1], o[2]
            od = math.hypot(ox - bx, oy - by)
            if od < 11.0 and (ox - bx) * ux + (oy - by) * uy > 0.70 * od:
                ahead_clear = False
            m_min, m_t = None, 0
            for t, (x, y) in enumerate(pts, 1):
                dd = math.hypot(x - ox, y - oy) - ctrl
                unblocked = (x < skip_x and not eng)
                if unblocked and dd > 3.4:
                    continue
                if dd > 1.05 * t + 3.5:
                    continue
                rc = ph.reach(o, x, y, ctrl)
                if not unblocked:
                    m = rc - t + (0 if eng else 1)
                elif rc <= 3:
                    m = rc - t + 1
                else:
                    continue
                if m_min is None or m < m_min:
                    m_min, m_t = m, t
            if m_min is None:
                continue
            if m_min < 5:
                p *= _sig(1.5 * (m_min + 0.4))
            if m_min < 2:
                chasers.add(o[0])
            if worst is None or m_min < worst:
                worst, wt = m_min, m_t

        c = Cand("dribble", "dribble", ex, ey, DRIBBLE_SPEED, turns)
        c.recv, c.rx, c.ry, c.rt, c.p = cx.kicker[0], ex, ey, H, p
        fx, fy = pts[max(0, wt - 1)] if worst is not None else pts[-1]
        c.vf = self.lost_value(fx, fy)
        c.opps = self.a2d.respond(cx, ex, ey, H, chasers | cx.engaged)
        c.vs = self.leaf(ex, ey, c.opps) - 0.005 * turns
        gain = ex - bx
        if gain > 1.5 and ahead_clear:
            c.vs += 0.018 * (gain / r)
        elif gain < -1.5 and not cx.pressured:
            c.vs += 0.010 * (gain + 1.5)
        elif gain < -0.5 and bx > 0.0:
            c.vs += 0.008 * gain
        c.value = p * c.vs + (1.0 - p) * c.vf
        return c

    def eval_self(self, cx, tx, ty):
        ph = self.ph
        bx, by = cx.bx, cx.by
        tx, ty = _clamp_pitch(tx, ty, 2.0)
        dx, dy = tx - bx, ty - by
        d = math.hypot(dx, dy)
        if d < 4.0:
            return None
        late = ph.coast(cx.kicker)
        n = 1 + ph.reach(late, tx, ty, 0.5)
        if cx.stamina is not None and cx.stamina < SELF_STAMINA + SELF_COST * n:
            return None
        q = ph.bdecay
        speed = d * (1.0 - q) / (1.0 - q ** n)
        if speed < 0.6 or speed > cx.v1(_angle(bx, by, tx, ty)):
            return None
        path, _ = ph.flight(bx, by, dx / d, dy / d, speed, 0)
        t_r = ph.first_reach(late, path, ph.kick_r, 2, 1)
        if t_r is None:
            return None
        p, t_fail, chasers = self._race(cx, path, ph.kick_r + 0.14, t_r, SELF_GK_LATE)
        if p < _min_success(bx):
            return None
        c = Cand("self", "kick", tx, ty, speed, 0)
        c.n = n
        return self._settle(cx, c, path, cx.kicker[0], t_r, p, t_fail, chasers | cx.engaged, False)

    def eval_hold(self, cx):
        ph = self.ph
        bx, by = cx.bx, cx.by
        tp = 99
        for o in cx.opps:
            if math.hypot(o[1] - bx, o[2] - by) > 12.0:
                continue
            t = ph.reach(o, bx, by, ph.kick_r + 0.3)
            if t < tp:
                tp = t
        pk = 0.08 if (cx.imm_press or tp <= 2) else _sig(1.6 * (tp - 2.5))
        c = Cand("hold", "hold", bx, by, 0.0, 0)
        c.recv, c.rx, c.ry, c.p = cx.kicker[0], bx, by, pk
        c.opps = self.a2d.respond(cx, bx, by, self.HOLD_T, cx.engaged)
        c.vs, c.vf = GAMMA * self.leaf(bx, by, c.opps), -danger_value(bx, by)
        solo = bx >= max((m[1] for m in cx.recv), default=-50.0) - 1.0
        pen = 0.042 if solo else 0.024
        c.value = pk * c.vs + (1.0 - pk) * c.vf - pen - cx.hold_pen
        return c

    def generate(self, cx, out, timeout):
        bx, by = cx.bx, cx.by
        light = cx.light
        if not cx.zone and not cx.imm_press:
            out.append(self.eval_hold(cx))

        for m in cx.recv:
            self._add_pass(cx, out, "pass", m[1] + 2.0 * m[3], m[2] + 2.0 * m[4])
        if timeout():
            return

        if cx.zone or (cx.imm_press and bx < 8.0):
            self._clears(cx, out)

        if not cx.imm_press:
            def backward(x):
                return bx > -15.0 and x < bx - 1.5 and not cx.pressured

            body_rad = math.radians(cx.kicker[5])
            goal_rad = _goal_angle(bx, by)
            for r in (5.0, 8.0):
                for rad in (0.0, goal_rad, body_rad):
                    fx, fy = _polar(bx, by, r, rad)
                    if not (cx.zone and fx < bx) and not backward(fx):
                        c = self.eval_dribble(cx, fx, fy)
                        if c is not None:
                            out.append(c)
            for r in (4.5, 7.5):
                for ex, ey in _ring(bx, by, r, 6 if light else 10):
                    if (cx.zone and abs(_angle(bx, by, ex, ey)) > 85.0) or backward(ex):
                        continue
                    c = self.eval_dribble(cx, ex, ey)
                    if c is not None:
                        out.append(c)
                if timeout():
                    return
            if bx > SELF_MIN_X and not cx.zone:
                self._selfs(cx, out)

        n_ring = 4 if light else 8
        for r in (4.0, 8.0):
            for m in cx.recv:
                for px, py in _ring(m[1], m[2], r, n_ring):
                    self._add_pass(cx, out, "pass", px, py)
                if timeout():
                    return

        cap = cx.ol - 0.5
        weak = cx.weak
        for m in cx.recv:
            if m[1] < bx - 6.0:
                continue
            for tx, ty in ((m[1] + 9.0, m[2]), (m[1] + 13.0, m[2] + 3.0 * weak),
                           (m[1] + 7.0, m[2] + 6.0 * weak)):
                self._add_pass(cx, out, "through", min(tx, cap), ty)
        if abs(by) >= 6.0:
            for yy in (6.0, 14.0, 21.0):
                for ddx in (6.0, 15.0):
                    self._add_pass(cx, out, "switch", min(bx + ddx, cap), weak * yy)
        if timeout():
            return

        if bx > 28.0 and abs(by) > 9.0:
            for x in (36.0, 40.0, 43.5, 46.5):
                for y in (-8.0, -4.0, 0.0, 4.0, 8.0):
                    self._add_pass(cx, out, "cutback", x, y)
            if timeout():
                return

        if not cx.zone and bx < -22.0:
            self._clears(cx, out)

    def _shots(self, cx, ys):
        bx, by = cx.bx, cx.by
        if math.hypot(HL - bx, by) > 29.0:
            return None
        best = None
        for ty in ys:
            v1 = cx.v1(_angle(bx, by, HL, ty))
            opts = []
            if v1 >= 1.55:
                opts.append((v1, 0, "one"))
            if not cx.light and not cx.imm_press and v1 < 2.65:
                opts.append((2.9, 1, "kick"))
            for speed, delay, mode in opts:
                c = self.eval_shot(cx, ty, speed, delay, mode)
                if c is not None:
                    if mode == "one" and c.p >= 0.35:
                        c.value += 0.02
                    if best is None or c.value > best.value:
                        best = c
        return best

    def _add_pass(self, cx, out, kind, tx, ty):
        ph = self.ph
        tx, ty = _clamp_pitch(tx, ty, 1.0)
        bx, by = cx.bx, cx.by
        d = math.hypot(tx - bx, ty - by)
        if d < 2.0 or d > 46.0:
            return
        if cx.zone and tx < bx + 1.0:
            return
        if bx < -28.0 and tx < -12.0 and abs(ty) < 12.0 and abs(ty) < abs(by) - 1.0:
            return
        v1 = cx.v1(_angle(bx, by, tx, ty))
        want = min(ph.bmax, 1.15 + 0.062 * d)
        if want <= v1 + 1e-6:
            options = [(want, 0)]
        else:
            options = []
            if not cx.light and not cx.imm_press and not cx.pressured:
                options.append((want, 1 if want <= 2.55 else 2))
            if v1 >= 1.35:
                options.append((v1, 0))
        for speed, delay in options:
            c = self.eval_kick(cx, kind, tx, ty, speed, delay, "kick")
            if c is not None:
                out.append(c)

    def _clears(self, cx, out):
        bx, by = cx.bx, cx.by
        targets = []
        for sgn in (-1.0, 1.0):
            targets.append((min(bx + 32.0, 32.0), sgn * 26.0))
            targets.append((min(bx + 24.0, 32.0), sgn * 30.5))
        if bx < -28.0:
            side = _sign(by) if abs(by) > 4.0 else 1.0
            targets += [(min(bx + 28.0, 18.0), -side * 28.0),
                        (min(bx + 36.0, 26.0), side * 31.0),
                        (4.0, -side * 20.0)]
        for tx, ty in targets:
            v1 = cx.v1(_angle(bx, by, tx, ty))
            if v1 < 1.2:
                continue
            c = self.eval_kick(cx, "clear", tx, ty, v1, 0, "one")
            if c is not None:
                out.append(c)

    def _selfs(self, cx, out):
        base = _goal_angle(cx.bx, cx.by)
        for r in SELF_DISTS:
            for a in SELF_ANGS:
                c = self.eval_self(cx, *_polar(cx.bx, cx.by, r, base + math.radians(a)))
                if c is not None:
                    out.append(c)

    def expand(self, cx, c):
        ph = self.ph
        rx, ry = c.rx, c.ry
        base = math.degrees(_goal_angle(rx, ry))
        kicker = (c.recv, rx, ry, 0.0, 0.0, base, False)

        step_m = 0.8 * min(max(1, c.rt), 7)
        recv = []
        for m in cx.recv_all:
            if m[0] == c.recv:
                continue
            tx = min(cx.ol - 0.6, max(m[1], rx + 8.0)) if m[1] >= cx.bx - 12.0 else m[1] + 0.5 * (rx - cx.bx)
            ty = m[2]
            mx, my = _toward(m[1], m[2], tx, ty, min(step_m, _dist(m[1], m[2], tx, ty)))
            if _onside(mx, cx.ol):
                recv.append((m[0], mx, my, 0.0, 0.0, m[5], False))

        n = Ctx()
        n.bx, n.by = rx, ry
        n.kicker = kicker
        n.recv = recv
        n.opps = c.opps
        n.keeper = cx.keeper
        n.our_line = cx.our_line
        n.engaged = {o[0] for o in c.opps if math.hypot(o[1] - rx, o[2] - ry) < 3.5}
        n.pressured = bool(n.engaged)
        n.imm_press = any(math.hypot(o[1] - rx, o[2] - ry) < 1.4 for o in c.opps)
        n.v1 = lambda ang: 2.45
        n.stamina = None

        best = self.leaf(rx, ry, c.opps)
        best_kick = None
        if math.hypot(HL - rx, ry) < 28.0:
            for ty in (-6.2, -4.2, -2.0, 0.0, 2.0, 4.2, 6.2):
                s = self.eval_shot(n, ty, 2.6, 0, "one")
                if s is not None and s.value > best:
                    best = s.value
        for m in n.recv:
            for tx, ty in [(m[1], m[2])] + _ring(m[1], m[2], 5.5, 4):
                tx, ty = _clamp_pitch(tx, ty, 1.0)
                d = math.hypot(tx - rx, ty - ry)
                if d < 2.0 or tx < rx - 2.0:
                    continue
                want = min(ph.bmax, 1.45 + 0.062 * d)
                k = self.eval_kick(n, "pass", tx, ty, min(want, 2.55), 0, "kick")
                if k is not None and k.value > best:
                    best, best_kick = k.value, k
        for off in (-60.0, -25.0, 0.0, 25.0, 60.0):
            ex, ey = _polar(rx, ry, 5.0, math.radians(base + off))
            if ex < rx - 1.0:
                continue
            dr = self.eval_dribble(n, ex, ey)
            if dr is not None and dr.value > best:
                best = dr.value
        if rx > SELF_MIN_X and not n.imm_press and not _in_own_zone(rx, ry):
            for off in (-30.0, 0.0, 30.0):
                sp = self.eval_self(n, *_polar(rx, ry, 10.0, math.radians(base + off)))
                if sp is not None and sp.value > best:
                    best = sp.value
        if (best_kick is not None and rx > 5.0 and best_kick.rx > 8.0
                and math.hypot(HL - best_kick.rx, best_kick.ry) < 32.0):
            n.bx, n.by = best_kick.rx, best_kick.ry
            for ty in (-5.5, -2.5, 0.0, 2.5, 5.5):
                shot = self.eval_shot(n, ty, 2.6, 0, "one")
                if shot is not None and GAMMA * shot.value > best:
                    best = GAMMA * shot.value
        return GAMMA * best

    def search(self, cx, t_end=None):
        if t_end is None:
            timeout = lambda: False
        else:
            timeout = lambda: time.perf_counter() > t_end
        cands = []
        shot = self._shots(cx, SHOT_YS if not cx.light else (-5.8, -3.0, 0.0, 3.0, 5.8))
        if shot is not None:
            if not cx.light and shot.p >= SHOT_NOW:
                return shot, [shot]
            cands.append(shot)
        self.generate(cx, cands, timeout)
        if not cands:
            return None, cands
        if cx.prev is not None:
            px, py = cx.prev
            for c in cands:
                if c.kind == "dribble" and _dist(c.tx, c.ty, px, py) < 2.5:
                    c.value += 0.008
        cands.sort(key=lambda c: -self._pen(cx, c, c.value))
        if cx.light:
            for c in cands:
                c.value = self._pen(cx, c, c.value)
            return cands[0], cands

        def terminal(c):
            return c.kind in ("shot", "hold") or c.recv is None

        deep = [c for c in cands if not terminal(c) and c.p > 0.15][:TOP_K]
        done = []
        for c in deep:
            if timeout():
                break
            v2 = self.expand(cx, c)
            v_comb = 0.35 * c.vs + 0.65 * v2 if v2 > c.vs else 0.5 * (c.vs + v2)
            c.value = c.p * v_comb + (1.0 - c.p) * c.vf
            c.depth = 2
            done.append(c)
        pool = (done + [c for c in cands if terminal(c)]) if done else cands
        plan = cx.plan
        if plan is not None:
            for c in pool:
                if (c.recv == plan[0] and c.kind not in ("shot", "hold", "dribble")
                        and _dist(c.tx, c.ty, plan[1], plan[2]) < 2.5):
                    c.value += PLAN_BONUS
        for c in pool:
            c.value = self._pen(cx, c, c.value)
        return max(pool, key=lambda c: c.value), cands

    def _pen(self, cx, c, value):
        if c.kind == "shot":
            return value
        prevs = cx.prev_dec or {}
        prev = prevs.get(c.depth) or prevs.get(1)
        if not prev:
            return value
        tm, px, py, recv = prev
        dt = cx.cycle - tm
        out = value
        if 1 <= dt <= 3:
            e = value + OSC_OFFSET
            if e > 1e-6:
                nudged = e * math.exp(-OSC_K * _dist(c.tx, c.ty, px, py) / (1.0 + dt)) - OSC_OFFSET
                out = max(nudged, value - OSC_CAP)
        plan = cx.plan
        if plan is not None and c.recv is not None and c.recv == recv == plan[0]:
            out += 0.008
        return out


def _assign(players, jobs, weights=None):
    n, k = len(players), min(len(jobs), len(players))
    if k == 0:
        return {}
    best_key, best_perm = None, None
    for perm in permutations(range(n), k):
        cost, worst = 0.0, 0.0
        for j, i in enumerate(perm):
            d = _dist(players[i][1], players[i][2], jobs[j][1][0], jobs[j][1][1])
            cost += d * (weights[j] if weights else 1.0)
            worst = max(worst, d)
        key = (round(cost, 3), round(worst, 3))
        if best_key is None or key < best_key:
            best_key, best_perm = key, perm
    return {players[i][0]: jobs[j] for j, i in enumerate(best_perm)}


def _per_cycle(key):
    def wrap(fn):
        def run(self, agent, s, *args):
            if key not in s.cache:
                s.cache[key] = fn(self, agent, s, *args)
            return s.cache[key]
        return run
    return wrap


class Agent1(StarterAgent):
    MATCH_CYCLES = 1500
    RESERVE_MS = 2500.0
    TACKLE_CYCLES = 10
    CARRIER_SPEED = 0.75
    PRESS_LEAD = 2.0

    def __init__(self):
        super().__init__()
        self.ph = None
        self.a2d = None
        self.planner = None
        self._snap = None
        self._recover = False
        self._holds = 0
        self._last = None
        self._commit = None
        self._tackled = -100
        self._weak = None
        self._prev_decision = {}
        self._onside_at_kick = True

    def _setup(self, agent):
        if self.ph is None:
            self.ph = Phys(agent.server_params)
            self.a2d = A2DModel()
            self.planner = Planner(self.ph, self.a2d)

    def _snapshot(self, agent):
        cyc = agent.wm.cycle
        if self._snap is None or self._snap.cycle != cyc:
            self._snap = build_snap(agent, self.ph)
        return self._snap

    def _allow_ms(self, agent, kind):
        try:
            rem = agent.budget.remaining_ms
            dec = agent.budget.decision_remaining_ms
        except Exception:
            rem, dec = float("inf"), 1000.0
        left = max(80, self.MATCH_CYCLES + 30 - agent.wm.cycle)
        pace = 60.0 if rem == float("inf") else max(0.0, rem - self.RESERVE_MS) / left
        if kind == "on":
            allow = min(260.0, max(3.0, pace * 3.0))
        else:
            allow = min(40.0, pace * 0.6)
        return min(allow, dec - 150.0)

    def _power(self, agent, urgent, attacking=False):
        wm, sp = agent.wm, agent.server_params
        smax = sp.stamina_max or 8000.0
        sta = wm.self.stamina
        if sta < 0.48 * smax:
            self._recover = True
        elif sta > 0.68 * smax:
            self._recover = False
        if urgent and not self._recover:
            return 100.0
        if urgent and not attacking and sta > 0.40 * smax:
            return 100.0
        inc = (sp.stamina_inc_max or 45.0) * (wm.self.recovery or 1.0)
        if self._recover:
            return max(0.0, inc - 25.0)
        return min(100.0, inc * 1.75)

    def _ctx(self, s, kicker, v1, light):
        cx = Ctx()
        cx.bx, cx.by = s.bx, s.by
        cx.kicker = kicker
        cx.recv_all = s.mates
        cx.recv = [m for m in s.mates if m[0] != kicker[0] and _onside(m[1], s.ol)]
        cx.opps = s.opps
        cx.keeper = s.keeper
        cx.ol = s.ol
        cx.our_line = s.our_line
        eng = {o[0] for o in s.opps if s.t_opp[o[0]] <= 3}
        cx.pressured = bool(eng) or s.opp_d < 3.6
        blk = self.a2d.blocker(s.bx, s.by, s.opps, s.our_line)
        if blk is not None:
            eng.add(blk[0])
        cx.engaged = eng
        cx.imm_press = s.kick_opp is not None or s.t_them <= 1 or s.opp_d < 1.55
        cx.v1 = v1
        cx.zone = _in_own_zone(s.bx, s.by)
        cx.hold_pen = 0.015 * self._holds if not light else 0.0
        cx.light = light
        cx.prev = cx.plan = cx.stamina = None
        cx.cycle = s.cycle
        cx.prev_dec = self._prev_decision
        cx.weak = self._weak_of(s)
        return cx

    def _weak_of(self, s):
        py = s.by
        if abs(py) > 6.0:
            w = -_sign(py)
        elif self._weak is None:
            if s.gk is not None and abs(s.gk[2]) > 0.3:
                w = -_sign(s.gk[2])
            else:
                w = 1.0
        else:
            w = self._weak
        self._weak = w
        return w

    def on_ball(self, agent):
        self._setup(agent)
        wm = agent.wm
        s = self._snapshot(agent)
        if s.me is None or wm.self.is_goalie:
            Action.clear(agent)
            return
        if self._continue_kick(agent, s):
            return

        allow = self._allow_ms(agent, "on")
        t_end = time.perf_counter() + allow / 1000.0
        kr = wm.self.kick_rate
        bvel = wm.ball.velocity
        sp = agent.server_params
        memo = {}

        def v1(ang):
            key = int(round(ang))
            hit = memo.get(key)
            if hit is None:
                try:
                    vel = Tools.calc_max_velocity(AngleDeg(float(key)), kr, bvel, sp)
                    hit = min(vel.r(), self.ph.bmax)
                except Exception:
                    hit = self.ph.max_kick_speed(kr, s.bvx, s.bvy, key)
                memo[key] = hit
            return hit

        cx = self._ctx(s, s.me, v1, False)
        cx.stamina = wm.self.stamina
        last = self._last
        if last is not None and last[0] == "dribble" and s.cycle - last[3] <= 3:
            cx.prev = (last[1], last[2])
        cx.plan = self._planned_receiver(agent, s, s.me[0])
        best, cands = self.planner.search(cx, t_end)
        if best is None:
            note(agent, "fallback_clear")
        else:
            rec = (s.cycle, best.tx, best.ty, best.recv)
            self._prev_decision[1] = rec
            if best.depth != 1:
                self._prev_decision[best.depth] = rec
            self._execute(agent, s, best, len(cands))
        Action.clear(agent)

    def _execute(self, agent, s, c, n):
        tgt = Vector2D(c.tx, c.ty)
        fields = dict(p=round(c.p, 2), v=round(c.value, 3), d=c.depth, n=n)
        if c.kind == "hold":
            self._holds += 1
            note(agent, "hold", **fields)
            Action.hold(agent)
            self._last = ("hold", c.tx, c.ty, s.cycle)
            return
        self._holds = 0
        if c.kind == "dribble":
            note(agent, "dribble", x=round(c.tx, 1), y=round(c.ty, 1), **fields)
            Action.dribble(agent, tgt)
            if c.delay > 0:
                self._commit = (s.cycle, c.tx, c.ty, 1, c.speed, "dribble", 1)
            self._last = ("dribble", c.tx, c.ty, s.cycle)
            return
        note(agent, c.kind, mode=c.mode, to=c.recv, x=round(c.tx, 1), y=round(c.ty, 1), **fields)
        if c.kind == "self":
            Action.kick(agent, tgt, c.n, accept_late=1)
            self._onside_at_kick = True
        elif c.kind == "shot":
            tx_aim = HL + 2.5
            ty_aim = s.by + (c.ty - s.by) * (tx_aim - s.bx) / max(1.0, HL - s.bx)
            shot_tgt = Vector2D(tx_aim, ty_aim)
            if c.mode == "one":
                Action.kick_one_step(agent, shot_tgt)
            else:
                Action.kick(agent, shot_tgt, 1)
                if c.delay > 0:
                    self._commit = (s.cycle, tx_aim, ty_aim, 1, c.speed, c.kind, c.delay)
        elif c.mode == "one":
            Action.kick_one_step(agent, tgt)
        else:
            if c.delay:
                late_tol = 2
            else:
                late_tol = 6 if s.t_them <= 2 else 1
            Action.kick(agent, tgt, c.n, accept_late=late_tol)
            if c.delay > 0:
                self._commit = (s.cycle, c.tx, c.ty, c.n, c.speed, c.kind, c.delay)
        self._last = (c.kind, c.tx, c.ty, s.cycle)

    def _continue_kick(self, agent, s):
        c, self._commit = self._commit, None
        if c is None or s.cycle - c[0] != 1:
            return False
        _, tx, ty, n, speed, kind, delay = c
        if kind == "dribble" and (s.t_them <= 3 or s.opp_d < 2.6):
            return False
        if s.t_them <= 1 or s.opp_d < 1.7:
            return False
        if kind == "dribble":
            note(agent, "dribble_cont", x=round(tx, 1), y=round(ty, 1))
            Action.dribble(agent, Vector2D(tx, ty))
            self._last = ("dribble", tx, ty, s.cycle)
            return True
        if math.hypot(s.bvx, s.bvy) > 0.8 * speed:
            return False
        steps = max(1, n - 1)
        note(agent, "kick_cont", kind=kind, x=round(tx, 1), y=round(ty, 1))
        Action.kick(agent, Vector2D(tx, ty), steps, accept_late=3)
        if delay > 1:
            self._commit = (s.cycle, tx, ty, steps, speed, kind, delay - 1)
        self._last = (kind, tx, ty, s.cycle)
        return True

    def off_ball(self, agent):
        self._setup(agent)
        wm = agent.wm
        s = self._snapshot(agent)
        me = s.me
        if me is None or wm.self.is_goalie:
            Action.go_to_point(agent, Tools.home_position(agent))
            Action.turn_to_ball(agent)
            return

        self._weak_of(s)
        if s.kick_mate != me[0]:
            self._prev_decision.clear()
        if s.kick_mate is not None or wm.last_kick_side != wm.our_side:
            self._onside_at_kick = _onside(me[1], s.ol)

        if self._tackle(agent, s):
            return

        t_me = s.t_mate.get(me[0], 99)
        it = wm.intercept_table
        self_min = it.self_reach_steps
        a2d_rule = (self_min <= 3 or (self_min <= it.first_teammate_reach_steps
                                      and self_min < it.first_opponent_reach_steps + 3))
        receiving = s.pass_mate == me[0] and t_me <= s.t_them + 2
        mine = s.first_mate == me[0] and (t_me <= 2 or t_me < s.t_them + 3)
        can_onside = (wm.last_kick_side != wm.our_side
                      or receiving
                      or self._onside_at_kick
                      or _onside(me[1], s.ol))
        if s.kick_mate is None and (receiving or mine or a2d_rule) and can_onside:
            note(agent, "intercept", t=t_me, opp=s.t_them, wm=self_min,
                 recv=int(receiving))
            Action.intercept(agent)
            Action.turn_to_ball(agent)
            return

        attacking = s.owner == "us"
        if attacking:
            label, target, urgent = self._attack_plan(agent, s).get(me[0], ("home", None, False))
        else:
            label, target, urgent = self._defense_plan(agent, s).get(me[0], ("home", None, False))
            if label == "press" and s.kick_opp is None and t_me <= s.t_them + 1:
                note(agent, "press_intercept", t=t_me, opp=s.t_them)
                Action.intercept(agent)
                Action.turn_to_ball(agent)
                return

        if target is None:
            h = Tools.home_position(agent)
            target = (h.x(), h.y())
        tx, ty = _clamp_pitch(target[0], target[1], 0.5)
        power = self._power(agent, urgent, attacking=attacking)
        thr = 0.5 if label in ("press", "mark", "receiver") else max(1.0, 0.08 * _dist(me[1], me[2], s.bx, s.by))
        note(agent, label, x=round(tx, 1), y=round(ty, 1), pw=round(power))
        Action.go_to_point(agent, Vector2D(tx, ty), max_dash_power=power, distance_threshold=thr)
        Action.turn_to_ball(agent)

    def _tackle(self, agent, s):
        wm = agent.wm
        prob = wm.self.tackle_probability
        if prob < TACKLE_LOOSE_P or s.kick_mate is not None:
            return False
        t_me = s.t_mate.get(s.me[0], 99)
        if s.kick_opp is None and not (s.t_them <= 1 and t_me > s.t_them):
            return False
        loose = s.kick_opp is not None
        emergency = loose and s.bx < -BOX_X and abs(s.by) < BOX_Y
        if prob < (0.68 if emergency else (TACKLE_LOOSE_P if loose else 0.78)):
            return False
        cpl = next((o for o in s.opps if o[0] == s.kick_opp), None)
        if cpl is not None and not emergency:
            back = _angle(cpl[1], cpl[2], s.me[1], s.me[2])
            if abs(_norm(back - cpl[5])) > TACKLE_BEHIND:
                return False
        if s.cycle - self._tackled < self.TACKLE_CYCLES:
            return False

        me = s.me
        body = me[5]
        ball_rel = abs(_norm(_angle(me[1], me[2], s.bx, s.by) - body))
        sp = agent.server_params
        max_p = float(getattr(sp, "max_tackle_power", 100.0) or 100.0)
        back_p = float(getattr(sp, "max_back_tackle_power", 0.0) or 0.0)
        rate = float(getattr(sp, "tackle_power_rate", 0.027) or 0.027)
        tackle_rate = rate * (1.0 - 0.5 * ball_rel / 180.0)
        mates = [m for m in s.mates if m[0] != me[0]]
        ph = self.ph
        best = None
        for rel in range(-135, 136, 15):
            eff = (back_p + (max_p - back_p) * (1.0 - abs(rel) / 180.0)) * tackle_rate
            rad = math.radians(_norm(body + rel))
            vx = s.bvx + eff * math.cos(rad)
            vy = s.bvy + eff * math.sin(rad)
            spd = math.hypot(vx, vy)
            if spd < 0.2:
                continue
            if spd > ph.bmax:
                vx *= ph.bmax / spd
                vy *= ph.bmax / spd
                spd = ph.bmax
            path, out = ph.flight(s.bx, s.by, vx / spd, vy / spd, spd, 0)
            t_m = _min_opt(ph.first_reach(m, path, ph.kick_r, 1, 0) for m in mates)
            t_o = _min_opt(ph.first_reach(o, path, ph.kick_r, 0, 0, 1 if o[6] else 0) for o in s.opps)
            ours = t_m is not None and (t_o is None or t_m < t_o)
            safe_out = out is not None and out[0] > -HL + 1.0
            if not (ours or safe_out or loose):
                continue
            score = 0.0
            if loose and not (ours or safe_out):
                score += 0.1 * min(t_o if t_o is not None else 10, 10) + 0.3 * vx
            if ours:
                score += 2.0 + 0.08 * ((t_o if t_o is not None else 30) - t_m)
            if safe_out:
                score += 1.3 if out[0] > s.bx else 0.35
            if emergency and (ours or safe_out):
                score += 0.6
            if vx < -0.25:
                score -= 0.7
            if best is None or score > best[0]:
                best = (score, rel)
        if best is None:
            return False
        self._tackled = s.cycle
        foul_p = getattr(wm.self, "foul_probability", 0.0) or 0.0
        note(agent, "tackle", prob=round(prob, 2), foul=round(foul_p, 2), dir=round(best[1]))
        Action.tackle(agent, best[1], False)
        return True

    @_per_cycle("att")
    def _attack_plan(self, agent, s):
        if s.kick_mate is not None:
            carrier = s.kick_mate
            px, py = s.bx, s.by
        elif s.pass_mate is not None:
            carrier = s.pass_mate
            px, py = s.path[min(s.pass_t, len(s.path) - 1)]
        else:
            carrier = s.first_mate
            px, py = s.path[min(s.t_us, len(s.path) - 1)]
        others = [m for m in s.mates if m[0] != carrier]
        cap = max(s.ol - 0.5, 0.0)
        weak = self._weak_of(s)
        field = [o for o in s.opps if not o[6]]

        if px > 28.0 and abs(py) > 10.0:
            sx = min(cap, max(38.5, min(s.ol - 0.6, 44.5)))
            sy = weak * 4.5
        else:
            sx = min(cap, max(px + 12.0, min(s.ol - 0.6, 43.5)))
            sy = weak * 5.5
            if abs(sy - py) > 13.0:
                sy = py + _sign(sy - py) * 11.0
        striker = (sx, max(-24.0, min(24.0, sy)))

        def openness(x, y):
            near = min((_dist(o[1] + 2.0 * o[3], o[2] + 2.0 * o[4], x, y) for o in s.opps), default=10.0)
            lane = min((_seg_dist(o[1], o[2], px, py, x, y) for o in field), default=6.0)
            far_pen = 0.22 * max(0.0, _dist(px, py, x, y) - 16.0)
            return min(8.0, near) + 0.65 * min(5.0, lane) - far_pen

        in_sign = -_sign(py) if abs(py) > 4.0 else weak
        if px > 26.0 and abs(py) > 9.0:
            wing_pts = [
                (min(cap, max(36.0, px - 1.0)), 0.0),
                (min(cap, max(38.0, px + 1.0)), in_sign * 5.0),
                (min(cap, max(34.0, px - 4.0)), _sign(py) * 8.0),
                (min(cap, max(40.0, px + 2.0)), in_sign * 8.0),
            ]
        else:
            wing_pts = [
                (px + 10.0, py + in_sign * 8.0),
                (px + 12.0, py + in_sign * 12.0),
                (px + 13.0, 0.0),
                (px + 9.0, py - in_sign * 6.0),
                (px + 14.0, weak * 10.0),
            ]
            base = math.degrees(_goal_angle(px, py))
            for r, a in ((11.0, 30.0), (11.0, -30.0), (14.0, 22.0), (14.0, -22.0)):
                wing_pts.append(_polar(px, py, r, math.radians(base + a)))
        best, winger = None, None
        for x, y in wing_pts:
            if x > 0.0:
                x = min(x, cap)
            x, y = max(-42.0, min(47.0, x)), max(-28.0, min(28.0, y))
            score = openness(x, y) + 0.05 * (x - px)
            if _dist(x, y, striker[0], striker[1]) < 6.5:
                score -= 3.5
            if best is None or score > best:
                best, winger = score, (x, y)

        t5 = next((o for o in field if o[0] == 5), None)
        if t5 is None and field:
            near_ball = _nearest(field, px, py)[0]
            rest = [o for o in field if o is not near_ball] or field
            t5 = min(rest, key=lambda o: (o[1], o[0]))
        if t5 is not None:
            gx, gy = _toward(t5[1] + t5[3], t5[2] + t5[4], -HL, 0.0, GUARD_DEPTH)
            guard = (max(-40.0, min(gx, px - 8.0)), gy)
        else:
            guard = (max(-40.0, px - 15.0), 0.0)

        solo_carrier = (px > -5.0 and others and px >= max(m[1] for m in others) - 2.0)
        jobs = [("striker", striker), ("winger", winger), ("guard", guard)][:len(others)]
        plan = {}
        if carrier is not None:
            plan[carrier] = ("receiver", (px, py), True)
        by_unum = {m[0]: m for m in others}
        for u, (label, (tx, ty)) in _assign(others, jobs).items():
            m = by_unum[u]
            urg = False
            if label in ("striker", "winger"):
                if m[1] < px - 1.5 and tx < px + 5.0:
                    tx = min(44.0, max(tx, px + 4.0))
                urg = solo_carrier and m[1] < px - 2.0
            elif label == "guard":
                urg = (m[1] > tx + 4.0 and px > -5.0)
            plan[u] = (label, (tx, ty), urg)

        if s.kick_mate is not None and s.kick_mate != s.me[0]:
            rec = self._planned_receiver(agent, s, carrier)
            if rec is not None and rec[0] in plan:
                u, tx, ty = rec
                if tx > 0.0:
                    tx = min(tx, cap)
                plan[u] = ("receiver", (tx, ty), True)
        return plan

    @_per_cycle("light_plan")
    def _planned_receiver(self, agent, s, carrier):
        if carrier is None or self._allow_ms(agent, "off") < 6.0:
            return None
        kick = next((m for m in s.mates if m[0] == carrier), None)
        if kick is None:
            return None
        ph = self.ph
        kr = ph.kick_rate(kick, s.bx, s.by)

        def v1(ang):
            return ph.max_kick_speed(kr, s.bvx, s.bvy, ang)

        best, _ = self.planner.search(self._ctx(s, kick, v1, True))
        if best is None or best.kind in ("shot", "hold", "dribble", "clear", "self") or best.recv is None:
            return None
        return best.recv, best.tx, best.ty

    @_per_cycle("def")
    def _defense_plan(self, agent, s):
        carrier = s.kick_opp if s.kick_opp is not None else s.first_opp
        cpl = next((o for o in s.opps if o[0] == carrier), None)
        t0 = 0 if s.kick_opp is not None else min(s.t_them, len(s.path) - 1)
        cxp, cyp = (s.bx, s.by) if s.kick_opp is not None else s.path[t0]

        press_at = self._press(s.mates, cpl, cxp, cyp, t0)
        presser = min(s.mates, key=lambda m: (press_at[m[0]][0], m[0]))
        plan = {presser[0]: ("press", press_at[presser[0]][1], True)}
        rest = [m for m in s.mates if m[0] != presser[0]]

        threats = [o for o in s.opps if not o[6] and o[0] != carrier
                   and (o[1] < cxp + 4.0 or _dist(o[1], o[2], -HL, 0.0) < 30.0)]
        threats.sort(key=lambda o: (_dist(o[1], o[2], -HL, 0.0), o[0]))
        jobs = []
        for o in threats[:3]:
            nx, ny = o[1] + o[3], o[2] + o[4]
            gxu, gyu = _toward(0.0, 0.0, -HL - nx, -ny, 1.0)
            bxu, byu = _toward(0.0, 0.0, cxp - nx, cyp - ny, 1.0)
            dx, dy = 0.7 * gxu + 0.3 * bxu, 0.7 * gyu + 0.3 * byu
            dl = math.hypot(dx, dy) or 1.0
            mark = (nx + 1.2 * dx / dl, ny + 1.2 * dy / dl)
            jobs.append(("mark", mark, _dist(nx, ny, -HL, 0.0)))
        weights = list(MARK_WEIGHTS[:len(jobs)])

        side = _sign(cyp)
        if cxp < OWN_ZONE_X and abs(cyp) > 10.0:
            first = _toward(cxp, cyp, -41.5, 0.0, 0.45 * _dist(cxp, cyp, -41.5, 0.0))
        else:
            first = (max(-47.0, -HL + (cxp + HL) * 0.45), cyp * 0.45)
        sweeps = [first, (-46.0, -side * 4.0), (-41.0, side * 5.0)]
        for i in range(len(rest) - len(jobs)):
            jobs.append(("sweep", sweeps[min(i, len(sweeps) - 1)], 0.0))
            weights.append(SWEEP_WEIGHTS[min(i, len(SWEEP_WEIGHTS) - 1)])

        by_unum = {m[0]: m for m in rest}
        for u, (label, pt, threat_d) in _assign(rest, jobs, weights).items():
            m = by_unum[u]
            if label == "mark":
                urgent = (threat_d < _dist(m[1], m[2], -HL, 0.0) - 0.5
                          or _dist(pt[0], pt[1], -HL, 0.0) < 35.0)
            else:
                urgent = m[1] > cxp - 2.0 and (cxp < -10.0 or pt[0] < -10.0)
            plan[u] = (label, pt, urgent)
        return plan

    def _press(self, mates, cpl, cxp, cyp, t0):
        ph = self.ph
        dx, dy = -HL - cxp, -cyp
        d = math.hypot(dx, dy) or 1.0
        gx, gy = dx / d, dy / d
        ux, uy = gx, gy
        if cpl is not None and t0 == 0:
            sp = math.hypot(cpl[3], cpl[4])
            if sp > 0.25:
                vx, vy = cpl[3] / sp, cpl[4] / sp
                if (abs(cyp) > 12.0 and cxp < -18.0) or vx * gx + vy * gy > 0.0:
                    ux, uy = vx, vy
        fallback = _toward(cxp, cyp, -HL, 0.0, 0.5)
        out = {}
        for m in mates:
            hit = None
            for t in range(40):
                k = max(0, t - t0) * self.CARRIER_SPEED
                px = cxp + ux * (k + 0.5)
                py = cyp + uy * (k + 0.5)
                if px < -HL:
                    break
                if ph.reach(m, px, py, 0.6) <= t:
                    hit = (t, px, py)
                    break
            if hit is None:
                out[m[0]] = (40 + _dist(m[1], m[2], cxp, cyp), fallback)
                continue
            t, px, py = hit
            if (m[1] - px) * ux + (m[2] - py) * uy < 0.5:
                px += ux * self.PRESS_LEAD
                py += uy * self.PRESS_LEAD
            out[m[0]] = (t, (px, py))
        return out
