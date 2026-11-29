import sys
import time
import csv

# Wall clock starts when the program is loaded, so reading the input counts
# against the budget T just like the search and the optimisation do.
START = time.perf_counter()


# Part A: find one valid roster as fast as possible. 
# This is almost same as part_a.py, but it returns the roster as a matrix rather than a JSON-ready dict.


# A nurse's allowed shifts for a day fit in one integer bit mask.
masks = {'M': 1, 'A': 2, 'E': 4, 'B': 8}


class SearchTimeout(Exception):
    # Raised to unwind the search when the budget T runs out.
    pass


class Restart(Exception):
    # Raised when an attempt has backtracked more than its budget allows.
    pass


def parse_input(input_csv):
    """Reads the CSV and initializes problem variables."""
    with open(input_csv, 'r') as f:
        reader = csv.DictReader(f)
        row = next(reader)
        print(row)
    
        N = int(row['N'])
        D = int(row['D'])
        N_s = int(row['N_s'])
        N_g = int(row['N_g'])
        m = int(row['m'])
        a = int(row['a'])
        e = int(row['e'])
        T = float(row['T'])
        days = row['days']
        max_shifts = int(row['K'])
        leaves = row['leaves']
    return N, D, N_s, N_g, m, a, e, T, days, max_shifts, leaves


def solve(N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves, deadline):
    """Greedy day-by-day construction with backtracking over whole days.

    Returns the roster as a list of N rows of D shift characters, or None if no
    valid roster is found before the shared deadline.
    """
    per_day = m + a + e

    leave = [[leaves[i * D + j] == 'L' for j in range(D)] for i in range(N)]

    # A day needs m + a + e units; a B pays two of them with one nurse.
    for j in range(D):
        is_free = sum(1 for i in range(N) if not leave[i][j])
        if days[j] == 'S':
            is_surg = sum(1 for i in range(Ns) if not leave[i][j])
            if is_surg == 0 or m == 0 or a == 0 or max_shifts < 2:
                return None
            if is_free < per_day - min(m, a):
                return None
        elif is_free < per_day:
            return None

    # leave_suff[i][j]: suffix count of the number of days from day j to the end of the horizon on which nurse i is not on leave.
    leave_suff = [[0] * (D + 1) for _ in range(N)]
    # surg_avail[i][j]: count of surgical days from day j onward on which nurse i could take a B
    surg_avail = [[0] * (D + 1) for _ in range(N)]
    for i in range(N):
        for j in range(D - 1, -1, -1):
            free_day = 0 if leave[i][j] else 1
            leave_suff[i][j] = leave_suff[i][j + 1] + free_day
            surg_avail[i][j] = surg_avail[i][j + 1] + (
                free_day if (i < Ns and days[j] == 'S') else 0
            )

    # b_needed[j]: surgical days from j on, i.e. B shifts still to be placed.
    b_needed = [0] * (D + 1)
    for j in range(D - 1, -1, -1):
        b_needed[j] = b_needed[j + 1] + (1 if days[j] == 'S' else 0)

    roster = [['R'] * D for _ in range(N)]
    used = [0] * N        # shift units spent, a B counting as two (H8)
    streak = [0] * N      # consecutive working days ending yesterday (H5)

    # How the greedy spends K, flipped between restarts. -1 spreads the work, +1 packs it tight, which is what fits when demand nearly equals capacity.
    fit = -1

    # Whether to keep surgical nurses out of ordinary roles, also flipped  between restarts. Only they can take a B, and a B costs two of their K.
    reserve = False

    def allowedShifts(j):
        """Allowed shifts for each nurse on day j, as a bit mask."""
        res = [0] * N
        for i in range(N):
            if leave[i][j] or streak[i] >= 5:
                continue  # H9, and H5 forces a rest after five worked days

            budget = max_shifts - used[i]
            if budget <= 0:
                continue  # H8

            prev = roster[i][j - 1] if j else 'R'
            mask = masks['E']

            if prev != 'B':
                mask |= masks['A']     # H6: after a B only R or E
            if prev not in ('M', 'B', 'E'):
                mask |= masks['M']     # H2 and H3
                if budget >= 2 and i < Ns and days[j] == 'S':
                    mask |= masks['B']  # H1, H4 (no B on a G day), H8

            res[i] = mask
        return res

    def buildDay(j, allowed_shifts, nb, rng):
        """Greedily pick a full crew for day j, or None if it cannot be filled."""

        need = {'B': nb, 'M': m - nb, 'A': a - nb, 'E': e}
        if need['M'] < 0 or need['A'] < 0:
            return None

        column = ['R'] * N
        taken = [False] * N
        rem = [s for s in ('B', 'M', 'A', 'E') if need[s] > 0]

        while rem:
            # MRV: the role with the least slack goes first, so a tight role claims its nurses before a roomier one takes them away.
            # Degree tie-break: among equally tight roles, prefer the one whose nurses the other unfilled roles contest most, so a conflict shows up now rather than after the shared nurses are spent.
            rem_mask = 0
            for shift in rem:
                rem_mask |= masks[shift]

            target, target_pool, target_key = None, None, None
            for shift in rem:
                bit = masks[shift]
                others = rem_mask & ~bit
                pool = []
                degree = 0
                for i in range(N):
                    if not taken[i] and allowed_shifts[i] & bit:
                        pool.append(i)
                        degree += bin(allowed_shifts[i] & others).count('1')
                slack = len(pool) - need[shift]
                if slack < 0:
                    return None

                # Least slack wins; higher degree breaks the tie.
                key = (slack, -degree)
                if target_key is None or key < target_key:
                    target, target_pool, target_key = shift, pool, key

            # LCV: spend the least flexible nurses and keep the versatile ones for the roles still to be filled.
            still_needed = rem_mask & ~masks[target]
            hold_back = reserve and target != 'B' and b_needed[j] > 0

            def rank(i):
                # A surgical nurse in an ordinary role spends budget only they can spend on a B, and an even budget loses a whole pair.
                penalty = 0
                if hold_back and i < Ns:
                    penalty = 1 + (1 - (max_shifts - used[i]) % 2)
                alts = bin(allowed_shifts[i] & still_needed).count('1')
                jitter = rng.random() if rng is not None else 0.0
                return (penalty, alts,
                        fit * (max_shifts - used[i]), streak[i], jitter)

            target_pool.sort(key=rank)
            for i in target_pool[:need[target]]:
                column[i] = target
                taken[i] = True
            rem.remove(target)

        return column

    def possibleGang(j, max_crews, rng, opts):
        """Up to `max_crews` distinct crews for day j, best greedy guess first."""
        low = high = 0
        if days[j] == 'S':
            low = 1
            high = min(m, a, sum(1 for i in range(N) if opts[i] & masks['B']))
            if high < low:
                return []

        seen = set()
        out = []
        # More B shifts cover the day with fewer nurses, which is what makes a tight day fit.
        for nb in range(low, high + 1):
            for _ in range(max_crews):
                column = buildDay(j, opts, nb, rng)
                if column is None:
                    break

                key = tuple(column)
                if key not in seen:
                    seen.add(key)
                    out.append(column)
                if len(out) >= max_crews:
                    return out
                if rng is None:
                    break  # deterministic build, retrying yields the same crew
        return out

    def applyDay(j, column):
        for i in range(N):
            shift = column[i]
            roster[i][j] = shift
            if shift == 'R':
                streak[i] = 0
            else:
                streak[i] += 1
                used[i] += 2 if shift == 'B' else 1

    def enoughCapacity(j):
        """Can the days from j on still be paid for out of the K budgets?"""
        # H5 costs one rest per disjoint six day block, so a stretch of L days allows at most L - L // 6 worked days.
        span = D - j
        day_cap = span - span // 6
        needed = span * per_day
        supply = 0
        for i in range(N):
            workable = leave_suff[i][j]
            if day_cap < workable:
                workable = day_cap
            # A B is worth a second unit, but only on an S day actually worked.
            extra = surg_avail[i][j]
            if workable < extra:
                extra = workable
            supply += min(max_shifts - used[i], workable + extra)
            if supply >= needed:
                return True
        # A sound relaxation, so falling short here proves there is no roster.
        return supply >= needed

    def enoughBCapacity(j):
        """Enough spare pairs of K budget left for the remaining B shifts?"""
        # Counting single units walks into a run of S days where everyone has one unit left and nobody can afford the pair a B needs.
        needed = b_needed[j]
        if needed == 0:
            return True
        supply = 0
        for i in range(Ns):
            supply += (max_shifts - used[i]) // 2
            if supply >= needed:
                return True
        return False

    def search(j, max_crews, rng, budget, opts):
        if time.perf_counter() > deadline:
            raise SearchTimeout()
        if j == D:
            return True

        for column in possibleGang(j, max_crews, rng, opts):
            saved_used = used[:]
            saved_streak = streak[:]
            applyDay(j, column)
            if j + 1 == D:
                return True

            # Forward checking: reject a day whose successor is already out of reach, so this day is fixed now rather than a level deeper.
            if (enoughCapacity(j + 1) and enoughBCapacity(j + 1)
                    and search(j + 1, max_crews, rng, budget, allowedShifts(j + 1))):
                return True
            used[:] = saved_used
            streak[:] = saved_streak
            for i in range(N):
                roster[i][j] = 'R'
            budget[0] -= 1
            if budget[0] <= 0:
                raise Restart()

        return False

    # These bounds never ran before day 0 was committed, so an instance short of capacity outright was rediscovered by every restart until the deadline.
    if not enoughCapacity(0) or not enoughBCapacity(0):
        return None

    attempt = 0
    try:
        while time.perf_counter() < deadline:
            # Attempts 0-3 are the deterministic greedies, one per combination of the two strategy switches; later ones randomise the tie-breaks, raise the crew cap and double the backtrack budget.
            if attempt < 4:
                rng = None
            else:
                import random
                rng = random.Random(0x5EED * attempt + 17)
            fit = -1 if attempt % 2 == 0 else 1
            reserve = bool((attempt // 2) % 2)
            max_crews = 1 if attempt < 4 else min(attempt // 4 + 2, 6)
            budget = [200 * (2 ** min(attempt // 4, 12))]
            for i in range(N):
                roster[i][:] = ['R'] * D
            used = [0] * N
            streak = [0] * N
            try:
                if search(0, max_crews, rng, budget, allowedShifts(0)):
                    return [row[:] for row in roster]
            except Restart:
                pass
            attempt += 1
    except SearchTimeout:
        return None

    return None



# Part B: minimise the soft cost by stochastic hill climbing.


MORN = {'M', 'B'}     # counts as morning for H2 / H3
REST_OK = {'R', 'E'}  # allowed right after a B (H6)
# How each shift adds to a nurse's (M, A, E) tallies. B fills both M and A.
CONTRIB = {'M': (1, 0, 0), 'A': (0, 1, 0), 'E': (0, 0, 1),
           'B': (1, 1, 0), 'R': (0, 0, 0)}
# Units toward K (H8). B costs 2.
UNIT = {'M': 1, 'A': 1, 'E': 1, 'B': 2, 'R': 0}


def cost_of(cm, ca, ce):
    # Soft cost for one nurse from their M / A / E tallies.
    return 3 * (cm * cm + ca * ca + ce * ce) - (cm + ca + ce) ** 2


def place_ok(prev, v, nxt):
    # True if putting v between prev and nxt obeys H2, H3, H6.
    # Missing neighbours are passed as 'R'.
    if v in MORN:
        if prev in MORN or nxt in MORN:   # H2
            return False
        if prev == 'E':                   # H3
            return False
    elif v == 'E':
        if nxt in MORN:                   # H3
            return False
    if v == 'B' and nxt not in REST_OK:   # H6
        return False
    if prev == 'B' and v not in REST_OK:
        return False
    return True


def lower_bound(N, D, m, a, e, K):
    # Cheapest soft cost any valid roster can have (admissible).
    # Uses even spread of the fixed M/A/E column totals; if K < 3, also
    # the fact that no nurse can be fully balanced. Hit this → stop, optimal.
    if N <= 0:
        return 0
    TM, TA, TE = m * D, a * D, e * D

    def even_sq(diff):
        s = diff if diff >= 0 else -diff
        b, r = divmod(s, N)
        return (N - r) * b * b + r * (b + 1) * (b + 1)

    lb = even_sq(TM - TA) + even_sq(TA - TE) + even_sq(TM - TE)

    if 0 < K < 3:
        units = TM + TA + TE
        workers = -(-units // K)  # ceil(units / K)
        kb = 2 * workers
        if kb > lb:
            lb = kb
    return lb


def hill_climb(roster, N, D, Ns, K, leaves, deadline, lb=0, seed=0xC0FFEE):
    # Lower soft cost with same-day swaps. Prefer imbalanced nurses, take the
    # best improving partner on a random day of theirs; stall → kick from best.
    # Stops at lb (optimal), long dry spell, or deadline.
    if N == 0 or D == 0:
        return roster
    import random
    rng = random.Random(seed)
    randrange = rng.randrange
    random_ = rng.random

    Dm1 = D - 1
    leave = [[leaves[i * D + j] == 'L' for j in range(D)] for i in range(N)]

    # Live M/A/E tallies; updated on every swap (cM+cA+cE also equals H8 units).
    cM = [0] * N
    cA = [0] * N
    cE = [0] * N
    for i in range(N):
        for j in range(D):
            dm, da, de = CONTRIB[roster[i][j]]
            cM[i] += dm
            cA[i] += da
            cE[i] += de

    # Who can move on day j, and which days nurse i can move on (skip leave).
    day_nurses = [[i for i in range(N) if not leave[i][j]] for j in range(D)]
    nurse_days = [[j for j in range(D) if not leave[i][j]] for i in range(N)]

    def recount_from(src):
        # Rebuild cM/cA/cE from a roster (used after restoring best).
        for i in range(N):
            cM[i] = cA[i] = cE[i] = 0
            for j in range(D):
                dm, da, de = CONTRIB[src[i][j]]
                cM[i] += dm
                cA[i] += da
                cE[i] += de

    def h5_ok(i, j, v):
        # H5 holds if day j becomes working shift v (only needed for R → work).
        lo = 0 if j < 5 else j - 5
        hi = j if j < D - 6 else D - 6
        row = roster[i]
        for s in range(lo, hi + 1):
            rested = False
            for d in range(s, s + 6):
                if (v if d == j else row[d]) == 'R':
                    rested = True
                    break
            if not rested:
                return False
        return True

    def eval_swap(i1, i2, j):
        # Cost change if we swap the two cells, or None if the swap breaks a hard constraint.
        v1 = roster[i1][j]
        v2 = roster[i2][j]
        if v1 == v2:
            return None
        if leave[i1][j] or leave[i2][j]:
            return None
        if v2 == 'B' and i1 >= Ns:  # H1
            return None
        if v1 == 'B' and i2 >= Ns:
            return None
        prev1 = roster[i1][j - 1] if j > 0 else 'R'
        next1 = roster[i1][j + 1] if j < Dm1 else 'R'
        if not place_ok(prev1, v2, next1):
            return None
        prev2 = roster[i2][j - 1] if j > 0 else 'R'
        next2 = roster[i2][j + 1] if j < Dm1 else 'R'
        if not place_ok(prev2, v1, next2):
            return None
        u1 = UNIT[v1]
        u2 = UNIT[v2]
        if cM[i1] + cA[i1] + cE[i1] - u1 + u2 > K:  # H8
            return None
        if cM[i2] + cA[i2] + cE[i2] - u2 + u1 > K:
            return None
        if v1 == 'R':
            if not h5_ok(i1, j, v2):
                return None
        elif v2 == 'R':
            if not h5_ok(i2, j, v1):
                return None
        c1m, c1a, c1e = CONTRIB[v1]
        c2m, c2a, c2e = CONTRIB[v2]
        d1 = (cost_of(cM[i1] - c1m + c2m, cA[i1] - c1a + c2a, cE[i1] - c1e + c2e)
              - cost_of(cM[i1], cA[i1], cE[i1]))
        d2 = (cost_of(cM[i2] - c2m + c1m, cA[i2] - c2a + c1a, cE[i2] - c2e + c1e)
              - cost_of(cM[i2], cA[i2], cE[i2]))
        return d1 + d2

    def do_swap(i1, i2, j):
        # Apply the swap and bump both nurses' M/A/E tallies.
        v1 = roster[i1][j]
        v2 = roster[i2][j]
        roster[i1][j] = v2
        roster[i2][j] = v1
        c1m, c1a, c1e = CONTRIB[v1]
        c2m, c2a, c2e = CONTRIB[v2]
        cM[i1] += c2m - c1m
        cA[i1] += c2a - c1a
        cE[i1] += c2e - c1e
        cM[i2] += c1m - c2m
        cA[i2] += c1a - c2a
        cE[i2] += c1e - c2e

    cur = sum(cost_of(cM[i], cA[i], cE[i]) for i in range(N))
    best = cur
    best_roster = [row[:] for row in roster]

    if lb > best:  # bound above current cost is nonsense; ignore it
        lb = 0

    now = time.perf_counter()
    if best <= lb or now >= deadline:
        return best_roster

    active = [i for i in range(N) if nurse_days[i]]
    if len(active) < 2:
        return best_roster
    na = len(active)

    P_SIDE = 0.25                  # sometimes walk a flat (zero-delta) move
    KICK_AFTER = max(120, 10 * N)  # stall steps before perturbing
    TOURN = 3                      # bias first nurse toward high soft cost
    KICK_STOP = 40                 # give up after this many idle kicks
    stall_limit = max(2.0, 0.4 * (deadline - START))
    last_improve = now
    kicks_idle = 0
    fails = 0
    counter = 0

    while True:
        counter += 1
        if counter % 128 == 0:
            now = time.perf_counter()
            if now > deadline:
                break
            if now - last_improve > stall_limit and kicks_idle >= KICK_STOP:
                break

        # Tournament: prefer a nurse who is currently unbalanced.
        i1 = active[randrange(na)]
        f1 = cost_of(cM[i1], cA[i1], cE[i1])
        for _ in range(TOURN - 1):
            c = active[randrange(na)]
            fc = cost_of(cM[c], cA[c], cE[c])
            if fc > f1:
                i1, f1 = c, fc

        j = nurse_days[i1][randrange(len(nurse_days[i1]))]
        pool = day_nurses[j]
        if len(pool) < 2:
            fails += 1
            continue

        # Best improving partner for i1 today; remembering one flat move.
        best_d = 0
        best_i2 = -1
        side_i2 = -1
        for i2 in pool:
            if i2 == i1:
                continue
            d = eval_swap(i1, i2, j)
            if d is None:
                continue
            if d < best_d:
                best_d = d
                best_i2 = i2
            elif d == 0 and side_i2 < 0:
                side_i2 = i2

        if best_i2 >= 0:
            do_swap(i1, best_i2, j)
            cur += best_d
            fails = 0
            if cur < best:
                best = cur
                for i in range(N):
                    best_roster[i][:] = roster[i]
                last_improve = time.perf_counter()
                kicks_idle = 0
                if best <= lb:
                    break
        elif side_i2 >= 0 and random_() < P_SIDE:
            do_swap(i1, side_i2, j)
            fails += 1
        else:
            fails += 1

        if fails >= KICK_AFTER:
            # Jump back to best, then a few random legal swaps, and climb again.
            for i in range(N):
                roster[i][:] = best_roster[i]
            recount_from(roster)
            cur = best
            kicks = 3 + randrange(5)
            done = 0
            tries = 0
            while done < kicks and tries < 40:
                tries += 1
                jj = randrange(D)
                pl = day_nurses[jj]
                if len(pl) < 2:
                    continue
                a1 = pl[randrange(len(pl))]
                a2 = pl[randrange(len(pl))]
                if a1 == a2:
                    continue
                d = eval_swap(a1, a2, jj)
                if d is None:
                    continue
                do_swap(a1, a2, jj)
                cur += d
                done += 1
            fails = 0
            kicks_idle += 1

    return best_roster


SAFE = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-')


def dump_json(res, output_file):
    # Write the roster JSON; avoid importing json when keys/values are plain.
    plain = all(
        isinstance(k, str) and isinstance(v, str)
        and not (set(k) - SAFE) and not (set(v) - SAFE)
        for k, v in res.items())

    with open(output_file, 'w') as f:
        if not plain:
            import json
            json.dump(res, f, indent=4)
            return
        if not res:
            f.write('{}')
            return
        f.write('{\n')
        f.write(',\n'.join('    "%s": "%s"' % pair for pair in res.items()))
        f.write('\n}')


if __name__ == '__main__':
    N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves = parse_input(sys.argv[1])
    output_file = sys.argv[2]

    # Leave a little of T for writing the JSON.
    deadline = START + T - min(1.0, max(0.3, 0.02 * T))

    try:
        roster = solve(N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves,
                       deadline)
    except Exception:
        roster = None

    if roster:
        # Keep Part A's valid roster as fallback if optimisation blows up.
        backup = [row[:] for row in roster]
        lb = lower_bound(N, D, m, a, e, max_shifts)
        try:
            roster = hill_climb(roster, N, D, Ns, max_shifts, leaves, deadline,
                                lb=lb)
        except Exception:
            roster = backup
        if not roster:
            roster = backup
        res = {"N%d_%d" % (i, j): roster[i][j]
               for i in range(N) for j in range(D)}
    else:
        res = {}

    dump_json(res, output_file)
