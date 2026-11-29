import sys
import csv
import time

start = time.perf_counter()

masks = {'M': 1, 'A': 2, 'E': 4, 'B': 8}
shifts = set(('M', 'A', 'E', 'R', 'B'))

class SearchTimeout(Exception):
    # Raised to unwind the search when the budget T runs out.
    pass

class Restart(Exception):
    # Raised when an attempt exceeds its backtrack budget; the greedy re-runs.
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

def solve(N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves):
    # Keep a little of T back so there is always time to write the JSON out.
    end = start + T - min(1.0, max(0.2, 0.02 * T))

    per_day = m + a + e

    leave = [[leaves[i * D + j] == 'L' for j in range(D)] for i in range(N)]

    # A day needs m + a + e units; a B pays two of them with one nurse.
    for j in range(D):
        is_free = sum(1 for i in range(N) if not leave[i][j])
        if days[j] == 'S':
            is_surg = sum(1 for i in range(Ns) if not leave[i][j])
            if is_surg == 0 or m == 0 or a == 0 or max_shifts < 2:
                return {}
            if is_free < per_day - min(m, a):
                return {}
        elif is_free < per_day:
            return {}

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
        if time.perf_counter() > end:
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
        return {}

    attempt = 0
    try:
        while time.perf_counter() < end:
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
                    return {f"N{i}_{j}": roster[i][j]
                            for i in range(N) for j in range(D)}
            except Restart:
                pass
            attempt += 1
    except SearchTimeout:
        return {}

    return {}


def dump_json(res, output_file):
    vals = all(v in shifts for v in res.values())

    with open(output_file, 'w') as f:
        if not vals:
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

    try:
        res = solve(N, D, Ns, Ng, m, a, e, T, days, max_shifts, leaves)
    except Exception:
        res = {}

    dump_json(res, output_file)
