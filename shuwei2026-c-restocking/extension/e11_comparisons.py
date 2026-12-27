"""Choose matched comparisons adaptively under a hard call cap, using ranks only."""
from collections import Counter
from itertools import combinations, permutations
from math import factorial, perm, prod

import numpy as np
from scipy.optimize import linprog

from e7_stop_on_agreement import NAMES

RULES = range(len(NAMES))


def partitions(t):
    """All partitions of t positions. A block means that these draws coincide."""
    if t == 0:
        yield ()
        return
    for blocks in partitions(t-1):
        yield (*blocks, (t-1,))
        for j, b in enumerate(blocks):
            yield blocks[:j]+(b+(t-1,),)+blocks[j+1:]


def ranking_mask(order):
    return sum(1 << (5*int(i)+int(j)) for i, j in combinations(order, 2))


def multinomial(sequence):
    return prod(factorial(n) for n in Counter(sequence).values())


class Histories:
    """Multisets of reported orders. The likelihood of any one specified sequence
    depends only on this multiset because subsequent seeds are sampled uniformly.
    """

    def __init__(self, units=8):
        self.units = units
        self.menus = [a for d in range(2, 6) for a in combinations(RULES, d)]
        self.orders, self.actions, self.options = [], [], {}
        for a, menu in enumerate(self.menus):
            symbols = list(permutations(menu))
            self.options[a] = range(len(self.orders), len(self.orders)+len(symbols))
            self.orders.extend(symbols)
            self.actions.extend([a]*len(symbols))
        cost = list(map(len, self.orders))

        def generate(prefix, remaining):
            yield prefix
            for i in range(prefix[-1] if prefix else 0, len(cost)):
                if cost[i] > remaining:
                    break
                yield from generate(prefix+(i,), remaining-cost[i])

        histories = sorted(generate((), units), key=lambda h: sum(cost[i] for i in h))
        lookup = {h: i for i, h in enumerate(histories)}
        self.layers = np.array([sum(cost[i] for i in h) for h in histories])
        self.ends = self.layers.searchsorted(np.arange(units+1), side="right")
        self.transitions = {}
        for d in range(2, 6):
            if d > units:
                continue
            actions = np.array([j for j, a in enumerate(self.menus) if len(a) == d])
            next_hist = np.array([[[lookup[tuple(sorted((*h, o)))] for o in self.options[j]]
                                   for j in actions] for h in histories[:self.ends[units-d]]],
                                 dtype=np.int32)
            self.transitions[d] = (actions, next_hist)
        self.histories = histories
        self.lookup = lookup
        self.schedule = [tuple(sorted(self.actions[i] for i in h)) for h in histories]
        ids = {a: i for i, a in enumerate(dict.fromkeys(self.schedule))}
        self.schedule_id = np.array([ids[a] for a in self.schedule])
        self.schedule_names = list(ids)
        # Number of possible report strings for a fixed (ordered) schedule.
        self.multiplicity = np.array([multinomial(a)//multinomial(h)
                                      for a, h in zip(self.schedule, histories)])

    def outcomes(self, utilities):
        """Joint history probabilities and unnormalised remaining-seed regrets."""
        envs, n, size = utilities.shape
        assert size == len(NAMES)
        full = list(permutations(RULES))
        rank_ids = {p: i for i, p in enumerate(full)}
        ranks = np.argsort(-utilities, axis=2, kind="stable")
        # Counts and sums of all five utilities for each complete ordering.
        agg = np.zeros((len(full), envs, size+1))
        for e in range(envs):
            ids = [rank_ids[tuple(row)] for row in ranks[e]]
            np.add.at(agg[:, e, 0], ids, 1)
            np.add.at(agg[:, e, 1:], ids, utilities[e])
        encoded = np.array([ranking_mask(x) for x in self.orders])
        codes = np.array([int(np.bitwise_or.reduce(encoded[list(h)], initial=0))
                          for h in self.histories])
        unique = np.unique(codes)
        complete = np.array([ranking_mask(x) for x in full])
        compatible = ((complete[None, :] & unique[:, None]) == unique[:, None])
        pooled = (compatible.astype(float) @ agg.reshape(len(full), -1)).reshape(len(unique), envs, size+1)

        p = np.empty((len(codes), envs))
        regret = np.empty((len(codes), envs, size))
        total = utilities.sum(1)
        optimal = total.max(1)[:, None]/n
        # Inclusion-exclusion on equal seed indices, for t <= 4 at 24 calls.
        for t in range(self.units//2+1):
            ids = np.array([k for k, h in enumerate(self.histories) if len(h) == t], dtype=int)
            if not len(ids):
                continue
            symbols = encoded[np.array([self.histories[i] for i in ids], dtype=int)]
            locations = {}
            count = np.zeros((len(ids), envs))
            sampled = np.zeros((len(ids), envs, size))
            for blocks in partitions(t):
                mass = np.ones_like(count)
                sums = np.zeros_like(sampled)
                for b in blocks:
                    if b not in locations:
                        code = np.bitwise_or.reduce(symbols[:, b], axis=1)
                        locations[b] = np.searchsorted(unique, code)
                    z = pooled[locations[b]]
                    sums *= z[:, :, :1]
                    sums += len(b)*mass[:, :, None]*z[:, :, 1:]
                    mass *= z[:, :, 0]
                sign = (-1)**(t-len(blocks))*prod(factorial(len(b)-1) for b in blocks)
                count += sign*mass
                sampled += sign*sums
            assert count.min() >= 0
            p[ids] = count/perm(n, t)
            gap = count[:, :, None]*(optimal*(n-t)-total)+sampled
            gap[count == 0] = 0.
            regret[ids] = gap/((n-t)*perm(n, t))
        # For every possible next comparison the child probabilities sum to
        # their parent. A fixed terminal policy has the same expected payoff.
        for actions, children in self.transitions.values():
            parent = np.arange(len(children))
            for block in children.transpose(1, 0, 2):
                np.testing.assert_allclose(p[block].sum(1), p[parent], atol=1e-13)
                np.testing.assert_allclose(regret[block].sum(1), regret[parent], atol=1e-13)
        return p, regret

    def choice(self, regret, prior, budget, probes=RULES, sizes=range(2, 6), deploy=RULES, fixed=False, opening=()):
        """Bayes best response to a proposed distribution over environments."""
        end = self.ends[budget]
        losses = np.einsum("hej,e->hj", regret[:end], prior)
        losses[:, list(set(RULES)-set(deploy))] = np.inf
        action = losses.argmin(1)
        v = losses.min(1)
        legal = np.array([len(a) in sizes and set(a).issubset(probes) for a in self.menus])
        if fixed:
            ids = self.schedule_id[:end]
            scores = np.bincount(ids, weights=self.multiplicity[:end]*v)
            ok = np.array([all(legal[j] for j in sched) for sched in self.schedule_names[:len(scores)]])
            best = np.argmin(np.where(ok, scores, np.inf))
            for depth, j in enumerate(self.schedule_names[best]):
                for i, hist in enumerate(self.histories[:end]):
                    if len(hist) == depth and self.schedule[i] == self.schedule_names[best][:depth]:
                        action[i] = j+len(NAMES)
            return scores[best], action
        required = {}
        spent = 0
        for menu in opening:
            required[spent] = self.menus.index(menu)
            spent += len(menu)
        assert spent <= budget
        for c in range(budget-2, -1, -1):
            left, right = (self.ends[c-1] if c else 0), self.ends[c]
            if right == left:
                continue
            permitted = legal
            if c in required:
                permitted = np.arange(len(legal)) == required[c]
                v[left:right] = np.inf
            for d, (acts, children) in self.transitions.items():
                if c+d > budget or not permitted[acts].any():
                    continue
                allowed = permitted[acts]
                possible = v[children[left:right, allowed]].sum(axis=2)
                idx = possible.argmin(axis=1)
                value = possible.min(axis=1)
                better = value < v[left:right]-1e-16
                action[left:right][better] = acts[allowed][idx[better]]+len(NAMES)
                v[left:right][better] = value[better]
        return v[0], action

    def tree(self, action):
        """Write an executable strategy, including all possible observed rankings."""
        def visit(h):
            j = int(action[self.lookup[h]])
            if j < len(NAMES):
                return j
            return {"".join(map(str, self.orders[s])): visit(tuple(sorted((*h, s))))
                    for s in self.options[j-len(NAMES)]}
        return visit(())

    def performance(self, tree, p, regret):
        probability = np.zeros((p.shape[1], len(NAMES)))
        risk, spend = np.zeros((2, p.shape[1]))

        def visit(node, h):
            if isinstance(node, int):
                i = self.lookup[h]
                risk[:] += regret[i, :, node]
                probability[:, node] += p[i]
                spend[:] += 3*self.layers[i]*p[i]
                return
            for order, sub in node.items():
                symbol = self.orders.index(tuple(map(int, order)))
                visit(sub, tuple(sorted((*h, symbol))))

        visit(tree, ())
        np.testing.assert_allclose(probability.sum(1), 1., atol=1e-12)
        return risk, spend, probability


def minimax(histories, p, regret, budget, train=None, **restrictions):
    """Optimise over policies without enumerating all possible decision trees."""
    if train is None:
        train = np.arange(p.shape[1])
    deploy = list(restrictions.get("deploy", RULES))
    trees = deploy.copy()
    for menu in reversed(restrictions.get('opening', ())):
        trees = [{''.join(map(str, order)): j for order in permutations(menu)} for j in trees]
    rows = [regret[0, :, j] for j in deploy]
    while True:
        matrix = np.stack(rows)[:, train]
        n = len(train)
        game = linprog(np.r_[np.zeros(n), -1], A_ub=np.c_[-matrix, np.ones(len(rows))],
                       b_ub=np.zeros(len(rows)), A_eq=[np.r_[np.ones(n), 0]], b_eq=[1.],
                       bounds=[(0, None)]*n+[(None, None)], method="highs-ds",
                       options={"primal_feasibility_tolerance": 1e-10,
                                "dual_feasibility_tolerance": 1e-10})
        if not game.success:
            raise RuntimeError(game.message)
        prior = np.zeros(p.shape[1])
        prior[train] = game.x[:-1]
        lower, policy = histories.choice(regret, prior, budget, **restrictions)
        if game.x[-1]-lower <= 2e-10:
            break
        tree = histories.tree(policy)
        result = histories.performance(tree, p, regret)[0]
        assert abs(prior@result-lower) < 1e-11
        rows.append(result)
        trees.append(tree)
    x = -game.ineqlin.marginals
    chosen = [(float(w), trees[i]) for i, w in enumerate(x) if w > 1e-12]
    mix = x@np.stack(rows)
    assert abs(x.sum()-1) < 1e-8 and abs(mix[train].max()-lower) < 1e-8
    return dict(value=mix[train].max(), lower=lower, prior=prior.tolist(), draw=chosen,
                policies=len(trees), regret=mix.tolist())
