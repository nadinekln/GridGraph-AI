"""A small, dependency-free Datalog engine (positive Datalog + `!=`), naive bottom-up
evaluation to a fixpoint, with first-derivation provenance for explanations.

Terms starting with an upper-case letter are variables; everything else is a constant.
Atoms are tuples ``(pred, arg1, arg2, ...)``; builtin ``("!=", A, B)`` is supported.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Iterable, Any, Set

Fact = Tuple[Any, ...]
is_var = lambda t: isinstance(t, str) and t[:1].isupper()


@dataclass(frozen=True)
class Rule:
    name: str
    head: Fact
    body: Tuple[Fact, ...]
    doc: str = ""

    def __str__(self) -> str:
        f = lambda a: f"{a[0]}({', '.join(map(str, a[1:]))})" if a[0] != "!=" else f"{a[1]} != {a[2]}"
        return f"{f(self.head)} :- {', '.join(f(b) for b in self.body)}."


class Store:
    """Set of facts with per-(predicate, position) hash indexes."""
    def __init__(self):
        self.facts: Dict[str, Set[Fact]] = defaultdict(set)
        self.idx: Dict[Tuple[str, int], Dict[Any, List[Fact]]] = defaultdict(lambda: defaultdict(list))

    def add(self, f: Fact) -> bool:
        p = f[0]
        if f in self.facts[p]: return False
        self.facts[p].add(f)
        for i, v in enumerate(f[1:]): self.idx[(p, i)][v].append(f)
        return True

    def candidates(self, atom: Fact, sub: Dict[str, Any]) -> Iterable[Fact]:
        p = atom[0]; best = None
        for i, t in enumerate(atom[1:]):
            v = sub.get(t) if is_var(t) else t
            if v is not None:
                lst = self.idx[(p, i)].get(v, [])
                if best is None or len(lst) < len(best): best = lst
        return best if best is not None else self.facts.get(p, ())


@dataclass
class Result:
    derived: Dict[str, Set[Fact]]
    trace: Dict[Fact, Tuple[str, Tuple[Fact, ...]]]
    rule_fire_counts: Dict[str, int] = field(default_factory=dict)


class Datalog:
    def __init__(self, rules: List[Rule], static_facts: Iterable[Fact] = ()):
        self.rules = rules; self.static = Store()
        for f in static_facts: self.static.add(f)

    def _match(self, body, i, sub, dyn, derived, support):
        if i == len(body):
            yield dict(sub), tuple(support); return
        atom = body[i]
        if atom[0] == "!=":
            a = sub.get(atom[1], atom[1]) if is_var(atom[1]) else atom[1]
            b = sub.get(atom[2], atom[2]) if is_var(atom[2]) else atom[2]
            if a != b: yield from self._match(body, i + 1, sub, dyn, derived, support)
            return
        for store in (self.static, dyn, derived):
            for f in list(store.candidates(atom, sub)):
                if f[0] != atom[0] or len(f) != len(atom): continue
                new = dict(sub); ok = True
                for t, v in zip(atom[1:], f[1:]):
                    if is_var(t):
                        if t in new and new[t] != v: ok = False; break
                        new[t] = v
                    elif t != v: ok = False; break
                if ok:
                    support.append(f)
                    yield from self._match(body, i + 1, new, dyn, derived, support)
                    support.pop()

    def run(self, facts: Iterable[Fact]) -> Result:
        dyn = Store(); [dyn.add(f) for f in facts]
        derived = Store(); trace: Dict[Fact, Tuple[str, Tuple[Fact, ...]]] = {}; fires: Dict[str, int] = defaultdict(int)
        changed = True
        while changed:
            changed = False
            for r in self.rules:
                for sub, support in self._match(r.body, 0, {}, dyn, derived, []):
                    head = (r.head[0],) + tuple(sub[t] if is_var(t) else t for t in r.head[1:])
                    if derived.add(head):
                        trace[head] = (r.name, tuple(support)); fires[r.name] += 1; changed = True
        return Result({k: set(v) for k, v in derived.facts.items()}, trace, dict(fires))
