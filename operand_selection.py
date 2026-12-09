"""Jointly assign source mentions to the distinct operand roles of a training tree."""
from scipy.optimize import linear_sum_assignment

def render_joint(tree, numbers):
    roles = []
    def collect(node):
        if node[0] == "slot":
            role = frozenset(node[1])
            if role not in roles:
                roles.append(role)
        elif node[0] != "constant":
            collect(node[1])
            collect(node[2])
    collect(tree)
    def score(role, candidate):
        common = role & candidate
        weights = {"year_offset": 9, "word_": 0.65, "col": 1.4, "pos": 1.2}
        return sum(next((w for prefix,w in weights.items() if tag.startswith(prefix)), 1) for tag in common)
    assignments = {}
    if roles:
        scores = [[score(role, tags) for _,tags in numbers] for role in roles]
        row, col = linear_sum_assignment(scores, maximize=True)
        assignments = dict(zip(row,col))
        for i, values in enumerate(scores):
            if i not in assignments:
                assignments[i] = max(range(len(values)), key=values.__getitem__)
    def write(node):
        if node[0] == "constant":
            return str(node[1])
        if node[0] == "slot":
            return str(numbers[assignments[roles.index(frozenset(node[1]))]][0])
        return f"({write(node[1])}{node[0]}{write(node[2])})"
    return write(tree)
