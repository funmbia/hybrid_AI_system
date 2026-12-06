"""2. Build a directed graph and search it using BFS, DFS or UCS."""
import argparse
from collections import deque
from heapq import heappop, heappush
from itertools import count
from math import isfinite

from generated_dataset.knowledge_base import NODES, EDGES, RESTRICTIONS, BIKE_SPECS

DIRECTIONS = {'FT': 'forward', 'TF': 'reverse', 'TW': 'both'}
RESTRICTED_MULTIPLIER = 1.8  # for non-closure restrictions, there is an energy cost of 30% more

def restriction_sets(active):
    blocked = {sid for r in active if r['exclude_from_search_graph'] for sid in r['slice_ids']}
    restricted = {sid for r in active if not r['exclude_from_search_graph'] for sid in r['slice_ids']}
    return blocked, restricted

def build_graph(nodes, edges, blocked, restricted):
    graph = {n: [] for n in nodes}
    for sid, (u, v, distance, street, traffic, bike, status) in edges.items():
        if sid in blocked:
            continue
        code = str(bike or traffic or '').strip().upper()
        if code == 'NV':
            continue  # do not take the path if it's a nonvehicular path
        direction = DIRECTIONS.get(code)
        if direction is None:
            raise ValueError(f'Unknown direction code: {code!r} on {sid}')
        cost = distance * (RESTRICTED_MULTIPLIER if sid in restricted else 1.0)
        if not isfinite(cost) or cost <= 0:
            raise ValueError(f'Invalid edge cost: {sid}')
        if direction in ('forward', 'both'):
            graph[u].append((v, sid, cost))
        if direction in ('reverse', 'both'):
            graph[v].append((u, sid, cost))
    return graph


def bfs_dfs(graph, start, goal, dfs=False):
    frontier = deque([(start, [start], [], 0.0)])
    visited = set()
    expanded = 0
    while frontier:
        node, path, segments, cost = frontier.pop() if dfs else frontier.popleft()
        if node in visited:
            continue # Cycle-checking
        visited.add(node)
        if node == goal:
            return path, segments, cost, expanded
        expanded += 1
        neighbors = reversed(graph[node]) if dfs else graph[node]
        for nxt, sid, weight in neighbors:
            if nxt in path or nxt in visited:
                continue  # Cycle-checking
            frontier.append((nxt, path + [nxt], segments + [sid], cost + weight))
    return None, [], None, expanded


def ucs(graph, start, goal):
    order = count()
    frontier = [(0.0, next(order), start, [start], [])]
    best = {start: 0.0}
    expanded = 0
    while frontier:
        cost, _, node, path, segments = heappop(frontier)
        if cost != best[node]:
            continue
        if node == goal:
            return path, segments, cost, expanded
        expanded += 1
        for nxt, sid, weight in graph[node]:
            new_cost = cost + weight
            if new_cost < best.get(nxt, float('inf')):
                best[nxt] = new_cost
                heappush(frontier, (new_cost, next(order), nxt, path + [nxt], segments + [sid]))
    return None, [], None, expanded

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('hub', nargs='?', default='N47') # Start node: Randomly chosen start hub
    p.add_argument('destination', nargs='?', default='N10') # Destination node: CityMD West 39th Urgent Care
    args = p.parse_args()
    # example command: python search_algorithms.py             # ^^ uses N47 as start and N10 as destination node
    # example command: python search_algorithms.py N50         # ^^ uses N50 as start and default (N10) destination node
    # example command: python search_algorithms.py N47 N50     # ^^ uses default (N47) start node and N50 as destination

    blocked, restricted = restriction_sets(RESTRICTIONS)
    if args.hub not in NODES or args.destination not in NODES:
        p.error('Choose a valid hub (start node) and destination node using the knowledge base.')
    graph = build_graph(NODES, EDGES, blocked, restricted)

    for name, search in [('BFS', lambda: bfs_dfs(graph, args.hub, args.destination)),
                         ('DFS', lambda: bfs_dfs(graph, args.hub, args.destination, dfs=True)),
                         ('UCS', lambda: ucs(graph, args.hub, args.destination))]:
        path, segments, cost, expanded = search()
        distance = sum(EDGES[s][2] for s in segments)
        rate = next(r['value'] for r in BIKE_SPECS if r['spec'] == 'energy_consumption')
        energy = (cost / 1000) * rate
        print(f'\n{name} | Nodes expanded: {expanded}')
        if path is None:
            print('No feasible path under the configured constraints.')
            continue
        print('Path:', ' -> '.join(path))
        print('Segments:', ' -> '.join(segments))
        print(f'Hops: {len(segments)} | Path cost: {energy:.2f} | Distance: {distance:.2f} m')


if __name__ == '__main__':
    main()
