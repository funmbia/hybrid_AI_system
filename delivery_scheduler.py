"""3. Apply temporal and vehicle constraints, then call Step 2 search algos."""
import sys
from datetime import datetime, date, time, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

from generated_dataset.knowledge_base import NODES, EDGES, RESTRICTIONS, BIKE_SPECS
from search_algorithms import restriction_sets, build_graph, ucs

NY = ZoneInfo('America/New_York')

# All packages are loaded at the hub. One shared delivery window.
HUB = 'N47'
DELIVERY_WINDOW = ('01:00', '19:00')
PACKAGES = [
    {'name': 'P1', 'destination': 'N30', 'weight_kg': 3},
    {'name': 'P2', 'destination': 'N13', 'weight_kg': 8},
    {'name': 'P3', 'destination': 'N49', 'weight_kg': 5},
]
SPEED_KMH = 15.0  # Assumed cycling speed, not extracted from the manual.
SERVICE_MINUTES = 1
ENERGY_CAP_WH = 672.0


def overlaps(periods, start, end):
    """Does any structured period overlap [start, end)? Unknown = active."""
    if periods is None:
        return True
    # Include yesterday because an overnight closure may still be active today.
    for offset in range((end.date() - start.date()).days + 2):
        day = start.date() - timedelta(days=1) + timedelta(days=offset)
        for p in periods:
            if p['start_date'] and day < date.fromisoformat(p['start_date']):
                continue
            if p['end_date'] and day > date.fromisoformat(p['end_date']):
                continue
            if day.weekday() not in p['weekdays']:
                continue
            a = time.fromisoformat(p['start_time']) if p['start_time'] else time.min
            b = time.fromisoformat(p['end_time']) if p['end_time'] else time.min
            first = datetime.combine(day, a, NY)
            last = datetime.combine(day + timedelta(days=int(b <= a)), b, NY)
            if first.timestamp() < end.timestamp() and start.timestamp() < last.timestamp():
                return True
    return False


def active_restrictions(start, end):
    return [r for r in RESTRICTIONS if overlaps(r['temporal'], start, end)]

def get_spec(name):
    return next((r for r in BIKE_SPECS if r['spec'] == name), None)

def spec_value(name, unit):
    r = get_spec(name)
    if not r or r['unit'] != unit or type(r['value']) not in (int, float) or not isfinite(r['value']) or r['value'] <= 0:
        raise ValueError(f'Missing or invalid {name} ({unit}); regenerate knowledge base.')
    return r['value']


def energy_rate():
    rate = spec_value('energy_consumption', 'Wh/km')
    record = get_spec('energy_consumption')
    print(f"Energy rate: {rate:g} Wh/km | {'SIMULATED assumption from Gemini' if record['simulated'] else 'REAL, manual-based'}")
    return rate


def route_metrics(segments, cost, rate):
    return sum(EDGES[s][2] for s in segments) / 1000, cost * rate / 1000


def physical_check():
    cargo = sum(p['weight_kg'] for p in PACKAGES)
    rack = spec_value('rear_rack_payload', 'kg')
    
    answer = input('Include rider weight? [y/n]: ').strip().lower()
    if answer in ('y', 'yes'):
        rider = float(input('Rider weight (kg): '))
        if not isfinite(rider) or rider <= 0:
            raise ValueError('Rider weight must be positive.')
        load, limit, label = cargo + rider, spec_value('max_payload', 'kg'), 'combined payload'
    elif answer in ('n', 'no'):
        load, limit, label = cargo, rack, 'rear rack payload'
        print('Rider omitted: using rear rack payload.')
    else:
        raise ValueError('Enter y or n.')
    passed = isfinite(load) and load < limit
    if passed:
        print(f'Total weight: {load:g} kg < {limit:g} kg ({label})')
    if not passed:
        print(f'Total weight: {load:g} kg must be < {limit:g} kg ({label})')
    return passed


def main():
    if HUB not in NODES:
        print('Choose a valid hub (start node) using the knowledge base.')
        return
    for package in PACKAGES:
        if package['destination'] not in NODES or not isfinite(package['weight_kg']) or package['weight_kg'] <= 0:
            print(f'Invalid package: {package}')
            return

    today = datetime.now(NY).date()
    start, deadline = [datetime.combine(today, time.fromisoformat(t), NY)
                       for t in DELIVERY_WINDOW]
    if start >= deadline:
        print('Invalid delivery window.')
        return

    passed = physical_check()
    if not passed:
        print('TOO HEAVY: Failed physical check.')
        return

    rate = energy_rate()
    budget = min(spec_value('battery_capacity', 'Wh'), ENERGY_CAP_WH)
    active = active_restrictions(start, deadline)
    blocked, restricted = restriction_sets(active)
    graph = build_graph(NODES, EDGES, blocked, restricted)

    print(f'Delivery window: {today} | {start:%H:%M} - {deadline:%H:%M}')
    print(f'Energy must be strictly below {budget:g} Wh.')
    print('Closed segments:', sorted(blocked))
    print('Cost-penalized segments:', sorted(restricted - blocked))

    node = HUB
    cargo = sum(p['weight_kg'] for p in PACKAGES)
    total_energy = total_distance = 0.0
    complete_path = [node]
    complete_segments = []
    for package in PACKAGES:
        print(f"\n{package['name']} | {node} -> {package['destination']}")
        path, segments, cost, expanded = ucs(graph, node, package['destination'])
        if path is None:
            print('SCHEDULE NOT VALIDATED: no path in the graph in this window.')
            return

        distance, energy = route_metrics(segments, cost, rate)
        if total_energy + energy >= budget:
            print('SCHEDULE NOT VALIDATED: energy reaches or exceeds the limit.')
            return

        total_energy += energy
        total_distance += distance
        cargo -= package['weight_kg']
        complete_path.extend(path[1:])
        complete_segments.extend(segments)
        print('  Path:', ' -> '.join(path))
        print('  Segments:', ' -> '.join(segments) or '(none)')
        print(f'  Nodes expanded: {expanded} | Distance: {distance:.3f} km | Energy: {energy:.3f} Wh')
        print(f'  Cargo left: {cargo:g} kg')
        print('- '*10)
        node = package['destination']

    print('\nComplete delivery route:')
    print(' -> '.join(complete_path))
    print('\nComplete street segments:')
    print(' -> '.join(complete_segments))
    print(f'\nTotal distance: {total_distance:.3f} km | Total energy: {total_energy:.3f} Wh')


if __name__ == '__main__':
    main()
