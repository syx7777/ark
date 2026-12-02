"""Small, reusable legality and exploration-state checks for ARK and EGDE."""

import json
import re

import polars as pl


NODE_ID = re.compile(r'\[(\d+)\]')
SEARCH = {'search_in_graph', 'search_in_neighborhood'}


class TokenBudgetExhausted(Exception):
    pass


class TokenBudget:
    """Reserve a call's full possible output before sending it."""

    def __init__(self, limit=None):
        self.limit = limit
        self.spent = 0
        self.records = []

    def reserve(self, prompt_tokens, max_output):
        upper = prompt_tokens + max_output
        if self.limit is not None and self.spent + upper > self.limit:
            raise TokenBudgetExhausted(
                f'need at most {upper} tokens; {self.limit - self.spent} remain')
        self.spent += upper
        return upper

    def settle(self, upper, usage=None):
        actual = usage.get('total_tokens') if isinstance(usage, dict) else None
        if isinstance(actual, int) and actual > upper:
            self.spent += actual - upper
            raise RuntimeError('model usage exceeded the pre-call token reservation')
        if isinstance(actual, int) and 0 <= actual <= upper:
            self.spent -= upper - actual
        self.records.append({'reserved': upper, 'actual': actual,
                             'charged': actual if isinstance(actual, int) and actual <= upper
                             else upper})


class GraphSchema:
    """Global relation endpoint types; no node-specific adjacency is consulted."""

    def __init__(self, graph):
        nodes = graph.nodes_df.select(pl.col('index'), pl.col('type'))
        edges = graph.edges_df.select(pl.col('start_node_index'),
                                      pl.col('end_node_index'),
                                      pl.col('type').alias('edge_type'))
        typed = edges.join(nodes.rename({'index': 'start_node_index', 'type': 'start_type'}),
                           on='start_node_index').join(
                               nodes.rename({'index': 'end_node_index', 'type': 'end_type'}),
                               on='end_node_index')
        self.signatures = {(r['edge_type'], r['start_type'], r['end_type'])
                           for r in typed.select('edge_type', 'start_type', 'end_type')
                           .unique().to_dicts()}
        self.node_type = dict(zip(nodes['index'].to_list(), nodes['type'].to_list()))
        self.edge_types = {r[0] for r in self.signatures}
        self.node_types = set(self.node_type.values())

    def neighbor_types(self, anchor_type, edge_type):
        found = {end for edge, start, end in self.signatures
                 if edge == edge_type and start == anchor_type}
        found.update(start for edge, start, end in self.signatures
                     if edge == edge_type and end == anchor_type)
        return found

    def check(self, action):
        name, args = action['tool'], action['arguments']
        if name not in SEARCH | {'add_to_answer', 'finish'} or not isinstance(args, dict):
            raise ValueError('unknown ARK tool or non-object arguments')
        allowed = {'search_in_graph': {'query', 'size'},
                   'search_in_neighborhood': {'node_index', 'query', 'node_type', 'edge_type'},
                   'add_to_answer': {'answer_nodes'}, 'finish': {'comment'}}
        unexpected = set(args) - allowed[name]
        if unexpected:
            raise ValueError(f'{name}: unsupported arguments {sorted(unexpected)}')
        if name == 'search_in_graph':
            if not isinstance(args.get('query'), str) or not args['query'].strip():
                raise ValueError('global search needs a nonempty query')
            if not isinstance(args.get('size', 5), int) or not 1 <= args.get('size', 5) <= 30:
                raise ValueError('size must be an integer from 1 to 30')
        elif name == 'search_in_neighborhood':
            anchor = args.get('node_index')
            if not isinstance(anchor, int) or anchor not in self.node_type:
                raise ValueError('node_index must identify an existing node')
            for key in ('query', 'node_type', 'edge_type'):
                if key in args and not isinstance(args[key], str):
                    raise ValueError(f'{key} must be a string')
            target, edge = args.get('node_type'), args.get('edge_type')
            if target and target not in self.node_types:
                raise ValueError(f'unknown node_type {target}; valid: {sorted(self.node_types)}')
            if edge and edge not in self.edge_types:
                raise ValueError(f'unknown edge_type {edge}; valid: {sorted(self.edge_types)}')
            if target and edge:
                possible = self.neighbor_types(self.node_type[anchor], edge)
                if target not in possible:
                    raise ValueError(f'{edge} from {self.node_type[anchor]} cannot reach '
                                     f'{target}; possible neighbor types: {sorted(possible)}')
        elif name == 'add_to_answer':
            answers = args.get('answer_nodes')
            if not isinstance(answers, list) or any(
                    not isinstance(item, dict)
                    or not isinstance(item.get('node_index'), int)
                    or item['node_index'] not in self.node_type for item in answers):
                raise ValueError('answer_nodes must contain existing integer node_index values')


def search_key(action):
    if action['tool'] not in SEARCH:
        return None
    return (action['tool'], json.dumps(action['arguments'], sort_keys=True,
                                      ensure_ascii=False, separators=(',', ':')))


class ExplorationState:
    """Attempt outcomes stay separate from the gap's evidential S/U/C state."""

    def __init__(self):
        self.seen_searches = {}
        self.seen_nodes = set()
        self.seen_edges = set()
        self.attempts = []

    def check_new(self, action):
        key = search_key(action)
        if key in self.seen_searches:
            raise ValueError(f'deterministic query already tried at '
                             f'{self.seen_searches[key]}; change anchor, relation, '
                             'type or query yourself')

    def record(self, gap_id, action, observation_id, result):
        key = search_key(action)
        if key is None:
            return
        nodes = set(map(int, NODE_ID.findall(result)))
        if action['tool'] == 'search_in_neighborhood':
            nodes.discard(action['arguments']['node_index'])
        edge_lines = set()
        # The original tool emits one relation-bearing neighbor per numbered line.
        if action['tool'] == 'search_in_neighborhood':
            edge_lines = {(action['arguments']['node_index'], line.strip())
                          for line in result.splitlines() if re.match(r'^\d+\. ', line)}
        fresh_nodes = nodes - self.seen_nodes
        fresh_edges = edge_lines - self.seen_edges
        self.seen_nodes.update(nodes)
        self.seen_edges.update(edge_lines)
        self.seen_searches[key] = observation_id
        self.attempts.append({'gap_id': gap_id, 'observation_id': observation_id,
                              'tool': action['tool'], 'arguments': action['arguments'],
                              'new_node_ids': len(fresh_nodes),
                              'new_relation_lines': len(fresh_edges),
                              'empty': 'found no results' in result or 'No nodes found' in result})

    def recent(self, n=4):
        return self.attempts[-n:]


def stop_blocker(gaps, selected_nodes, seen_searches, schema):
    """Return a known feasible, untried probe for an active required unknown gap."""
    answer_ids = {int(node.index) for node in selected_nodes}
    for gap in gaps.values():
        if not gap.get('active') or gap['state'] != 'U' or not gap.get('required'):
            continue
        required_for = set(gap.get('required_for', []))
        if required_for and answer_ids and not required_for & answer_ids:
            continue
        probe = gap.get('probe')
        if not probe:
            continue
        if not isinstance(probe, dict) or probe.get('tool') not in SEARCH:
            return gap['id'], probe, 'probe must use an original ARK search tool'
        try:
            schema.check(probe)
        except (ValueError, KeyError, TypeError) as exc:
            return gap['id'], probe, str(exc)
        if search_key(probe) not in seen_searches:
            return gap['id'], probe, None
    return None
