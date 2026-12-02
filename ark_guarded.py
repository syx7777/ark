#!/usr/bin/env python3
"""ARK baseline with the same generic guards and online limits as refined EGDE."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

ARK = Path('/graph/suyongxin/baselines/ark')
E13 = Path('/graph/suyongxin/GraphWit-method-eval/experiments/E13_ark_training_free/scripts')
sys.path[:0] = [str(ARK), str(E13)]
os.chdir(ARK)

from run_full_thinking_agent import ThinkingModel  # noqa: E402
from src.core.graph import Graph  # noqa: E402
from src.agents.graph_explorer.graph_explorer import GraphExplorerAgent  # noqa: E402
from refinement_core import (ExplorationState, GraphSchema, TokenBudget,
                             TokenBudgetExhausted)  # noqa: E402


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


class ToolBudgetExhausted(Exception):
    pass


class BudgetedModel:
    def __init__(self, run_dir, token_limit):
        self.model = ThinkingModel('qwen', run_dir)
        self.budget = TokenBudget(token_limit)

    def forward(self, messages, tools, tool_choice='required', enable_thinking=None):
        token_payload = {'model': 'qwen3-8b', 'messages': [
            {k: v for k, v in message.items() if k != 'reasoning_content'}
            for message in messages], 'tools': tools,
            'chat_template_kwargs': {'enable_thinking': True}}
        response = requests.post('http://127.0.0.1:8001/tokenize',
                                 json=token_payload, timeout=60)
        response.raise_for_status()
        prompt_bound = max(len(response.json()['tokens']),
                           len(json.dumps(token_payload, ensure_ascii=False).encode('utf-8')))
        upper = self.budget.reserve(prompt_bound, 4096)
        step = self.model.calls + 1
        try:
            return self.model.forward(messages, tools, tool_choice, enable_thinking)
        finally:
            path = self.model.run_dir / f'step_{step:02d}_model.json'
            usage = (json.loads(path.read_text(encoding='utf-8'))
                     ['raw_response'].get('usage') if path.exists() else None)
            self.budget.settle(upper, usage)


class GuardedARKAgent(GraphExplorerAgent):
    def __init__(self, graph, model, prompt, schema, max_tool_calls, guard=True):
        super().__init__(graph, model, prompt)
        self.schema = schema
        self.max_tool_calls = max_tool_calls
        self.guard = guard
        self.exploration = ExplorationState()
        self.valid_calls = []
        self.rejected_calls = []

    def call_tool(self, selected_tool, tool_call_id):
        try:
            args = json.loads(selected_tool.function.arguments)
            action = {'tool': selected_tool.function.name, 'arguments': args}
            if self.guard:
                self.schema.check(action)
                self.exploration.check_new(action)
        except (ValueError, KeyError, TypeError) as exc:
            text = f'Action rejected by shared schema/state guard: {exc}'
            self.rejected_calls.append({'tool': selected_tool.function.name,
                                        'error': str(exc)})
            self.message_history.append({'role': 'tool', 'content': text,
                                         'tool_call_id': tool_call_id})
            return
        if len(self.valid_calls) >= self.max_tool_calls:
            raise ToolBudgetExhausted()
        super().call_tool(selected_tool, tool_call_id)
        self.valid_calls.append(action)
        observation = self.message_history[-1]['content']
        self.exploration.record('ark', action, tool_call_id, observation)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=('prime', 'amazon'), required=True)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--sample', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--max-steps', type=int, default=30)
    p.add_argument('--max-tool-calls', type=int, default=8)
    p.add_argument('--max-total-tokens', type=int, default=80000)
    p.add_argument('--guard', action='store_true')
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    graph = Graph(args.dataset, args.graph)
    schema = GraphSchema(graph)
    prompt = (ARK / 'prompts/system_prompt.md').read_text(encoding='utf-8').format(
        node_types=graph.node_types, edge_types=graph.edge_types)
    rows = json.loads(args.sample.read_text(encoding='utf-8'))
    dump(args.run / 'config.json', vars(args) | {'graph': str(args.graph),
                                                'sample': str(args.sample),
                                                'run': str(args.run)})
    results = []
    for row in rows:
        folder = args.run / str(row['id']); folder.mkdir()
        model = BudgetedModel(folder, args.max_total_tokens)
        agent = GuardedARKAgent(graph, model, prompt, schema,
                                args.max_tool_calls, guard=args.guard)
        started = time.time()
        error = None
        try:
            agent.find_nodes(f"Find nodes that answer the question: {row['question']}",
                             max_steps=args.max_steps)
            status = ('agent_finish' if any(call['tool'] == 'finish'
                        for call in agent.valid_calls) else 'budget_exhausted_round')
        except TokenBudgetExhausted:
            status = 'budget_exhausted_token'
        except ToolBudgetExhausted:
            status = 'budget_exhausted_tool'
        except Exception as exc:
            status = 'invalid_decision'; error = repr(exc)
        prediction = [int(node.index) for node in agent.selected_nodes]
        item = {'id': row['id'], 'question': row['question'], 'gold': row['gold'],
                'pred': prediction, 'hit1': int(bool(prediction) and prediction[0] in row['gold']),
                'status': status, 'error': error, 'steps': agent.step,
                'seconds': time.time() - started,
                'message_history': agent.message_history,
                'calls': agent.valid_calls, 'rejections': agent.rejected_calls,
                'exploration_attempts': agent.exploration.attempts,
                'token_budget': {'limit': model.budget.limit, 'charged': model.budget.spent,
                                 'records': model.budget.records}}
        dump(folder / 'trajectory.json', item)
        results.append({k: v for k, v in item.items()
                        if k not in ('message_history', 'exploration_attempts')})
        print(json.dumps({'id': row['id'], 'status': status, 'hit1': item['hit1']},
                         ensure_ascii=False), flush=True)
        dump(args.run / 'metrics.json', results)
    dump(args.run / 'completion.json', {'done': len(results), 'total': len(rows)})


if __name__ == '__main__':
    main()
