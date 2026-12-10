# Generated with an AI assistant.
import json
import unittest

import protocol_final


class ProtectedRecencyRankingTests(unittest.TestCase):
    def setUp(self):
        self.prefix = ['recent-a', 'recent-b']
        self.rrf = ['recent-a', 'rrf-1', 'rrf-2', 'rrf-3', 'rrf-4',
                    'rrf-5', 'rrf-6', 'rrf-7', 'rrf-8', 'rrf-9']
        self.alias_to_id = {'a0': 'recent-a'}
        self.alias_to_id.update({f'a{i}': f'model-{i}' for i in range(1, 10)})
        self.frozen = {
            'call_required': True,
            'recency_prefix': self.prefix,
            'rrf_top10': self.rrf,
            'alias_to_id': self.alias_to_id,
        }

    def test_saved_model_response_fills_only_after_recency_prefix(self):
        raw = json.dumps({'ranked_aliases': [f'a{i}' for i in range(10)]})
        model_ranking = ['recent-a'] + [f'model-{i}' for i in range(1, 10)]
        response = {
            'raw_response': raw,
            'ranked_ids': model_ranking,
            'failure_reason': None,
            'used_rrf_fallback': False,
            'parser_accepted': True,
        }

        served, control, source, failure = protocol_final.finalize_user_ranking(
            self.frozen, response)

        self.assertEqual(served[:2], self.prefix)
        self.assertEqual(served, ['recent-a', 'recent-b'] +
                         [f'model-{i}' for i in range(1, 9)])
        self.assertEqual(control, ['recent-a', 'recent-b'] + [
            'rrf-1', 'rrf-2', 'rrf-3', 'rrf-4', 'rrf-5', 'rrf-6', 'rrf-7', 'rrf-8'])
        self.assertEqual(source, 'qwen_fill')
        self.assertIsNone(failure)

    def test_no_call_path_uses_prefix_plus_rrf_and_counts_zero_calls(self):
        full_prefix = [f'recent-{i}' for i in range(10)]
        frozen = {
            'call_required': protocol_final.needs_model_call(True, full_prefix),
            'recency_prefix': full_prefix,
            'rrf_top10': self.rrf,
            'alias_to_id': self.alias_to_id,
        }

        served, control, source, failure = protocol_final.finalize_user_ranking(frozen, None)

        self.assertEqual(served, full_prefix)
        self.assertEqual(control, full_prefix)
        self.assertFalse(protocol_final.needs_model_call(True, full_prefix))
        self.assertEqual(source, 'rrf_no_call')
        self.assertEqual(failure, 'no_model_call')
        self.assertEqual(protocol_final.actual_model_generate_invocations([]), 0)


if __name__ == '__main__':
    unittest.main()
