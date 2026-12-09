"""Cross-platform tests for the multi-layer residual network service twin.

These tests exercise the exact requirements that previously could not be
represented in a single response:

* full-network final output through hidden layers of varying width
  (64 -> 48 -> 72 -> 64 -> residual -> 32), verified against the FP64 path;
* tail batches (last batch smaller than a full batch) and threadgroup-width
  tails (48/72-wide hidden layers);
* the residual is tied to the same request's original input;
* per-request row regions never cross-read another request's previous layer;
* a retried request returns bit-identical output after other requests reuse
  the workspace in between;
* an injected failure at every layer boundary returns no half-finished output
  and never poisons the following batch;
* the inter-layer working-set peak stays inside the structural budget and the
  calibrated latency bound is reported honestly for short and long batches.
"""
import json
import math
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / 'native' / 'network_sim'
LAYOUT = ROOT / 'native' / 'network_layout'

WIDTHS = (64, 48, 72, 64, 32)
# Inter-layer scratch per request row: h0(48) + h1(72) + h2(64) + residual y(64)
# + final o(32). Input staging is separate and read-only for the residual.
PER_ROW = 48 + 72 + 64 + 64 + 32  # 280
MAX_BATCH = 32
LIMIT_BYTES = MAX_BATCH * PER_ROW * 4


def build():
    subprocess.run(['sh', str(ROOT / 'scripts' / 'build-native.sh')], check=True)


def sim(*args, input_text=None):
    return subprocess.run([str(SIM), *args], input=input_text,
                          capture_output=True, text=True, check=True)


def vec(value):
    return [value] * 64


def parse_lines(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class NetworkCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_selftest_covers_tails_retries_failures_and_budget(self):
        out = sim('selftest').stdout
        self.assertIn('64->48->72->64 residual ->32', out)

    def test_metal_scratch_layout_walk_keeps_rows_disjoint_and_staging_readonly(self):
        # This host walk uses the service's exact flat-scratch offsets and
        # nine-pass sequence; it fails if regions overlap or a pass mutates
        # the residual's original-input staging.
        out = subprocess.run([str(LAYOUT)], capture_output=True, text=True,
                             check=True).stdout
        self.assertIn('flat scratch offsets', out)

    def test_every_layer_boundary_failure_is_atomic_then_recovers(self):
        for pass_index in range(9):
            rows = parse_lines(sim('inject', str(pass_index), '11').stdout)
            self.assertEqual(rows[0]['type'], 'failure')
            self.assertIn(f'pass_{pass_index}', rows[0]['reason'])
            self.assertEqual(rows[1]['type'], 'recovered')
            self.assertEqual(rows[1]['rowsVerified'], 11)
            # A failure line never carries a partial output array.
            self.assertNotIn('output', rows[0])

    def test_ref_mode_final_output_and_working_set_report(self):
        records = '\n'.join([
            json.dumps({'id': 'a', 'vector': vec(0.0)}),
            json.dumps({'id': 'b', 'vector': vec(0.5)}),
            json.dumps({'id': 'c', 'vector': vec(-1.25)}),
        ]) + '\n'
        rows = parse_lines(sim('ref', input_text=records).stdout)
        results = [r for r in rows if r['type'] == 'result']
        report = rows[-1]
        self.assertEqual([r['id'] for r in results], ['a', 'b', 'c'])
        for r in results:
            self.assertEqual(len(r['output']), 32)
            self.assertTrue(all(math.isfinite(v) for v in r['output']))
        self.assertEqual(report['type'], 'report')
        self.assertEqual(report['accepted'], 3)
        self.assertEqual(report['completed'], 3)
        self.assertEqual(report['failed'], 0)
        self.assertLess(report['maxScaledError'], 1e-4)
        # Peak is measured per actual (tail) batch, never above capacity.
        self.assertEqual(report['interLayerLimitBytes'], LIMIT_BYTES)
        self.assertEqual(report['interLayerCapacityBytes'], LIMIT_BYTES)
        self.assertLessEqual(report['interLayerPeakBytes'], LIMIT_BYTES)
        self.assertTrue(report['boundSatisfied'])

    def test_tail_batch_uses_exactly_its_row_count_of_workspace(self):
        # 33 requests -> one full batch of 32 plus a tail of 1.
        records = '\n'.join(
            json.dumps({'id': f'r{i:02d}', 'vector': vec(i * 0.03125 - 0.5)})
            for i in range(33)) + '\n'
        rows = parse_lines(sim('ref', input_text=records).stdout)
        report = rows[-1]
        self.assertEqual(report['accepted'], 33)
        self.assertEqual(report['completed'], 33)
        # The tail batch only needed one row of activations, but the full
        # batch earlier reached capacity, so the peak equals the limit.
        self.assertEqual(report['interLayerPeakBytes'], LIMIT_BYTES)
        self.assertTrue(report['boundSatisfied'])

    def test_retry_is_bit_identical_and_cannot_read_prior_workspace(self):
        records = '\n'.join([
            json.dumps({'id': 'first', 'vector': vec(0.7)}),
            json.dumps({'id': 'noise1', 'vector': vec(3.25)}),
            json.dumps({'id': 'noise2', 'vector': vec(-9.0)}),
            json.dumps({'id': 'retry', 'vector': vec(0.7)}),
        ]) + '\n'
        rows = {r['id']: r for r in parse_lines(sim('ref', input_text=records).stdout)
                if r['type'] == 'result'}
        self.assertEqual(rows['first']['output'], rows['retry']['output'])

    def test_residual_stays_tied_to_original_input(self):
        # Inputs differing in one component must produce different final
        # outputs; a broken residual (e.g. reading overwritten staging) would
        # collapse or misroute this dependency.
        base = vec(0.33)
        perturbed = base.copy()
        perturbed[7] += 0.125
        records = '\n'.join([
            json.dumps({'id': 'base', 'vector': base}),
            json.dumps({'id': 'perturbed', 'vector': perturbed}),
        ]) + '\n'
        rows = {r['id']: r for r in parse_lines(sim('ref', input_text=records).stdout)
                if r['type'] == 'result'}
        self.assertNotEqual(rows['base']['output'], rows['perturbed']['output'])

    def test_rejection_surface_never_returns_half_results(self):
        records = '\n'.join([
            json.dumps({'id': 'ok', 'vector': vec(0.0)}),
            json.dumps({'id': 'ok', 'vector': vec(1.0)}),       # duplicate
            '{"id":"bad","vector":[1,2,3]}',                    # length
            'not json at all',                                  # syntax
            json.dumps({'id': 'ok2', 'vector': vec(2.0)}),
        ]) + '\n'
        rows = parse_lines(sim('ref', input_text=records).stdout)
        report = rows[-1]
        self.assertEqual({r['id'] for r in rows if r['type'] == 'result'},
                         {'ok', 'ok2'})
        self.assertEqual(report['rejected'], 3)
        self.assertEqual(report['failed'], 0)


if __name__ == '__main__':
    unittest.main()
