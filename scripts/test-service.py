import json
import math
import select
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / 'native' / 'service'


def run_service(args, records='', check=True):
    result = subprocess.run([str(SERVICE), *args], input=records,
                            capture_output=True, text=True)
    if check and result.returncode:
        raise AssertionError(f'service exited {result.returncode}: {result.stderr}')
    return result, [json.loads(line) for line in result.stdout.splitlines() if line]


def model_values():
    state = 20261209
    sizes = [64 * 48, 48, 48 * 72, 72, 72 * 64, 64, 64, 64 * 32, 32]
    values = []
    for _ in range(sum(sizes)):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        values.append(((state % 2001) - 1000) / 1000)
    return values


def fp64_reference(values, x):
    it = iter(values)
    w0 = [[next(it) for _ in range(48)] for _ in range(64)]
    b0 = [next(it) for _ in range(48)]
    w1 = [[next(it) for _ in range(72)] for _ in range(48)]
    b1 = [next(it) for _ in range(72)]
    w2 = [[next(it) for _ in range(64)] for _ in range(72)]
    b2 = [next(it) for _ in range(64)]
    b3 = [next(it) for _ in range(64)]
    w3 = [[next(it) for _ in range(32)] for _ in range(64)]
    b4 = [next(it) for _ in range(32)]

    h0 = [max(0.0, b0[n] + sum(x[k] * w0[k][n] for k in range(64))) for n in range(48)]
    h1 = [max(0.0, b1[n] + sum(h0[k] * w1[k][n] for k in range(48))) for n in range(72)]
    h2 = [max(0.0, b2[n] + sum(h1[k] * w2[k][n] for k in range(72))) for n in range(64)]
    y = [max(0.0, h2[n] + x[n] + b3[n]) for n in range(64)]
    return [max(0.0, b4[n] + sum(y[k] * w3[k][n] for k in range(64))) for n in range(32)]


class ServiceTests(unittest.TestCase):
    def test_open_stream_responds_before_eof(self):
        process = subprocess.Popen([str(SERVICE), '--mode', 'stdin', '--batch', '4'],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            process.stdin.write(json.dumps({'id': 'first', 'vector': [0.0] * 64}) + '\n')
            process.stdin.flush()
            ready, _, _ = select.select([process.stdout], [], [], 5)
            self.assertTrue(ready, 'first response should arrive while stdin remains open')
            first = json.loads(process.stdout.readline())
            self.assertEqual(first['id'], 'first')
            self.assertEqual(first['type'], 'result')
            self.assertEqual(len(first['output']), 32)
            process.stdin.write(json.dumps({'id': 'second', 'vector': [1.0] * 64}) + '\n')
            process.stdin.close()
            remaining = [json.loads(line) for line in process.stdout]
            self.assertEqual(process.wait(timeout=5), 0, process.stderr.read())
            self.assertEqual({r['id'] for r in remaining if r['type'] == 'result'},
                             {'second'})
            self.assertEqual(remaining[-1]['completed'], 2)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
            process.stdin.close()

    def test_stream_preserves_identity_residual_and_numerics(self):
        requests = [
            {'id': 'zero', 'vector': [0.0] * 64},
            {'id': 'one', 'vector': [1.0] * 64},
            {'id': 'zero', 'vector': [0.0] * 64},
            {'id': 'bad-size', 'vector': [1.0] * 63},
        ]
        _, rows = run_service(['--mode', 'stdin', '--batch', '4', '--verify'],
                              ''.join(json.dumps(r) + '\n' for r in requests))
        results = {r['id']: r for r in rows if r['type'] == 'result'}
        rejects = [r for r in rows if r['type'] == 'reject']
        report = next(r for r in rows if r['type'] == 'report')
        self.assertEqual(set(results), {'zero', 'one'})
        self.assertEqual({r['id'] for r in rejects}, {'zero', 'bad-size'})
        self.assertEqual(report['accepted'], 2)
        self.assertEqual(report['completed'], 2)
        self.assertEqual(report['rejected'], 2)
        weights = model_values()
        for name, vector in (('zero', [0.0] * 64), ('one', [1.0] * 64)):
            expected = fp64_reference(weights, vector)
            for n in range(32):
                delta = 1e-4 * (1 + abs(expected[n]))
                self.assertAlmostEqual(results[name]['output'][n], expected[n],
                                       delta=max(delta, 1e-6))
        self.assertLess(report['maxScaledError'], 1e-4)
        self.assertTrue(report['verified'])
        self.assertEqual(report['network']['passesPerBatch'], 9)
        self.assertEqual(report['network']['residual'], 'original_request_input')
        self.assertGreater(report['ownedMetalPeakBytes'], 0)
        self.assertGreaterEqual(report['sampledDevicePeakBytes'],
                                report['ownedMetalPeakBytes'])
        self.assertTrue(report['bounds']['workingSetSatisfied'])
        self.assertTrue(report['bounds']['allSatisfied'])

    def test_replay_reports_bounds_for_short_and_long_batches(self):
        for trace, count in [('burst', 128), ('sparse', 20)]:
            _, rows = run_service(
                ['--mode', 'replay', '--trace', trace, '--batch', '16',
                 '--summary-only', '--verify'])
            self.assertEqual(len(rows), 1)
            report = rows[0]
            self.assertEqual(report['trace'], trace)
            self.assertEqual(report['accepted'], count)
            self.assertEqual(report['completed'], count)
            self.assertEqual(report['rejected'], 0)
            self.assertEqual(report['failed'], 0)
            self.assertGreater(report['p95LatencyMs'], 0)
            self.assertLess(report['maxScaledError'], 1e-4)
            self.assertTrue(report['verified'])
            self.assertEqual(len(report['latencySamplesMs']), count)
            self.assertEqual(sum(report['batchSizes']), count)
            # 128 = 8 full batches (long); 20 = one full + one 4-row tail,
            # so both short and long p95 groups are populated in the runs.
            bounds = report['bounds']
            self.assertLessEqual(bounds['interLayerPeakBytes'],
                                 bounds['interLayerLimitBytes'])
            if trace == 'sparse':
                self.assertGreater(bounds['p95ShortBatchMs'], 0)
            self.assertGreater(bounds['p95LongBatchMs'], 0)
            for key in ('latencyShortSatisfied', 'latencyLongSatisfied',
                        'workingSetSatisfied', 'allSatisfied'):
                self.assertTrue(bounds[key], (trace, key, bounds))

    def test_tail_batch_is_verified_without_cross_request_reads(self):
        # 17 requests at batch 16 -> full batch plus a one-row tail; each row
        # is also checked independently through the FP64 reference.
        records = '\n'.join(
            json.dumps({'id': f'r{i:02d}',
                        'vector': [((i * 31 + k * 17) % 199 - 99) / 33.0
                                   for k in range(64)]})
            for i in range(17)) + '\n'
        _, rows = run_service(['--mode', 'stdin', '--batch', '16', '--verify'],
                              records)
        results = {r['id']: r for r in rows if r['type'] == 'result'}
        self.assertEqual(len(results), 17)
        weights = model_values()
        for i in range(17):
            x = [((i * 31 + k * 17) % 199 - 99) / 33.0 for k in range(64)]
            expected = fp64_reference(weights, x)
            for n in range(32):
                self.assertAlmostEqual(results[f'r{i:02d}']['output'][n],
                                       expected[n],
                                       delta=1e-4 * (1 + abs(expected[n])))
        report = rows[-1]
        self.assertEqual(report['batches'], 2)
        self.assertEqual(report['batchSizes'], [16, 1])
        self.assertEqual(report['failed'], 0)

    def test_injected_failure_returns_no_half_output_then_rejects_further_work(self):
        records = '\n'.join(
            json.dumps({'id': f'r{i:02d}', 'vector': [0.25] * 64})
            for i in range(6)) + '\n'
        result, rows = run_service(
            ['--mode', 'stdin', '--batch', '4', '--fail-pass', '4'],
            records, check=False)
        self.assertEqual(result.returncode, 2)
        # First batch of four fails atomically: four failure lines, no results.
        failures = [r for r in rows if r['type'] == 'failure']
        results = [r for r in rows if r['type'] == 'result']
        self.assertEqual(len(failures), 6)
        self.assertEqual(results, [])
        self.assertTrue(all('output' not in f for f in failures))
        report = next(r for r in rows if r['type'] == 'report')
        self.assertEqual(report['accepted'], 6)
        self.assertEqual(report['completed'], 0)
        self.assertEqual(report['failed'], 6)
        self.assertTrue(report['bounds']['workingSetSatisfied'])

    def test_steady_service_does_not_time_reference_checker(self):
        _, rows = run_service(
            ['--mode', 'replay', '--trace', 'sparse', '--batch', '16',
             '--summary-only'])
        report = rows[0]
        self.assertFalse(report['verified'])
        self.assertIsNone(report['maxScaledError'])
        self.assertEqual(report['completed'], 20)

    def test_replay_input_digest_is_independent_of_batch_size(self):
        _, one = run_service(['--mode', 'replay', '--trace', 'burst',
                              '--batch', '1', '--summary-only'])
        _, sixteen = run_service(['--mode', 'replay', '--trace', 'burst',
                                  '--batch', '16', '--summary-only'])
        self.assertEqual(one[0]['modelSha256'], sixteen[0]['modelSha256'])
        self.assertEqual(one[0]['inputSha256'], sixteen[0]['inputSha256'])
        self.assertEqual(len(one[0]['inputSha256']), 64)


if __name__ == '__main__':
    unittest.main()
