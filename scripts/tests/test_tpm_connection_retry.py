"""Connection retries must never bypass verification or replay uncertain execution."""
import json
import subprocess
import unittest
from unittest.mock import patch
from src.shared.security.tpm_transport import request_tpm

MESSAGES = [
    "Cannot connect to the Docker daemon at unix:///Users/test/.docker/run/docker.sock. Is the docker daemon running?\n",
    "cannot connect to the Docker daemon. Is 'docker daemon' running on this host?: dial unix /Users/test/.docker/run/docker.sock: connect: connection refused\n",
]

class ConnectionRetryTests(unittest.TestCase):
    def invoke(self, effects):
        with patch.dict("os.environ", ZTA_TPM_CONTAINER_PREFIX="test-tpm-"), patch(
            "src.shared.security.tpm_transport.subprocess.run", side_effect=effects
        ) as run, patch("src.shared.security.tpm_transport.time.sleep") as sleep:
            try:
                value = request_tpm("quote", "edge_1_2", nonce="same-nonce", round_num=3)
            except Exception as exc:
                value = exc
            return value, run, sleep

    def test_reconnect_preserves_request(self):
        for message in MESSAGES:
            with self.subTest(message=message):
                failure = subprocess.CalledProcessError(1, "docker", stderr=message)
                success = subprocess.CompletedProcess([], 0, stdout=json.dumps({"result": {"status": "attested"}}))
                value, run, sleep = self.invoke([failure, failure, success])
                self.assertEqual(value, {"status": "attested"})
                self.assertEqual(run.call_count, 3)
                self.assertTrue(all(c == run.call_args_list[0] for c in run.call_args_list))
                self.assertEqual([c.args[0] for c in sleep.call_args_list], [0.5, 1.0])

    def test_exhaustion_fails_closed(self):
        value, run, sleep = self.invoke([subprocess.CalledProcessError(1, "docker", stderr=MESSAGES[0])] * 4)
        self.assertIsInstance(value, RuntimeError)
        self.assertEqual(run.call_count, 4)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [0.5, 1.0, 2.0])

    def test_uncertain_or_container_failures_are_not_replayed(self):
        failures = [subprocess.TimeoutExpired("docker", 60, stderr=MESSAGES[0]),
            subprocess.CalledProcessError(1, "docker", stderr="TPM quote invalid"),
            subprocess.CalledProcessError(1, "docker", stderr="connection reset by peer"),
            subprocess.CalledProcessError(1, "docker", stderr=MESSAGES[0], output="partial output"),
            subprocess.CalledProcessError(1, "docker", stderr="container error: " + MESSAGES[0])]
        for failure in failures:
            with self.subTest(failure=failure):
                value, run, sleep = self.invoke([failure])
                self.assertIsInstance(value, RuntimeError)
                run.assert_called_once()
                sleep.assert_not_called()

    def test_invalid_response_and_rejected_verification_are_not_retried(self):
        for response in ['not json', '{}', '{"result": false}']:
            value, run, sleep = self.invoke([subprocess.CompletedProcess([], 0, stdout=response)])
            run.assert_called_once()
            sleep.assert_not_called()
            if response == '{"result": false}':
                self.assertIs(value, False)
            else:
                self.assertIsInstance(value, ValueError)
