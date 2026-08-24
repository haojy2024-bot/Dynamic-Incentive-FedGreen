import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from aggregator import Aggregator
from experiment_artifacts import SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS
from run_experiment import _resolve_evaluation_protocol, _result_fieldnames


class _Logger:
    def add_scalar(self, *args, **kwargs):
        pass


class _Client:
    def __init__(self, client_id, metrics=(1.0, 0.5, 2.0, 0.75), test_samples=4):
        self.clientID = client_id
        self.n_train_samples = 8
        self.n_test_samples = test_samples
        self._metrics = metrics

    def write_logs(self):
        return self._metrics


class _ConcreteAggregator(Aggregator):
    def mix(self):
        raise NotImplementedError

    def update_clients(self):
        raise NotImplementedError


def _bare_aggregator(clients, test_clients):
    aggregator = _ConcreteAggregator.__new__(_ConcreteAggregator)
    aggregator.clients = clients
    aggregator.test_clients = test_clients
    aggregator.n_test_clients = len(test_clients)
    aggregator.global_train_logger = _Logger()
    aggregator.global_test_logger = _Logger()
    aggregator.verbose = 0
    aggregator.c_round = 1
    aggregator.latest_train_loss = 0.0
    aggregator.latest_train_accuracy = 0.0
    aggregator.latest_test_loss = 0.0
    aggregator.latest_test_accuracy = 0.0
    aggregator.update_test_clients = lambda: None
    return aggregator


def test_protocol_uses_training_client_holdouts_when_test_clients_are_absent():
    clients = [_Client(0), _Client(1)]
    assert _resolve_evaluation_protocol(clients, []) == "train_client_holdout"

    aggregator = _bare_aggregator(clients, [])
    Aggregator.write_logs(aggregator)

    assert aggregator.latest_train_accuracy == pytest.approx(0.5)
    assert aggregator.latest_train_loss == pytest.approx(1.0)
    assert aggregator.latest_test_accuracy == pytest.approx(0.75)
    assert aggregator.latest_test_loss == pytest.approx(2.0)


def test_protocol_prefers_independent_test_clients():
    clients = [_Client(0)]
    test_clients = [_Client(100, metrics=(9.0, 0.1, 3.0, 0.9))]
    assert (
        _resolve_evaluation_protocol(clients, test_clients)
        == "independent_test_clients"
    )

    aggregator = _bare_aggregator(clients, test_clients)
    Aggregator.write_logs(aggregator)

    assert aggregator.latest_train_accuracy == pytest.approx(0.5)
    assert aggregator.latest_test_accuracy == pytest.approx(0.9)
    assert aggregator.latest_test_loss == pytest.approx(3.0)


def test_protocol_rejects_missing_holdout_samples_before_training():
    with pytest.raises(ValueError, match="non-empty local holdout"):
        _resolve_evaluation_protocol([_Client(0, test_samples=0)], [])


def test_protocol_rejects_empty_independent_test_clients():
    with pytest.raises(ValueError, match="independent test clients"):
        _resolve_evaluation_protocol(
            [_Client(0)], [_Client(100, test_samples=0)]
        )


def test_protocol_field_is_part_of_new_canonical_schema():
    global_fields, _, summary_fields = _result_fieldnames()
    assert SCHEMA_VERSION == "2.5"
    assert "2.1" in SUPPORTED_SCHEMA_VERSIONS
    assert "2.2" in SUPPORTED_SCHEMA_VERSIONS
    assert "2.3" in SUPPORTED_SCHEMA_VERSIONS
    assert "2.4" in SUPPORTED_SCHEMA_VERSIONS
    assert "evaluation_protocol" in global_fields
    assert "evaluation_protocol" in summary_fields
