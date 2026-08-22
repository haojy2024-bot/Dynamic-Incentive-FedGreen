import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from aggregator import Aggregator, FjordAggregator
from client import Client
from incentive import IncentiveConfig
from learners.learner import Learner
from learners.learners_ensemble import LearnersEnsemble
from run_experiment import _validate_client_offload, configure_clients_for_incentives
from utils.torch_utils import fjord_average_learners


class _TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.p = 1.0

    def forward(self, x, p=None):
        return torch.log_softmax(self.linear(x), dim=1)


class _Logger:
    def add_scalar(self, *args, **kwargs):
        pass


def _accuracy(logits, labels):
    return (logits.argmax(dim=1) == labels).sum()


def _ensemble(device="cpu", momentum=0.0):
    model = _TinyClassifier()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=momentum)
    learner = Learner(
        model=model,
        criterion=nn.NLLLoss(reduction="none"),
        metric=_accuracy,
        device=device,
        optimizer=optimizer,
    )
    return LearnersEnsemble([learner], torch.ones(1))


def _loader():
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]])
    labels = torch.tensor([0, 1, 0, 1])
    indices = torch.arange(len(labels))
    return DataLoader(TensorDataset(inputs, labels, indices), batch_size=2, shuffle=False)


def test_fit_epochs_can_skip_unused_flattened_client_update():
    ensemble = _ensemble()
    before = [parameter.detach().clone() for parameter in ensemble[0].model.parameters()]

    result = ensemble.fit_epochs(
        _loader(), n_epochs=1, weights=None, p=1.0, return_updates=False
    )

    assert result is None
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, ensemble[0].model.parameters())
    )


def test_learner_device_move_preserves_optimizer_state():
    ensemble = _ensemble(momentum=0.9)
    ensemble.fit_epochs(
        _loader(), n_epochs=1, weights=None, p=1.0, return_updates=False
    )

    ensemble.to("cpu")

    assert ensemble.device == torch.device("cpu")
    state_tensors = [
        value
        for state in ensemble[0].optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    ]
    assert state_tensors
    assert all(value.device.type == "cpu" for value in state_tensors)


def test_offload_logging_evaluates_with_global_model():
    ensemble = _ensemble()
    client = SimpleNamespace(
        clientID=1,
        val_iterator=_loader(),
        test_iterator=_loader(),
        n_train_samples=4,
        n_test_samples=4,
        logger=_Logger(),
        counter=0,
        learners_weights=torch.ones(1),
        write_logs=lambda: pytest.fail("offload logging must not use the client model"),
    )
    aggregator = FjordAggregator.__new__(FjordAggregator)
    aggregator.clients = [client]
    aggregator.test_clients = []
    aggregator.n_test_clients = 0
    aggregator.global_learners_ensemble = ensemble
    aggregator.global_train_logger = _Logger()
    aggregator.global_test_logger = _Logger()
    aggregator.verbose = 0
    aggregator.c_round = 0
    aggregator.offload_client_models = True
    aggregator.latest_train_loss = 0.0
    aggregator.latest_train_accuracy = 0.0
    aggregator.latest_test_loss = 0.0
    aggregator.latest_test_accuracy = 0.0

    Aggregator.write_logs(aggregator)

    assert 0.0 <= aggregator.latest_train_accuracy <= 1.0
    assert 0.0 <= aggregator.latest_test_accuracy <= 1.0


def test_offload_validation_rejects_non_fjord_method():
    args = SimpleNamespace(
        offload_client_models=True,
        decentralized=False,
        method="FedAvg",
        n_learners=1,
        locally_tune_clients=False,
        device="cuda",
    )

    with pytest.raises(ValueError, match="Fjord-based"):
        _validate_client_offload(args)


def test_fjord_offload_completes_one_training_round_on_storage_device():
    clients = []
    for client_id in (1, 2):
        clients.append(Client(
            learners_ensemble=_ensemble(),
            train_iterator=_loader(),
            val_iterator=_loader(),
            test_iterator=_loader(),
            logger=_Logger(),
            local_steps=1,
            k=5,
            green=1,
            energyClient=65.0,
            carbonIntensity=0.15,
            clientID=client_id,
        ))
    config = IncentiveConfig(
        mechanism="FedAvg-Random",
        total_rounds=1,
        offload_client_models=True,
    )
    configure_clients_for_incentives(clients, config, seed=1234)
    for client in clients:
        client.online_probability = 1.0
    aggregator = FjordAggregator(
        clients=clients,
        global_learners_ensemble=_ensemble(),
        log_freq=1,
        global_train_logger=_Logger(),
        global_test_logger=_Logger(),
        sampling_rate=0.5,
        test_clients=[],
        verbose=0,
        seed=1234,
        k=5,
        incentive_config=config,
    )

    aggregator.mix()

    assert aggregator.c_round == 1
    assert len(aggregator.sampled_clients) == 1
    assert all(
        str(client.learners_ensemble.device) == "cpu"
        for client in clients
    )
    assert sum(client.selected_count for client in clients) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cpu_initialized_optimizer_trains_after_cuda_move():
    ensemble = _ensemble("cpu", momentum=0.9)
    ensemble.to("cuda")
    model_parameter = next(ensemble[0].model.parameters())
    optimizer_parameter = ensemble[0].optimizer.param_groups[0]["params"][0]
    before = model_parameter.detach().clone()

    ensemble.fit_epochs(
        _loader(), n_epochs=1, weights=None, p=1.0, return_updates=False
    )

    assert optimizer_parameter is model_parameter
    assert not torch.equal(before, model_parameter)
    assert all(
        value.device.type == "cuda"
        for state in ensemble[0].optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fjord_average_accepts_cpu_clients_and_cuda_global_model():
    client_ensemble = _ensemble("cpu")
    global_ensemble = _ensemble("cuda")
    with torch.no_grad():
        for parameter in client_ensemble[0].model.parameters():
            parameter.fill_(0.25)
        for parameter in global_ensemble[0].model.parameters():
            parameter.zero_()

    fjord_average_learners(
        [client_ensemble[0]],
        global_ensemble[0],
        weights=torch.ones(1),
    )

    for parameter in global_ensemble[0].model.parameters():
        assert torch.allclose(parameter, torch.full_like(parameter, 0.25))
