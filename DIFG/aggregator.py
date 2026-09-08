import os
import time
import random

from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np
import numpy.linalg as LA

from sklearn.metrics import pairwise_distances
from sklearn.cluster import AgglomerativeClustering

import Carbon
from baseline_selection import (
    oort_client_score,
    oort_statistical_utility,
    select_cafe_records,
    select_oort_records,
    update_cafe_carbon_queue,
)
from incentive import (
    adaptive_fptas_epsilon,
    cardinality_knapsack_fptas,
    client_utility,
    drift_plus_penalty_value,
    exact_round_model_benefit,
    exact_round_platform_utility,
    green_payment,
    green_scores,
    linearized_green_value,
    marginal_benefit_weight,
    participation_gini,
    update_budget_queue,
    update_participation_queue,
)
from utils.torch_utils import *


class Aggregator(ABC):
    r""" Base class for Aggregator. `Aggregator` dictates communications between clients

    Attributes
    ----------
    clients: List[Client]

    test_clients: List[Client]

    global_learners_ensemble: List[Learner]

    sampling_rate: proportion of clients used at each round; default is `1.`

    sample_with_replacement: is True, client are sampled with replacement; default is False

    n_clients:

    n_learners:

    clients_weights:

    model_dim: dimension if the used model

    c_round: index of the current communication round

    log_freq:

    verbose: level of verbosity, `0` to quiet, `1` to show global logs and `2` to show local logs; default is `0`

    global_train_logger:

    global_test_logger:

    rng: random number generator

    np_rng: numpy random number generator

    Methods
    ----------
    __init__
    mix

    update_clients

    update_test_clients

    write_logs

    save_state

    load_state

    """

    def __init__(
            self,
            clients,
            global_learners_ensemble,
            log_freq,
            global_train_logger,
            global_test_logger,
            sampling_rate=1.,
            sample_with_replacement=False,
            test_clients=None,
            verbose=0,
            seed=None,
            k=None,
            incentive_config=None,
            *args,
            **kwargs
    ):

        rng_seed = (seed if (seed is not None and seed >= 0) else int(time.time()))
        self.rng = random.Random(rng_seed)
        self.np_rng = np.random.default_rng(rng_seed)

        if test_clients is None:
            test_clients = []

        self.clients = clients
        self.test_clients = test_clients

        self.global_learners_ensemble = global_learners_ensemble
        self.device = self.global_learners_ensemble.device
        self.incentive_config = incentive_config
        self.offload_client_models = bool(
            incentive_config is not None
            and getattr(incentive_config, "offload_client_models", False)
        )
        self.client_storage_device = torch.device("cpu")

        self.log_freq = log_freq
        self.verbose = verbose
        self.global_train_logger = global_train_logger
        self.global_test_logger = global_test_logger

        self.model_dim = self.global_learners_ensemble.model_dim

        self.n_clients = len(clients)
        self.n_test_clients = len(test_clients)
        self.n_learners = len(self.global_learners_ensemble)
        self.evaluation_protocol = (
            "independent_test_clients"
            if self.n_test_clients > 0
            else "train_client_holdout"
        )

        self.latest_train_loss = 0.0
        self.latest_train_accuracy = 0.0
        self.latest_test_loss = 0.0
        self.latest_test_accuracy = 0.0

        self.clients_weights = \
            torch.tensor(
                [client.n_train_samples for client in self.clients],
                dtype=torch.float32
            )

        self.clients_weights = self.clients_weights / self.clients_weights.sum()

        self.sampling_rate = sampling_rate
        self.sample_with_replacement = sample_with_replacement
        self.n_clients_per_round = max(1, int(self.sampling_rate * self.n_clients))
        self.sampled_clients = list()

        self.c_round = 0

        self.k = k
        self.cluster_dict = {}
        self.cluster_clients = {}
        self.round_total_payment = 0.0
        self.total_payment = 0.0
        self.round_client_records = []
        self.round_global_record = {}
        self.cumulative_contribution = 0.0
        self.budget_queue = 0.0
        self.participation_queues = {client.clientID: 0.0 for client in self.clients}
        self.availability_counts = {client.clientID: 0 for client in self.clients}
        self.eligibility_counts = {client.clientID: 0 for client in self.clients}
        self.round_selection_diagnostics = {}
        self.round_omega = 0.0
        self.round_budget_queue_before = 0.0
        self.round_participation_queues_before = dict(self.participation_queues)
        self.round_cumulative_contribution_before = 0.0
        self.round_cumulative_payment_before = 0.0
        self.oort_preferred_duration = 1.0
        self.oort_round_utilities = []
        self.cafe_carbon_queue = 0.0
        self.cafe_average_carbon_cost = 0.0
        self.cafe_effective_carbon_budget = 0.0
        self.cafe_effective_carbon_cost_budget = 0.0
        self.cafe_cumulative_carbon_cost = 0.0
        self.round_cafe_carbon_queue_before = 0.0
        first_global_learner = self.global_learners_ensemble[0]
        scheduler_base_lrs = getattr(first_global_learner.lr_scheduler, "base_lrs", None)
        self.initial_learning_rate = float(
            scheduler_base_lrs[0]
            if scheduler_base_lrs
            else first_global_learner.optimizer.param_groups[0]["lr"]
        )
        self.round_learning_rate = self.initial_learning_rate
        if self.incentive_config is not None:
            config = self.incentive_config
            if config.lr_schedule_clock == "global_round":
                for client in self.clients:
                    for learner in client.learners_ensemble:
                        learner.scheduler_step_enabled = False
                for learner in self.global_learners_ensemble:
                    learner.scheduler_step_enabled = False
            durations = [
                max(float(getattr(client, "oort_estimated_duration", 1.0)), 1e-12)
                for client in self.clients
            ]
            if config.oort_preferred_duration > 0:
                self.oort_preferred_duration = config.oort_preferred_duration
            elif durations:
                self.oort_preferred_duration = float(np.median(durations))
            self.cafe_carbon_queue = config.cafe_initial_queue
            reference_costs = []
            for client in self.clients:
                reference = Carbon.carbonEmissionRecords(
                    config.model_size,
                    getattr(client, "upload_rate", config.upload_rate),
                    getattr(client, "download_rate", config.download_rate),
                    config.router_energy,
                    config.client_comm_energy,
                    1,
                    config.number_epochs,
                    config.frequency,
                    config.number_samples,
                    config.workload,
                    [1.0],
                    [client.energyClient],
                    [getattr(client, "base_carbon_intensity", client.carbonIntensity)],
                )[0]
                reference_costs.append(
                    reference["total_carbon"] * config.carbon_utility_scale
                )
            mean_reference_cost = float(np.mean(reference_costs)) if reference_costs else 0.0
            self.cafe_average_carbon_cost = (
                config.cafe_carbon_budget_ratio
                * mean_reference_cost
                * self.n_clients_per_round
            )
            self.cafe_effective_carbon_cost_budget = (
                self.cafe_average_carbon_cost * config.total_rounds
            )
            self.cafe_effective_carbon_budget = (
                self.cafe_effective_carbon_cost_budget
                / config.carbon_utility_scale
            )
        self.write_logs()

    def _learning_rate_for_round(self, round_number):
        config = self.incentive_config
        if config is None or config.lr_schedule_clock != "global_round":
            return float(self.global_learners_ensemble[0].optimizer.param_groups[0]["lr"])
        scheduler = self.global_learners_ensemble[0].lr_scheduler
        if scheduler is not None and type(scheduler).__name__ == "MultiStepLR":
            if round_number <= 50:
                return self.initial_learning_rate
            if round_number <= 75:
                return self.initial_learning_rate * 0.1
            return self.initial_learning_rate * 0.01
        return self.initial_learning_rate

    def _set_round_learning_rate(self, selected_records):
        self.round_learning_rate = self._learning_rate_for_round(self.c_round + 1)
        for record in selected_records:
            for learner in record["client"].learners_ensemble:
                learner.set_learning_rate(self.round_learning_rate)
    @abstractmethod
    def mix(self):
        pass

    @abstractmethod
    def update_clients(self):
        pass

    def update_test_clients(self):
        if getattr(self, "offload_client_models", False):
            return
        for client in self.test_clients:
            for learner_id, learner in enumerate(client.learners_ensemble):
                copy_model(target=learner.model, source=self.global_learners_ensemble[learner_id].model)

        for client in self.test_clients:
            client.update_sample_weights()
            client.update_learners_weights()

    def write_logs(self):
        self.update_test_clients()
        tr_acc=[]
        tr_loss=[]
        tr_round=[]
        tst_acc =[]
        tst_round = []
        for global_logger, clients in [
            (self.global_train_logger, self.clients),
            (self.global_test_logger, self.test_clients)
        ]:
            if len(clients) == 0:
                continue

            global_train_loss = 0.
            global_train_acc = 0.
            global_test_loss = 0.
            global_test_acc = 0.

            total_n_samples = 0
            total_n_test_samples = 0

            for client_id, client in enumerate(clients):

                if getattr(self, "offload_client_models", False):
                    train_loss, train_acc = self.global_learners_ensemble.evaluate_iterator(
                        client.val_iterator
                    )
                    test_loss, test_acc = self.global_learners_ensemble.evaluate_iterator(
                        client.test_iterator
                    )
                    client.logger.add_scalar("Train/Loss", train_loss, client.counter)
                    client.logger.add_scalar("Train/Metric", train_acc, client.counter)
                    client.logger.add_scalar("Test/Loss", test_loss, client.counter)
                    client.logger.add_scalar("Test/Metric", test_acc, client.counter)
                else:
                    train_loss, train_acc, test_loss, test_acc = client.write_logs()

                # print(f"train_loss {train_loss}, train_acc {train_acc}, test_loss {test_loss}, test_acc {test_acc}")
                if self.verbose > 1:
                    print("*" * 30)
                    print(f"Client {client_id}..")

                    with np.printoptions(precision=3, suppress=True):
                        print("Pi: ", client.learners_weights.numpy())

                    print(f"Train Loss: {train_loss:.3f} | Train Acc: {train_acc * 100:.3f}%|", end="")
                    print(f"Test Loss: {test_loss:.3f} | Test Acc: {test_acc * 100:.3f}% |")

                global_train_loss += train_loss * client.n_train_samples
                global_train_acc += train_acc * client.n_train_samples
                global_test_loss += test_loss * client.n_test_samples
                global_test_acc += test_acc * client.n_test_samples

                total_n_samples += client.n_train_samples
                total_n_test_samples += client.n_test_samples

            global_train_loss /= total_n_samples
            global_test_loss /= total_n_test_samples
            global_train_acc /= total_n_samples
            global_test_acc /= total_n_test_samples

            if self.verbose > 0:
                print("+" * 30)
                print("Global..")
                print(f"Train Loss: {global_train_loss:.3f} | Train Acc: {global_train_acc * 100:.3f}% |", end="")
                print(f"Test Loss: {global_test_loss:.3f} | Test Acc: {global_test_acc * 100:.3f}% |")
                print("+" * 50)
            tr_acc.append(global_train_acc)
            tr_round.append(self.c_round)
            tst_acc.append(global_test_acc)
            tst_round.append(self.c_round)
            global_logger.add_scalar("Train/Loss", global_train_loss, self.c_round)
            global_logger.add_scalar("Train/Metric", global_train_acc, self.c_round)
            global_logger.add_scalar("Test/Loss", global_test_loss, self.c_round)
            global_logger.add_scalar("Test/Metric", global_test_acc, self.c_round)
            if global_logger == self.global_train_logger:
                self.latest_train_loss = float(global_train_loss)
                self.latest_train_accuracy = float(global_train_acc)
                if self.n_test_clients == 0:
                    self.latest_test_loss = float(global_test_loss)
                    self.latest_test_accuracy = float(global_test_acc)
            elif global_logger == self.global_test_logger:
                self.latest_test_loss = float(global_test_loss)
                self.latest_test_accuracy = float(global_test_acc)

        if self.verbose > 0:
            print("#" * 80)


        return tr_acc, tr_round, tst_acc , tst_round
    def save_state(self, dir_path):
        """
        save the state of the aggregator, i.e., the state dictionary of each `learner` in `global_learners_ensemble`
         as `.pt` file, and `learners_weights` for each client in `self.clients` as a single numpy array (`.np` file).

        :param dir_path:
        """
        for learner_id, learner in enumerate(self.global_learners_ensemble):
            save_path = os.path.join(dir_path, f"chkpts_{learner_id}.pt")
            torch.save(learner.model.state_dict(), save_path)

        learners_weights = np.zeros((self.n_clients, self.n_learners))
        test_learners_weights = np.zeros((self.n_test_clients, self.n_learners))

        for mode, weights, clients in [
            ['train', learners_weights, self.clients],
            ['test', test_learners_weights, self.test_clients]
        ]:
            save_path = os.path.join(dir_path, f"{mode}_client_weights.npy")

            for client_id, client in enumerate(clients):
                weights[client_id] = client.learners_ensemble.learners_weights

            np.save(save_path, weights)

    def load_state(self, dir_path):
        """
        load the state of the aggregator, i.e., the state dictionary of each `learner` in `global_learners_ensemble`
         from a `.pt` file, and `learners_weights` for each client in `self.clients` from numpy array (`.np` file).

        :param dir_path:
        """
        for learner_id, learner in enumerate(self.global_learners_ensemble):
            chkpts_path = os.path.join(dir_path, f"chkpts_{learner_id}.pt")
            learner.model.load_state_dict(torch.load(chkpts_path))

        learners_weights = np.zeros((self.n_clients, self.n_learners))
        test_learners_weights = np.zeros((self.n_test_clients, self.n_learners))

        for mode, weights, clients in [
            ['train', learners_weights, self.clients],
            ['test', test_learners_weights, self.test_clients]
        ]:
            chkpts_path = os.path.join(dir_path, f"{mode}_client_weights.npy")

            weights = np.load(chkpts_path)

            for client_id, client in enumerate(clients):
                client.learners_ensemble.learners_weights = weights[client_id]

    def sample_clients(self):
        """
        sample a list of clients without repetition

        """
        cluster_flag =0
        self.n_clients_per_round = max(1, int(self.sampling_rate * self.n_clients))
        if self.sample_with_replacement:
            self.sampled_clients = \
                self.rng.choices(
                    population=self.clients,
                    weights=self.clients_weights,
                    k=self.n_clients_per_round,
                )
        else:
            self.sampled_clients = self.rng.sample(self.clients, k=self.n_clients_per_round)
       # test = []
        #for client in self.sampled_clients:
        #    test.append([client.clientID,client.cluster_id ,client.carbonIntensity])
       # print(test)

        if self.sampling_rate < 0.5 and cluster_flag ==1:
            for i in range(len(self.sampled_clients)):
                if self.sampled_clients[i].carbonIntensity > 200:
                    self.sampled_clients[i] = self.cluster_clients[self.sampled_clients[i].cluster_id]



       # test = []
       # for client in self.sampled_clients:
        #    test.append([client.clientID, client.cluster_id, client.carbonIntensity])
       # print(test)

class NoCommunicationAggregator(Aggregator):
    r"""Clients do not communicate. Each client work locally

    """

    def mix(self):
        self.sample_clients()

        for client in self.sampled_clients:
            client.step()

        self.c_round += 1
        tr_acc, tr_round, test_acc, test_round = [] , [] , [] , []
        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round  = self.write_logs()
        return tr_acc, tr_round , test_acc, test_round

    def update_clients(self):
        pass


class CentralizedAggregator(Aggregator):
    r""" Standard Centralized Aggregator.
     All clients get fully synchronized with the average client.
    """

    # for each round apply this
    def mix(self):
        self.sample_clients()

        for client in self.sampled_clients:
            client.step()

        for learner_id, learner in enumerate(self.global_learners_ensemble):
            learners = [client.learners_ensemble[learner_id] for client in self.clients]
            average_learners(learners, learner, weights=self.clients_weights)

        # assign the updated model to all clients
        self.update_clients()

        self.c_round += 1
        tr_acc, tr_round , test_acc, test_round = [] , [] , [] , []
        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()
        return tr_acc, tr_round , test_acc, test_round
    def update_clients(self):
       # print("hello")
        for client in self.clients:
            for learner_id, learner in enumerate(client.learners_ensemble):
                copy_model(learner.model, self.global_learners_ensemble[learner_id].model)

                if callable(getattr(learner.optimizer, "set_initial_params", None)):
                    learner.optimizer.set_initial_params(
                        self.global_learners_ensemble[learner_id].model.parameters()
                    )


class FjordAggregator(Aggregator):
    r"""
    Aggregator for Fjord .

    """


   # print(end - start)

    def _prepare_offloaded_client(self, client):
        client.learners_ensemble.to(self.device)
        for learner_id, learner in enumerate(client.learners_ensemble):
            copy_model(
                target=learner.model,
                source=self.global_learners_ensemble[learner_id].model,
            )
            if callable(getattr(learner.optimizer, "set_initial_params", None)):
                learner.optimizer.set_initial_params(
                    self.global_learners_ensemble[learner_id].model.parameters()
                )

    def _release_offloaded_client(self, client):
        client.learners_ensemble.free_gradients()
        client.learners_ensemble.to(self.client_storage_device)

    def _candidate_records(self):
        config = self.incentive_config
        candidate_records = []
        self.round_omega = marginal_benefit_weight(
            self.cumulative_contribution,
            config.platform_value_max,
            config.saturation_xi,
        )
        for client in self.clients:
            if not client.current_available:
                continue

            full_carbon_record = Carbon.carbonEmissionRecords(
                config.model_size,
                getattr(client, "upload_rate", config.upload_rate),
                getattr(client, "download_rate", config.download_rate),
                config.router_energy,
                config.client_comm_energy,
                1,
                config.number_epochs,
                config.frequency,
                config.number_samples,
                config.workload,
                [1.0],
                [client.energyClient],
                [client.carbonIntensity]
            )[0]
            client.current_carbon_coefficient = (
                full_carbon_record["total_carbon"] * config.carbon_utility_scale
            )
            # Paper a_i is full-width communication + computation energy,
            # not energyClient (which is only the computation power factor).
            full_training_energy = (
                full_carbon_record["communication_energy"]
                + full_carbon_record["computation_energy"]
            )
            p_i = client.selectgreen_p()
            p_squared = p_i ** 2
            communication_carbon = full_carbon_record["communication_carbon"] * p_squared
            computation_carbon = full_carbon_record["computation_carbon"] * p_squared
            physical_carbon = communication_carbon + computation_carbon
            carbon_cost = physical_carbon * config.carbon_utility_scale
            contribution = client.data_value * p_i
            fixed_participation_cost = getattr(client, "fixed_participation_cost", 0.0)
            privacy_opportunity_cost = getattr(client, "privacy_opportunity_cost", 0.0)
            private_cost_term = (
                client.private_cost * (p_i ** 2)
                + fixed_participation_cost
                + privacy_opportunity_cost
            )
            fairness_bonus = 0.0
            payment = 0.0
            if config.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}:
                payment = green_payment(
                    client.data_value,
                    p_i,
                    carbon_cost,
                    client.private_cost,
                    client.selected_count,
                    config
                )
            utility = client_utility(
                payment,
                client.private_cost,
                p_i,
                fixed_participation_cost,
                privacy_opportunity_cost,
            )
            linearized_value = linearized_green_value(
                contribution,
                carbon_cost,
                payment,
                self.round_omega,
                config.platform_carbon_weight,
            )
            participation_queue = 0.0
            if config.fairness_queue_enabled:
                participation_queue = self.participation_queues[client.clientID]
            drift_value = drift_plus_penalty_value(
                linearized_value,
                payment,
                self.budget_queue,
                participation_queue,
                config.lyapunov_nu,
            )
            record = {
                "client": client,
                "client_id": client.clientID,
                "p_i": p_i,
                "data_value": client.data_value,
                "carbon_intensity": client.carbonIntensity,
                "a_i": full_training_energy,
                "private_cost": client.private_cost,
                "fixed_participation_cost": fixed_participation_cost,
                "privacy_opportunity_cost": privacy_opportunity_cost,
                "private_cost_term": private_cost_term,
                "payment": payment,
                "utility": utility,
                "contribution": contribution,
                "communication_carbon": communication_carbon,
                "computation_carbon": computation_carbon,
                "carbon": physical_carbon,
                "carbon_cost": carbon_cost,
                "fairness_bonus": fairness_bonus,
                "participation_queue": participation_queue,
                "marginal_weight": self.round_omega,
                "linearized_value": linearized_value,
                "safe_marginal_weight": self.round_omega,
                "utility_safe_value": linearized_value,
                "utility_safe_eligible": 1,
                "removed_by_utility_guard": 0,
                "drift_value": drift_value,
                "drift_value_positive": max(drift_value, 0.0),
                "green_score": drift_value if config.uses_fptas else 0.0,
                "selection_policy": config.mechanism,
                "selection_score": 0.0,
                "payment_applicable": int(
                    config.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}
                ),
                "statistical_utility": None,
                "estimated_duration": None,
                "exploration_bonus": 0.0,
                "oort_explored": False,
                "data_signature": getattr(client, "data_signature", []),
                "cafe_marginal_value": None,
                "carbon_budget_feasible": 1,
            }
            if config.mechanism == "Oort":
                score, uncertainty = oort_client_score(
                    client.oort_statistical_utility,
                    client.oort_estimated_duration,
                    self.oort_preferred_duration,
                    config.oort_system_penalty,
                    self.c_round,
                    client.oort_last_selected_round,
                )
                record.update({
                    "green_score": score,
                    "selection_score": score,
                    "statistical_utility": client.oort_statistical_utility,
                    "estimated_duration": client.oort_estimated_duration,
                    "exploration_bonus": uncertainty,
                    "oort_explored": client.oort_explored,
                })
            candidate_records.append(record)

        if not config.uses_fptas:
            if config.mechanism not in {"Oort", "CAFE"}:
                scores = green_scores(candidate_records, config.epsilon, fairness_enabled=False)
                for record, score in zip(candidate_records, scores):
                    record["green_score"] = score
                    record["selection_score"] = score
        return candidate_records

    def _select_candidate_records(self, candidate_records):
        config = self.incentive_config
        remaining_total_budget = max(0.0, config.total_budget - self.total_payment)
        round_budget = min(config.round_budget, remaining_total_budget)
        requires_ir = (
            config.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}
            and not config.no_individual_rationality
        )
        requires_budget = config.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}
        for record in candidate_records:
            record["selected_by_core_fptas"] = 0
            record["selected_by_stability_fill"] = 0
            record["coverage_anchor"] = 0
            record["ir_feasible"] = int(not requires_ir or record["utility"] >= 0)
            record["budget_feasible"] = int(
                not requires_budget or 0.0 <= record["payment"] <= round_budget
            )
            record["positive_objective"] = int(record.get("drift_value_positive", 0.0) > 0.0)
            record["removed_by_utility_guard"] = 0

        base_eligible_records = [
            record for record in candidate_records
            if record["ir_feasible"] and record["budget_feasible"]
        ]
        safe_delta_upper_bound = sum(sorted(
            (max(float(record.get("contribution", 0.0)), 0.0) for record in base_eligible_records),
            reverse=True,
        )[:self.n_clients_per_round])
        safe_marginal_weight = marginal_benefit_weight(
            getattr(self, "cumulative_contribution", 0.0) + safe_delta_upper_bound,
            config.platform_value_max,
            config.saturation_xi,
        )
        for record in candidate_records:
            safe_value = linearized_green_value(
                record.get("contribution", 0.0),
                record.get("carbon_cost", 0.0),
                record.get("payment", 0.0),
                safe_marginal_weight,
                config.platform_carbon_weight,
            )
            record["safe_marginal_weight"] = safe_marginal_weight
            record["utility_safe_value"] = safe_value
            record["utility_safe_eligible"] = int(
                record["ir_feasible"]
                and record["budget_feasible"]
                and (safe_value > 0.0 or not config.utility_guard_enabled)
            )
            record["solver_feasible"] = int(
                record["utility_safe_eligible"]
                and (record["positive_objective"] or not config.uses_fptas)
            )
        safe_candidate_count = sum(
            record["utility_safe_eligible"] for record in candidate_records
        )
        guard_rejected_candidates = sum(
            record["ir_feasible"]
            and record["budget_feasible"]
            and not record["utility_safe_eligible"]
            for record in candidate_records
        )
        self.round_selection_diagnostics = {
            "candidate_count": len(candidate_records),
            "available_count": len(candidate_records),
            "eligible_count": len(base_eligible_records),
            "utility_safe_candidate_count": safe_candidate_count,
            "utility_guard_rejected_candidates": guard_rejected_candidates,
            "safe_delta_upper_bound": safe_delta_upper_bound,
            "safe_marginal_weight": safe_marginal_weight,
            "utility_guard_activated": int(guard_rejected_candidates > 0),
            "utility_guard_postcheck_activated": 0,
            "pre_guard_selected_clients": 0,
            "post_guard_selected_clients": 0,
            "predicted_exact_utility_pre_guard": 0.0,
            "predicted_exact_utility": 0.0,
            "utility_guard_skip_reason": "",
            "feasible_count": sum(record["solver_feasible"] for record in candidate_records),
            "max_items": self.n_clients_per_round,
            "effective_budget": round_budget,
            "epsilon": 0.0,
            "kappa": 0.0,
            "objective": 0.0,
            "scaled_objective": 0,
            "payment": 0.0,
        }
        if not candidate_records:
            if config.utility_guard_enabled:
                self.round_selection_diagnostics["utility_guard_skip_reason"] = (
                    "no_available_candidate"
                )
            if config.uses_stable_fptas:
                reasons = []
                if config.min_selected_clients > 0:
                    reasons.append(
                        f"candidate_unavailable:selected_count=0<{config.min_selected_clients}"
                    )
                if config.min_model_coverage > 0:
                    reasons.append(
                        f"coverage_candidate_unavailable:max_selected_p=0<{config.min_model_coverage:.6g}"
                    )
                self.round_selection_diagnostics.update({
                    "core_selected_count": 0,
                    "stability_fill_count": 0,
                    "coverage_anchor_client_id": "",
                    "stability_shortfall": ";".join(reasons),
                })
            return []

        if config.mechanism == "Oort":
            selected = select_oort_records(
                candidate_records,
                self.n_clients_per_round,
                config.oort_exploration_rate,
            )
            self.round_selection_diagnostics["objective"] = sum(
                record.get("selection_score", 0.0) for record in selected
            )
            self.round_selection_diagnostics["payment"] = 0.0
            return selected

        if config.mechanism == "CAFE":
            selected, diagnostics = select_cafe_records(
                candidate_records,
                self.n_clients_per_round,
                config.cafe_utility_weight,
                self.cafe_carbon_queue,
            )
            for record in candidate_records:
                record["selection_score"] = record.get("cafe_marginal_value", 0.0)
                record["green_score"] = record["selection_score"]
                record["carbon_budget_feasible"] = int(
                    self.cafe_cumulative_carbon_cost + record["carbon_cost"]
                    <= self.cafe_effective_carbon_cost_budget + config.epsilon
                )
            self.round_selection_diagnostics.update({
                "objective": diagnostics["objective"],
                "payment": 0.0,
                "cafe_facility_utility": diagnostics["facility_utility"],
                "cafe_carbon_cost": diagnostics["carbon_cost"],
            })
            return selected

        if config.uses_fptas:
            feasible_records = [
                record for record in candidate_records
                if record["utility_safe_eligible"]
            ]

            max_value = max(
                [record["drift_value_positive"] for record in feasible_records] or [0.0]
            )
            epsilon = config.fptas_epsilon
            if config.adaptive_fptas:
                epsilon = adaptive_fptas_epsilon(
                    config.fptas_epsilon,
                    config.fptas_additive_tolerance,
                    self.n_clients_per_round,
                    max_value,
                )
            selected, solver_diagnostics = cardinality_knapsack_fptas(
                feasible_records,
                budget=round_budget,
                max_items=self.n_clients_per_round,
                epsilon=epsilon,
            )
            diagnostics = dict(self.round_selection_diagnostics)
            diagnostics.update(solver_diagnostics)
            diagnostics["effective_budget"] = round_budget
            diagnostics["available_count"] = len(candidate_records)
            diagnostics["eligible_count"] = len(base_eligible_records)
            diagnostics["utility_safe_candidate_count"] = len(feasible_records)
            diagnostics["feasible_count"] = sum(
                record["solver_feasible"] for record in candidate_records
            )
            diagnostics["max_items"] = self.n_clients_per_round
            for record in selected:
                record["selected_by_core_fptas"] = 1
            diagnostics.update({
                "core_selected_count": len(selected),
                "stability_fill_count": 0,
                "coverage_anchor_client_id": "",
                "stability_shortfall": "",
            })
            if config.uses_stable_fptas:
                selected = self._apply_stability_guarantees(
                    selected,
                    feasible_records,
                    round_budget,
                    diagnostics,
                )
            selected = self._apply_utility_guard(selected, diagnostics)
            self.round_selection_diagnostics = diagnostics
            return selected

        if config.mechanism in {"FedAvg-Random", "FjORD"}:
            self.rng.shuffle(candidate_records)
            ranked = candidate_records
        elif config.mechanism == "LowCarbon-First":
            ranked = sorted(candidate_records, key=lambda record: record["carbon_intensity"])
        elif config.mechanism == "DataValue-First":
            ranked = sorted(candidate_records, key=lambda record: record["data_value"], reverse=True)
        elif config.mechanism in {"FedGreen", "CarbonAware-Selection"}:
            ranked = sorted(candidate_records, key=lambda record: record["green_score"], reverse=True)
        else:
            ranked = sorted(candidate_records, key=lambda record: record["green_score"], reverse=True)

        if config.selection_rule == "probability" and config.mechanism not in {"FedAvg-Random", "FjORD"}:
            weights = np.asarray([max(record["green_score"], 0.0) for record in ranked], dtype=float)
            if weights.sum() > 0:
                weights = weights / weights.sum()
                sampled_indices = self.np_rng.choice(
                    len(ranked),
                    size=min(self.n_clients_per_round, len(ranked)),
                    replace=False,
                    p=weights
                )
                ranked = [ranked[idx] for idx in sampled_indices]

        selected = []
        budget_used = 0.0
        for record in ranked:
            if len(selected) >= self.n_clients_per_round:
                break
            if config.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}:
                if not config.no_individual_rationality and record["utility"] < 0:
                    continue
                if budget_used + record["payment"] > round_budget:
                    continue
            selected.append(record)
            budget_used += record["payment"]

        if not selected and ranked and config.mechanism not in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}:
            selected = ranked[:1]
        self.round_selection_diagnostics["objective"] = sum(
            max(record.get("drift_value", record.get("green_score", 0.0)), 0.0)
            for record in selected
        )
        self.round_selection_diagnostics["payment"] = budget_used
        return selected

    def _exact_selected_platform_utility(self, selected):
        config = self.incentive_config
        return exact_round_platform_utility(
            getattr(self, "cumulative_contribution", 0.0),
            sum(float(record.get("contribution", 0.0)) for record in selected),
            sum(float(record.get("carbon_cost", 0.0)) for record in selected),
            sum(float(record.get("payment", 0.0)) for record in selected),
            config.platform_value_max,
            config.saturation_xi,
            config.platform_carbon_weight,
        )

    def _apply_utility_guard(self, selected, diagnostics):
        """Enforce exact non-negative platform surplus before local training."""
        config = self.incentive_config
        selected = list(selected)
        pre_guard_utility = self._exact_selected_platform_utility(selected)
        diagnostics.update({
            "pre_guard_selected_clients": len(selected),
            "post_guard_selected_clients": len(selected),
            "predicted_exact_utility_pre_guard": pre_guard_utility,
            "predicted_exact_utility": pre_guard_utility,
        })
        if not config.utility_guard_enabled:
            return selected

        threshold = float(config.min_round_platform_utility)
        if not selected:
            if diagnostics.get("eligible_count", 0) == 0:
                diagnostics["utility_guard_skip_reason"] = "no_ir_budget_eligible_candidate"
            elif diagnostics.get("utility_safe_candidate_count", 0) == 0:
                diagnostics["utility_guard_skip_reason"] = "no_utility_safe_candidate"
            else:
                diagnostics["utility_guard_skip_reason"] = "no_positive_drift_candidate"
            return selected
        if pre_guard_utility > threshold + config.epsilon:
            return selected

        diagnostics["utility_guard_activated"] = 1
        diagnostics["utility_guard_postcheck_activated"] = 1
        if config.utility_guard == "skip_round":
            for record in selected:
                record["removed_by_utility_guard"] = 1
            selected = []
        else:
            while selected and self._exact_selected_platform_utility(selected) <= threshold + config.epsilon:
                current_utility = self._exact_selected_platform_utility(selected)
                ranked_removals = []
                for record in selected:
                    without_record = [item for item in selected if item is not record]
                    marginal_utility = (
                        current_utility - self._exact_selected_platform_utility(without_record)
                    )
                    ranked_removals.append((
                        marginal_utility,
                        -float(record.get("payment", 0.0)),
                        str(record.get("client_id", "")),
                        record,
                    ))
                victim = min(ranked_removals, key=lambda item: item[:3])[-1]
                victim["removed_by_utility_guard"] = 1
                selected.remove(victim)

        post_guard_utility = self._exact_selected_platform_utility(selected)
        diagnostics.update({
            "post_guard_selected_clients": len(selected),
            "predicted_exact_utility": post_guard_utility,
            "payment": sum(float(record.get("payment", 0.0)) for record in selected),
            "realized_objective": sum(
                float(record.get("drift_value", 0.0)) for record in selected
            ),
        })
        if not selected:
            diagnostics["utility_guard_skip_reason"] = "non_positive_exact_platform_utility"
        if config.uses_stable_fptas and len(selected) < config.min_selected_clients:
            suffix = "utility_guard_pruned_below_stability_target"
            existing = diagnostics.get("stability_shortfall", "")
            diagnostics["stability_shortfall"] = ";".join(filter(None, [existing, suffix]))
        return selected

    def _apply_stability_guarantees(self, core, feasible_records, round_budget, diagnostics):
        """Lexicographically extend an FPTAS core without violating IR or budget."""
        config = self.incentive_config
        capacity = self.n_clients_per_round
        requested_count = config.min_selected_clients
        fill_target = min(requested_count, capacity)
        selected = list(core)
        selected_ids = {record["client_id"] for record in selected}
        budget_used = sum(float(record["payment"]) for record in selected)
        def client_id_key(record):
            value = record["client_id"]
            try:
                return (0, int(value))
            except (TypeError, ValueError):
                return (1, str(value))

        ranked = sorted(
            (record for record in feasible_records if record["client_id"] not in selected_ids),
            key=lambda record: (
                -float(record.get("drift_value", 0.0)),
                float(record.get("payment", 0.0)),
                client_id_key(record),
            ),
        )

        def can_add(candidate):
            if len(selected) >= capacity:
                return False
            new_budget = budget_used + float(candidate["payment"])
            if new_budget > round_budget + config.epsilon:
                return False
            remaining_slots_needed = max(0, fill_target - (len(selected) + 1))
            if remaining_slots_needed == 0:
                return True
            remaining_payments = sorted(
                float(record["payment"])
                for record in ranked
                if record["client_id"] not in selected_ids
                and record["client_id"] != candidate["client_id"]
            )
            return (
                len(remaining_payments) >= remaining_slots_needed
                and new_budget + sum(remaining_payments[:remaining_slots_needed])
                <= round_budget + config.epsilon
            )

        def append(candidate, anchor=False):
            nonlocal budget_used
            selected.append(candidate)
            selected_ids.add(candidate["client_id"])
            budget_used += float(candidate["payment"])
            candidate["selected_by_stability_fill"] = 1
            if anchor:
                candidate["coverage_anchor"] = 1
                diagnostics["coverage_anchor_client_id"] = candidate["client_id"]

        max_selected_p = max((float(record["p_i"]) for record in selected), default=0.0)
        if max_selected_p + config.epsilon < config.min_model_coverage:
            for candidate in ranked:
                if (
                    candidate["client_id"] not in selected_ids
                    and float(candidate["p_i"]) + config.epsilon >= config.min_model_coverage
                ):
                    if can_add(candidate):
                        append(candidate, anchor=True)
                        break
                    if len(selected) >= capacity and selected:
                        removable = sorted(
                            selected,
                            key=lambda record: (
                                float(record.get("drift_value", 0.0)),
                                -float(record.get("payment", 0.0)),
                                client_id_key(record),
                            ),
                        )
                        victim = removable[0]
                        replacement_budget = (
                            budget_used - float(victim["payment"]) + float(candidate["payment"])
                        )
                        if replacement_budget <= round_budget + config.epsilon:
                            selected.remove(victim)
                            selected_ids.remove(victim["client_id"])
                            budget_used -= float(victim["payment"])
                            victim["selected_by_core_fptas"] = 0
                            append(candidate, anchor=True)
                            break

        for candidate in ranked:
            if len(selected) >= fill_target:
                break
            if candidate["client_id"] not in selected_ids and can_add(candidate):
                append(candidate)

        max_selected_p = max((float(record["p_i"]) for record in selected), default=0.0)
        reasons = []
        if len(selected) < requested_count:
            if capacity < requested_count:
                cause = "capacity_insufficient"
            elif len(feasible_records) < requested_count:
                cause = "ir_or_candidate_insufficient"
            else:
                cause = "budget_insufficient"
            reasons.append(f"{cause}:selected_count={len(selected)}<{requested_count}")
        if max_selected_p + config.epsilon < config.min_model_coverage:
            has_coverage_candidate = any(
                float(record["p_i"]) + config.epsilon >= config.min_model_coverage
                for record in feasible_records
            )
            cause = (
                "coverage_budget_or_capacity"
                if has_coverage_candidate
                else "coverage_candidate_unavailable"
            )
            reasons.append(
                f"{cause}:max_selected_p={max_selected_p:.6g}<{config.min_model_coverage:.6g}"
            )
        diagnostics.update({
            "stability_fill_count": sum(record["selected_by_stability_fill"] for record in selected),
            "stability_shortfall": ";".join(reasons),
            "payment": budget_used,
            "realized_objective": sum(float(record.get("drift_value", 0.0)) for record in selected),
        })
        return selected

    def _selection_outcome(self, record, selected):
        if selected:
            return "selected"
        if not record:
            return "unavailable"
        if not record.get("ir_feasible", 1):
            return "individual_rationality"
        if not record.get("budget_feasible", 1):
            return "individual_budget"
        if (
            self.incentive_config is not None
            and self.incentive_config.utility_guard_enabled
            and not record.get("utility_safe_eligible", 0)
        ):
            return "utility_unsafe"
        if record.get("removed_by_utility_guard", 0):
            return "removed_by_utility_guard"
        if (
            self.incentive_config is not None
            and self.incentive_config.uses_fptas
            and not record.get("positive_objective", 0)
        ):
            return "non_positive_objective"
        return "not_selected_by_rule"

    def _build_round_client_records(self, candidate_records, selected_records):
        record_by_id = {record["client"].clientID: record for record in candidate_records}
        selected_ids = {record["client"].clientID for record in selected_records}
        eligibility_counts = getattr(self, "eligibility_counts", {})
        rows = []
        for client in self.clients:
            record = record_by_id.get(client.clientID, {})
            selected = int(client.clientID in selected_ids)
            queue_before = self.round_participation_queues_before.get(client.clientID, 0.0)
            queue_after = self.participation_queues.get(client.clientID, queue_before)
            selected_count_after = client.selected_count
            eligible = int(
                record.get("ir_feasible", 0)
                and record.get("budget_feasible", 0)
                and (
                    not (
                        self.incentive_config is not None
                        and self.incentive_config.utility_guard_enabled
                    )
                    or record.get("utility_safe_eligible", 0)
                )
            )
            rows.append({
                "round": self.c_round,
                "client_id": client.clientID,
                "selected": selected,
                "available": int(client.current_available),
                "selection_outcome": self._selection_outcome(record, bool(selected)),
                "group": client.carbon_group,
                "d_i": client.data_value,
                "g_i": client.carbonIntensity,
                "theta_i": client.carbonIntensity,  # Paper theta_i(t); g_i is a legacy alias.
                "a_i": record.get("a_i"),  # Undefined here for offline clients.
                "F_i": getattr(client, "fixed_participation_cost", 0.0),
                "H_i": getattr(client, "privacy_opportunity_cost", 0.0),
                "c_i": client.private_cost,
                "p_i": record.get("p_i"),
                "candidate_payment": record.get("payment"),
                "candidate_utility": record.get("utility"),
                "candidate_contribution": record.get("contribution"),
                "candidate_carbon": record.get("carbon"),
                "candidate_communication_carbon": record.get("communication_carbon"),
                "candidate_computation_carbon": record.get("computation_carbon"),
                "candidate_carbon_cost": record.get("carbon_cost"),
                "candidate_private_cost": record.get("private_cost_term"),
                "payment": record.get("payment", 0.0) if selected else 0.0,
                "utility": record.get("utility", 0.0) if selected else 0.0,
                "carbon": record.get("carbon", 0.0) if selected else 0.0,
                "communication_carbon": record.get("communication_carbon", 0.0) if selected else 0.0,
                "computation_carbon": record.get("computation_carbon", 0.0) if selected else 0.0,
                "carbon_cost": record.get("carbon_cost", 0.0) if selected else 0.0,
                "green_score": record.get("green_score"),
                "fairness_bonus": record.get("fairness_bonus"),
                "marginal_weight": record.get("marginal_weight"),
                "safe_marginal_weight": record.get("safe_marginal_weight"),
                "linearized_value": record.get("linearized_value"),
                "utility_safe_value": record.get("utility_safe_value"),
                "utility_safe_eligible": record.get("utility_safe_eligible"),
                "removed_by_utility_guard": record.get("removed_by_utility_guard", 0),
                "drift_value": record.get("drift_value"),
                "drift_value_positive": record.get("drift_value_positive"),
                "ir_feasible": record.get("ir_feasible"),
                "budget_feasible": record.get("budget_feasible"),
                "positive_objective": record.get("positive_objective"),
                "solver_feasible": record.get("solver_feasible"),
                "selection_policy": record.get("selection_policy"),
                "selection_score": record.get("selection_score"),
                "payment_applicable": record.get("payment_applicable", 0),
                "statistical_utility": record.get("statistical_utility"),
                "estimated_duration": record.get("estimated_duration"),
                "exploration_bonus": record.get("exploration_bonus"),
                "oort_explored": record.get("oort_explored"),
                "cafe_marginal_value": record.get("cafe_marginal_value"),
                "carbon_budget_feasible": record.get("carbon_budget_feasible"),
                "participation_queue_before": queue_before,
                "participation_queue_after": queue_after,
                "participation_queue": queue_after,
                "eligible": eligible,
                "availability_count": self.availability_counts.get(client.clientID, 0),
                "availability_conditioned_rate": (
                    selected_count_after / max(self.availability_counts.get(client.clientID, 0), 1)
                ),
                "eligibility_count": eligibility_counts.get(client.clientID, 0),
                "eligibility_conditioned_rate": (
                    selected_count_after / max(eligibility_counts.get(client.clientID, 0), 1)
                ),
                "selected_count_before": selected_count_after - selected,
                "selected_count_after": selected_count_after,
                "selected_count": selected_count_after,
                "selected_by_core_fptas": record.get("selected_by_core_fptas", 0) if selected else 0,
                "selected_by_stability_fill": record.get("selected_by_stability_fill", 0) if selected else 0,
                "coverage_anchor": record.get("coverage_anchor", 0) if selected else 0,
            })
        return rows

    def _aggregate_selected_records(self, selected_records):
        if not selected_records:
            return
        selected_clients = [record["client"] for record in selected_records]
        selected_weights = torch.tensor(
            [client.n_train_samples for client in selected_clients],
            dtype=torch.float32,
        )
        selected_weights = selected_weights / selected_weights.sum()
        for learner_id, learner in enumerate(self.global_learners_ensemble):
            learners = [
                client.learners_ensemble[learner_id]
                for client in selected_clients
            ]
            fjord_average_learners(
                learners,
                learner,
                weights=selected_weights,
            )

    # for each round apply this
    def mix(self):
        tr_acc, tr_round, test_acc, test_round = [], [], [], []
        config = self.incentive_config
        self.round_budget_queue_before = self.budget_queue
        self.round_participation_queues_before = dict(self.participation_queues)
        self.round_cumulative_contribution_before = self.cumulative_contribution
        self.round_cumulative_payment_before = self.total_payment
        self.round_cafe_carbon_queue_before = self.cafe_carbon_queue
        if config is not None and config.mechanism == "Oort":
            window = config.oort_pacer_window
            if self.c_round > 0 and self.c_round % window == 0 and len(self.oort_round_utilities) >= 2 * window:
                previous = sum(self.oort_round_utilities[-2 * window:-window])
                recent = sum(self.oort_round_utilities[-window:])
                if previous > recent:
                    self.oort_preferred_duration += config.oort_pacer_step
        if config is None:
            self.sample_clients()
            candidate_records = []
            for client in self.sampled_clients:
                p_i = client.selectgreen_p()
                candidate_records.append({
                    "client": client,
                    "p_i": p_i,
                    "payment": 0.0,
                    "utility": 0.0,
                    "green_score": 0.0,
                    "fairness_bonus": 0.0,
                    "carbon": 0.0,
                    "communication_carbon": 0.0,
                    "computation_carbon": 0.0,
                })
            selected_records = candidate_records
        else:
            self.n_clients_per_round = max(1, int(self.sampling_rate * self.n_clients))
            for client in self.clients:
                client.update_round_state(self.c_round, config.carbon_mode, rng=self.rng)
            candidate_records = self._candidate_records()
            selected_records = self._select_candidate_records(candidate_records)
            self.sampled_clients = [record["client"] for record in selected_records]

        self._set_round_learning_rate(selected_records)

        timeArr = []
        pArr = []
        energyC = []
        carbonIntensity = []
        for record in selected_records:
            client = record["client"]
            try:
                if self.offload_client_models:
                    self._prepare_offloaded_client(client)
                for learner in client.learners_ensemble:
                    model_coverage_masks(learner.model, record["p_i"])
                    learner.model.p = float(record["p_i"])
                client.current_payment = record["payment"]
                client.current_utility = record["utility"]
                client.current_green_score = record["green_score"]
                client.current_fairness_bonus = record["fairness_bonus"]
                client.current_carbon = record["carbon"]
                pArr.append(record["p_i"])
                energyC.append(client.energyClient)
                carbonIntensity.append(client.carbonIntensity)
                start = time.time()
                client.step(return_updates=False)
                end = time.time()
            finally:
                if self.offload_client_models:
                    self._release_offloaded_client(client)
                else:
                    client.learners_ensemble.free_gradients()
            observed_duration = end - start
            timeArr.append(observed_duration)
            if config is not None and config.mechanism == "Oort":
                losses = [
                    float(getattr(client.learners_ensemble[index], "last_training_loss", 0.0))
                    for index in range(len(client.learners_ensemble))
                ]
                mean_loss = float(np.mean(losses)) if losses else 0.0
                client.oort_last_training_loss = mean_loss
                client.oort_statistical_utility = oort_statistical_utility(
                    client.n_train_samples,
                    mean_loss,
                )
                ema = config.oort_duration_ema
                client.oort_estimated_duration = (
                    ema * observed_duration
                    + (1.0 - ema) * client.oort_estimated_duration
                )
                client.oort_last_selected_round = self.c_round + 1
                client.oort_explored = True
            client.selected_count += 1
            client.total_payment += record["payment"]
            client.total_utility += record["utility"]

        self.round_total_payment = sum(record["payment"] for record in selected_records)
        self.total_payment += self.round_total_payment

        selected_ids = {record["client"].clientID for record in selected_records}
        round_carbon = sum(record["carbon"] for record in selected_records)
        round_carbon_cost = sum(record.get("carbon_cost", 0.0) for record in selected_records)
        round_communication_carbon = sum(record["communication_carbon"] for record in selected_records)
        round_computation_carbon = sum(record["computation_carbon"] for record in selected_records)
        round_contribution = sum(record.get("contribution", 0.0) for record in selected_records)
        round_model_benefit = 0.0
        if config is not None:
            round_model_benefit = exact_round_model_benefit(
                self.cumulative_contribution,
                round_contribution,
                config.platform_value_max,
                config.saturation_xi,
            )
            self.cumulative_contribution += round_contribution
            if config.mechanism in {"Incentive-FedGreen", "Fair-Incentive-FedGreen"}:
                self.budget_queue = update_budget_queue(
                    self.budget_queue,
                    self.round_total_payment,
                    config.average_budget_target,
                )
            record_by_id = {
                record["client"].clientID: record for record in candidate_records
            }
            for client in self.clients:
                client_id = client.clientID
                available = int(client.current_available)
                selected = int(client_id in selected_ids)
                candidate = record_by_id.get(client_id)
                eligible = int(
                    candidate is not None
                    and candidate.get("ir_feasible", 0)
                    and candidate.get("budget_feasible", 0)
                    and (
                        not config.utility_guard_enabled
                        or candidate.get("utility_safe_eligible", 0)
                    )
                )
                self.availability_counts[client_id] += available
                self.eligibility_counts[client_id] += eligible
                if config.fairness_queue_enabled:
                    self.participation_queues[client_id] = update_participation_queue(
                        self.participation_queues[client_id],
                        config.min_participation_rate,
                        eligible,
                        selected,
                    )

            if config.mechanism == "CAFE":
                self.cafe_cumulative_carbon_cost += round_carbon_cost
                self.cafe_carbon_queue = update_cafe_carbon_queue(
                    self.cafe_carbon_queue,
                    round_carbon_cost,
                    self.cafe_average_carbon_cost,
                )
            if config.mechanism == "Oort":
                self.oort_round_utilities.append(sum(
                    record.get("statistical_utility", 0.0) or 0.0
                    for record in selected_records
                ))

        self._aggregate_selected_records(selected_records)
        if not self.offload_client_models:
            self.update_clients()

        self.c_round += 1
        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()

        self.round_client_records = self._build_round_client_records(
            candidate_records,
            selected_records,
        )

        carbon_weight = config.platform_carbon_weight if config is not None else 1.0
        platform_utility = (
            round_model_benefit
            - carbon_weight * round_carbon_cost
            - self.round_total_payment
        )
        social_welfare = platform_utility + sum(record["utility"] for record in selected_records)
        max_selected_p = max((float(record["p_i"]) for record in selected_records), default=0.0)
        actual_parameter_coverage = (
            model_coverage_ratio(self.global_learners_ensemble[0].model, max_selected_p)
            if selected_records else 0.0
        )
        target_count = config.min_selected_clients if config is not None else 0
        stability_met = int(
            config is None
            or not config.uses_stable_fptas
            or (
                len(selected_records) >= target_count
                and max_selected_p + config.epsilon >= config.min_model_coverage
            )
        )
        fairness_shortfall_clients = sum(
            float(queue) > (config.epsilon if config is not None else 1e-8)
            for queue in self.participation_queues.values()
        )
        fairness_shortfall_total = sum(
            float(queue) for queue in self.participation_queues.values()
        )
        self.round_global_record = {
            "round": self.c_round,
            "total_carbon": round_carbon,
            "communication_carbon": round_communication_carbon,
            "computation_carbon": round_computation_carbon,
            "carbon_cost": round_carbon_cost,
            "model_benefit": round_model_benefit,
            "round_contribution": round_contribution,
            "cumulative_contribution_before": self.round_cumulative_contribution_before,
            "cumulative_contribution": self.cumulative_contribution,
            "round_payment": self.round_total_payment,
            "total_payment": self.round_total_payment,
            "cumulative_payment_before": self.round_cumulative_payment_before,
            "cumulative_payment": self.total_payment,
            "budget_used": self.round_total_payment,
            "platform_utility": platform_utility,
            "social_welfare": social_welfare,
            "participation_gini": participation_gini([client.selected_count for client in self.clients]),
            "budget_queue_before": self.round_budget_queue_before,
            "budget_queue_after": self.budget_queue,
            "budget_queue": self.budget_queue,
            "mean_participation_queue_before": float(np.mean(list(self.round_participation_queues_before.values()))) if self.round_participation_queues_before else 0.0,
            "mean_participation_queue_after": float(np.mean(list(self.participation_queues.values()))) if self.participation_queues else 0.0,
            "mean_participation_queue": float(np.mean(list(self.participation_queues.values()))) if self.participation_queues else 0.0,
            "fairness_shortfall_clients": fairness_shortfall_clients,
            "fairness_shortfall_total": fairness_shortfall_total,
            "fairness_shortfall_reason": (
                self.round_selection_diagnostics.get("utility_guard_skip_reason", "")
                or "eligibility_conditioned_participation_debt"
                if fairness_shortfall_clients > 0 else ""
            ),
            "round_fptas_epsilon": self.round_selection_diagnostics.get("epsilon", 0.0),
            "fptas_kappa": self.round_selection_diagnostics.get("kappa", 0.0),
            "scaled_selection_objective": self.round_selection_diagnostics.get("scaled_objective", 0),
            "selection_objective": self.round_selection_diagnostics.get("objective", 0.0),
            "core_selection_objective": self.round_selection_diagnostics.get("objective", 0.0),
            "realized_selection_objective": self.round_selection_diagnostics.get(
                "realized_objective",
                self.round_selection_diagnostics.get("objective", 0.0),
            ),
            "selection_candidates": self.round_selection_diagnostics.get("candidate_count", 0),
            "available_clients": self.round_selection_diagnostics.get("available_count", 0),
            "eligible_clients": self.round_selection_diagnostics.get("eligible_count", 0),
            "feasible_clients": self.round_selection_diagnostics.get("feasible_count", 0),
            "selection_capacity": self.round_selection_diagnostics.get("max_items", 0),
            "effective_round_budget": self.round_selection_diagnostics.get("effective_budget", 0.0),
            "solver_payment": self.round_selection_diagnostics.get("payment", 0.0),
            "utility_safe_candidates": self.round_selection_diagnostics.get(
                "utility_safe_candidate_count", 0
            ),
            "utility_guard_rejected_candidates": self.round_selection_diagnostics.get(
                "utility_guard_rejected_candidates", 0
            ),
            "safe_delta_upper_bound": self.round_selection_diagnostics.get(
                "safe_delta_upper_bound", 0.0
            ),
            "safe_marginal_weight": self.round_selection_diagnostics.get(
                "safe_marginal_weight", 0.0
            ),
            "pre_guard_selected_clients": self.round_selection_diagnostics.get(
                "pre_guard_selected_clients", len(selected_records)
            ),
            "post_guard_selected_clients": self.round_selection_diagnostics.get(
                "post_guard_selected_clients", len(selected_records)
            ),
            "predicted_exact_utility_pre_guard": self.round_selection_diagnostics.get(
                "predicted_exact_utility_pre_guard", platform_utility
            ),
            "predicted_exact_utility": self.round_selection_diagnostics.get(
                "predicted_exact_utility", platform_utility
            ),
            "utility_guard_activated": self.round_selection_diagnostics.get(
                "utility_guard_activated", 0
            ),
            "utility_guard_postcheck_activated": self.round_selection_diagnostics.get(
                "utility_guard_postcheck_activated", 0
            ),
            "utility_guard_skip_reason": self.round_selection_diagnostics.get(
                "utility_guard_skip_reason", ""
            ),
            "selected_clients": len(selected_records),
            "core_selected_clients": self.round_selection_diagnostics.get("core_selected_count", 0),
            "stability_fill_clients": self.round_selection_diagnostics.get("stability_fill_count", 0),
            "coverage_anchor_client_id": self.round_selection_diagnostics.get("coverage_anchor_client_id", ""),
            "max_selected_p": max_selected_p,
            "actual_parameter_coverage": actual_parameter_coverage,
            "stability_constraints_met": stability_met,
            "stability_shortfall": self.round_selection_diagnostics.get("stability_shortfall", ""),
            "learning_rate": self.round_learning_rate,
            "cafe_carbon_queue_before": self.round_cafe_carbon_queue_before,
            "cafe_carbon_queue_after": self.cafe_carbon_queue,
            "cafe_carbon_queue": self.cafe_carbon_queue,
            "cafe_average_carbon_cost": self.cafe_average_carbon_cost,
            "cafe_effective_carbon_budget": self.cafe_effective_carbon_budget,
            "cafe_effective_carbon_cost_budget": self.cafe_effective_carbon_cost_budget,
            "oort_preferred_duration_current": self.oort_preferred_duration,
        }

        return tr_acc, tr_round ,test_acc, test_round, timeArr , pArr , energyC , carbonIntensity , []
    def update_clients(self):
        if self.offload_client_models:
            return
        for client in self.clients:
            for learner_id, learner in enumerate(client.learners_ensemble):
                copy_model(learner.model, self.global_learners_ensemble[learner_id].model)
                if callable(getattr(learner.optimizer, "set_initial_params", None)):
                    learner.optimizer.set_initial_params(
                        self.global_learners_ensemble[learner_id].model.parameters()
                    )


class PersonalizedAggregator(CentralizedAggregator):
    r"""
    Clients do not synchronize there models, instead they only synchronize optimizers, when needed.

    """

    def update_clients(self):
        for client in self.clients:
            for learner_id, learner in enumerate(client.learners_ensemble):
                if callable(getattr(learner.optimizer, "set_initial_params", None)):
                    learner.optimizer.set_initial_params(self.global_learners_ensemble[learner_id].model.parameters())


class APFLAggregator(Aggregator):
    """

    """

    def __init__(
            self,
            clients,
            global_learners_ensemble,
            log_freq,
            global_train_logger,
            global_test_logger,
            alpha,
            sampling_rate=1.,
            sample_with_replacement=False,
            test_clients=None,
            verbose=0,
            seed=None
    ):
        super(APFLAggregator, self).__init__(
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            log_freq=log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            sampling_rate=sampling_rate,
            sample_with_replacement=sample_with_replacement,
            test_clients=test_clients,
            verbose=verbose,
            seed=seed
        )
        assert self.n_clients == 2, "APFL requires two learners"

        self.alpha = alpha

    def mix(self):
        self.sample_clients()

        for client in self.sampled_clients:
            for _ in range(client.local_steps):
                client.step(single_batch_flag=True)

                partial_average(
                    learners=[client.learners_ensemble[1]],
                    average_learner=client.learners_ensemble[0],
                    alpha=self.alpha
                )

        average_learners(
            learners=[client.learners_ensemble[0] for client in self.clients],
            target_learner=self.global_learners_ensemble[0],
            weights=self.clients_weights
        )

        # assign the updated model to all clients
        self.update_clients()

        self.c_round += 1

        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()
        return tr_acc, tr_round , test_acc, test_round
    def update_clients(self):
        for client in self.clients:

            copy_model(client.learners_ensemble[0].model, self.global_learners_ensemble[0].model)

            if callable(getattr(client.learners_ensemble[0].optimizer, "set_initial_params", None)):
                client.learners_ensemble[0].optimizer.set_initial_params(
                    self.global_learners_ensemble[0].model.parameters()
                )


class LoopLessLocalSGDAggregator(PersonalizedAggregator):
    """
    Implements L2SGD introduced in
    'Federated Learning of a Mixture of Global and Local Models'__. (https://arxiv.org/pdf/2002.05516.pdf)


    """

    def __init__(
            self,
            clients,
            global_learners_ensemble,
            log_freq,
            global_train_logger,
            global_test_logger,
            communication_probability,
            penalty_parameter,
            sampling_rate=1.,
            sample_with_replacement=False,
            test_clients=None,
            verbose=0,
            seed=None
    ):
        super(LoopLessLocalSGDAggregator, self).__init__(
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            log_freq=log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            sampling_rate=sampling_rate,
            sample_with_replacement=sample_with_replacement,
            test_clients=test_clients,
            verbose=verbose,
            seed=seed
        )

        self.communication_probability = communication_probability
        self.penalty_parameter = penalty_parameter

    @property
    def communication_probability(self):
        return self.__communication_probability

    @communication_probability.setter
    def communication_probability(self, communication_probability):
        self.__communication_probability = communication_probability

    def mix(self):
        communication_flag = self.np_rng.binomial(1, self.communication_probability, 1)
        tr_acc, tr_round = [] , []
        if communication_flag:
            for learner_id, learner in enumerate(self.global_learners_ensemble):
                learners = [client.learners_ensemble[learner_id] for client in self.clients]
                average_learners(learners, learner, weights=self.clients_weights)

                partial_average(
                    learners,
                    average_learner=learner,
                    alpha=self.penalty_parameter / self.communication_probability
                )

                self.update_clients()

                self.c_round += 1

                if self.c_round % self.log_freq == 0:
                    tr_acc, tr_round , test_acc, test_round = self.write_logs()
                return tr_acc, tr_round , test_acc, test_round
        else:
            self.sample_clients()
            for client in self.sampled_clients:
                client.step(single_batch_flag=True)
            return tr_acc, tr_round , test_acc, test_round

class ClusteredAggregator(Aggregator):
    """
    Implements
     `Clustered Federated Learning: Model-Agnostic Distributed Multi-Task Optimization under Privacy Constraints`.

     Follows implementation from https://github.com/felisat/clustered-federated-learning
    """

    def __init__(
            self,
            clients,
            global_learners_ensemble,
            log_freq,
            global_train_logger,
            global_test_logger,
            sampling_rate=1.,
            sample_with_replacement=False,
            test_clients=None,
            verbose=0,
            tol_1=0.4,
            tol_2=1.6,
            seed=None
    ):

        super(ClusteredAggregator, self).__init__(
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            log_freq=log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            sampling_rate=sampling_rate,
            sample_with_replacement=sample_with_replacement,
            test_clients=test_clients,
            verbose=verbose,
            seed=seed
        )

        assert self.n_learners == 1, "ClusteredAggregator only supports single learner clients."
        assert self.sampling_rate == 1.0, f"`sampling_rate` is {sampling_rate}, should be {1.0}," \
                                          f" ClusteredAggregator only supports full clients participation."

        self.tol_1 = tol_1
        self.tol_2 = tol_2

        self.global_learners = [self.global_learners_ensemble]
        self.clusters_indices = [np.arange(len(clients)).astype("int")]
        self.n_clusters = 1

    def mix(self):
        clients_updates = np.zeros((self.n_clients, self.n_learners, self.model_dim))

        for client_id, client in enumerate(self.clients):
            clients_updates[client_id] = client.step()

        similarities = np.zeros((self.n_learners, self.n_clients, self.n_clients))

        for learner_id in range(self.n_learners):
            similarities[learner_id] = pairwise_distances(clients_updates[:, learner_id, :], metric="cosine")

        similarities = similarities.mean(axis=0)

        new_cluster_indices = []
        for indices in self.clusters_indices:
            max_update_norm = np.zeros(self.n_learners)
            mean_update_norm = np.zeros(self.n_learners)

            for learner_id in range(self.n_learners):
                max_update_norm[learner_id] = LA.norm(clients_updates[indices], axis=1).max()
                mean_update_norm[learner_id] = LA.norm(np.mean(clients_updates[indices], axis=0))

            max_update_norm = max_update_norm.mean()
            mean_update_norm = mean_update_norm.mean()

            if mean_update_norm < self.tol_1 and max_update_norm > self.tol_2 and len(indices) > 2:
                clustering = AgglomerativeClustering(affinity="precomputed", linkage="complete")
                clustering.fit(similarities[indices][:, indices])
                cluster_1 = np.argwhere(clustering.labels_ == 0).flatten()
                cluster_2 = np.argwhere(clustering.labels_ == 1).flatten()
                new_cluster_indices += [cluster_1, cluster_2]
            else:
                new_cluster_indices += [indices]

        self.clusters_indices = new_cluster_indices

        self.n_clusters = len(self.clusters_indices)

        self.global_learners = [deepcopy(self.clients[0].learners_ensemble) for _ in range(self.n_clusters)]

        for cluster_id, indices in enumerate(self.clusters_indices):
            cluster_clients = [self.clients[i] for i in indices]
            for learner_id in range(self.n_learners):
                average_learners(
                    learners=[client.learners_ensemble[learner_id] for client in cluster_clients],
                    target_learner=self.global_learners[cluster_id][learner_id],
                    weights=self.clients_weights[indices] / self.clients_weights[indices].sum()
                )

        self.update_clients()

        self.c_round += 1

        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()
        return  tr_acc, tr_round , test_acc, test_round
    def update_clients(self):
        for cluster_id, indices in enumerate(self.clusters_indices):
            cluster_learners = self.global_learners[cluster_id]

            for i in indices:
                for learner_id, learner in enumerate(self.clients[i].learners_ensemble):
                    copy_model(
                        target=learner.model,
                        source=cluster_learners[learner_id].model
                    )

    def update_test_clients(self):
        pass


class AgnosticAggregator(CentralizedAggregator):
    """
    Implements
     `Agnostic Federated Learning`__(https://arxiv.org/pdf/1902.00146.pdf).

    """

    def __init__(
            self,
            clients,
            global_learners_ensemble,
            log_freq,
            global_train_logger,
            global_test_logger,
            lr_lambda,
            sampling_rate=1.,
            sample_with_replacement=False,
            test_clients=None,
            verbose=0,
            seed=None
    ):
        super(AgnosticAggregator, self).__init__(
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            log_freq=log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            sampling_rate=sampling_rate,
            sample_with_replacement=sample_with_replacement,
            test_clients=test_clients,
            verbose=verbose,
            seed=seed
        )

        self.lr_lambda = lr_lambda

    def mix(self):
        self.sample_clients()

        clients_losses = []
        for client in self.sampled_clients:
            client_losses = client.step()
            clients_losses.append(client_losses)

        clients_losses = torch.tensor(clients_losses)

        for learner_id, learner in enumerate(self.global_learners_ensemble):
            learners = [client.learners_ensemble[learner_id] for client in self.clients]

            average_learners(
                learners=learners,
                target_learner=learner,
                weights=self.clients_weights,
                average_gradients=True
            )

        # update parameters
        self.global_learners_ensemble.optimizer_step()

        # update clients weights
        self.clients_weights += self.lr_lambda * clients_losses.mean(dim=1)
        self.clients_weights = simplex_projection(self.clients_weights)

        # assign the updated model to all clients
        self.update_clients()

        self.c_round += 1

        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()
        return tr_acc, tr_round , test_acc, test_round
class FFLAggregator(CentralizedAggregator):
    """
    Implements q-FedAvg from
     `FAIR RESOURCE ALLOCATION IN FEDERATED LEARNING`__(https://arxiv.org/pdf/1905.10497.pdf)

    """

    def __init__(
            self,
            clients,
            global_learners_ensemble,
            log_freq,
            global_train_logger,
            global_test_logger,
            lr,
            q=1,
            sampling_rate=1.,
            sample_with_replacement=True,
            test_clients=None,
            verbose=0,
            seed=None
    ):
        super(FFLAggregator, self).__init__(
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            log_freq=log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            sampling_rate=sampling_rate,
            sample_with_replacement=sample_with_replacement,
            test_clients=test_clients,
            verbose=verbose,
            seed=seed
        )

        self.q = q
        self.lr = lr
        assert self.sample_with_replacement, 'FFLAggregator only support sample with replacement'

    def mix(self):
        self.sample_clients()

        hs = 0
        for client in self.sampled_clients:
            hs += client.step(lr=self.lr)

        hs /= (self.lr * len(self.sampled_clients))  # take account for the lr used inside optimizer

        for learner_id, learner in enumerate(self.global_learners_ensemble):
            learners = [client.learners_ensemble[learner_id] for client in self.sampled_clients]
            average_learners(
                learners=learners,
                target_learner=learner,
                weights=hs * torch.ones(len(learners)),
                average_params=False,
                average_gradients=True
            )

        # update parameters
        self.global_learners_ensemble.optimizer_step()

        # assign the updated model to all clients
        self.update_clients()

        self.c_round += 1

        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()
        return tr_acc, tr_round , test_acc, test_round


class DecentralizedAggregator(Aggregator):
    def __init__(
            self,
            clients,
            global_learners_ensemble,
            mixing_matrix,
            log_freq,
            global_train_logger,
            global_test_logger,
            sampling_rate=1.,
            sample_with_replacement=True,
            test_clients=None,
            verbose=0,
            seed=None):

        super(DecentralizedAggregator, self).__init__(
            clients=clients,
            global_learners_ensemble=global_learners_ensemble,
            log_freq=log_freq,
            global_train_logger=global_train_logger,
            global_test_logger=global_test_logger,
            sampling_rate=sampling_rate,
            sample_with_replacement=sample_with_replacement,
            test_clients=test_clients,
            verbose=verbose,
            seed=seed
        )

        self.mixing_matrix = mixing_matrix
        assert self.sampling_rate >= 1, "partial sampling is not supported with DecentralizedAggregator"

    def update_clients(self):
        pass

    def mix(self):
        # update local models
        for client in self.clients:
            client.step()

        # mix models
        mixing_matrix = torch.tensor(
            self.mixing_matrix.copy(),
            dtype=torch.float32,
            device=self.device
        )

        for learner_id, global_learner in enumerate(self.global_learners_ensemble):
            state_dicts = [client.learners_ensemble[learner_id].model.state_dict() for client in self.clients]

            for key, param in global_learner.model.state_dict().items():
                shape_ = param.shape
                models_params = torch.zeros(self.n_clients, int(np.prod(shape_)), device=self.device)

                for ii, sd in enumerate(state_dicts):
                    models_params[ii] = sd[key].view(1, -1)

                models_params = mixing_matrix @ models_params

                for ii, sd in enumerate(state_dicts):
                    sd[key] = models_params[ii].view(shape_)

            for client_id, client in enumerate(self.clients):
                client.learners_ensemble[learner_id].model.load_state_dict(state_dicts[client_id])

        self.c_round += 1

        if self.c_round % self.log_freq == 0:
            tr_acc, tr_round , test_acc, test_round = self.write_logs()
        return tr_acc, tr_round , test_acc, test_round
def cosine_similarity(A, B):
    dot_product = np.dot(A, B)
    norm_a = np.linalg.norm(A)
    norm_b = np.linalg.norm(B)
    return dot_product / (norm_a * norm_b)


from sklearn.metrics import pairwise_distances
from sklearn.manifold import MDS
from sklearn.cluster import KMeans
import numpy as np

def perform_kmeans_clustering(similarity_matrix, n_clusters, n_components=2):
    """
    Perform k-means clustering on data represented by a similarity matrix.

    Parameters:
    - similarity_matrix: A 2D numpy array where each element is the similarity between two data points.
    - n_clusters: The number of clusters to form.
    - n_components: The number of dimensions to reduce the data to using MDS before clustering.

    Returns:
    - clusters: An array of cluster assignments.
    """
    # Convert similarity to distance (assuming similarity range is [0, 1])
    distance_matrix = 1 - similarity_matrix

    # Use MDS to find a feature space representation
    mds = MDS(n_components=n_components, dissimilarity="precomputed", random_state=42)
    features = mds.fit_transform(distance_matrix)

    # Apply k-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(features)

    return clusters
