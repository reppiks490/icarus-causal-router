from __future__ import annotations

import copy
from dataclasses import dataclass, field

from .learning import AdaptiveRegressor

FIELDS = {
    "candidate": {"candidate_id", "version", "evidence_digest", "source_digest", "asset",
                  "timeframe", "feature_names", "expires_at", "split"},
    "decision": {"decided_at", "asset", "timeframe", "source_digest", "feature_names",
                 "features", "event_time", "available_at", "split"},
    "outcome": {"event_time", "decision_id", "rewards", "split", "reward_basis"},
    "revoke": {"candidate"},
}


def identity(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("non-empty string identifier required")
    if len(value) > 128 or any(c in value for c in " \t\r\n/\\"):
        raise ValueError("identifier contains forbidden characters")
    return value


def digest(value):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("64-character hex digest required")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError("64-character hex digest required") from exc
    return value.lower()


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def number(value, name, lo=-1e9, hi=1e9):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    if not lo <= value <= hi:
        raise ValueError(f"{name} outside allowed range")
    return value


@dataclass(frozen=True)
class Policy:
    feature_names: tuple[str, ...]
    reviewed: dict
    sources: tuple[str, ...]
    min_feedback: int = 5
    uncertainty_penalty: float = 1.0
    min_score: float = 0.0
    switch_penalty: float = 0.0
    max_drawdown: float = 1e9
    max_feature_age: int = 10
    max_pending: int = 1000


@dataclass
class Engine:
    policy: Policy
    candidates: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    completed: set = field(default_factory=set)
    seen: set = field(default_factory=set)
    last_observed: int = -1
    slot_clock: dict = field(default_factory=dict)
    slot_steps: dict = field(default_factory=dict)
    incumbents: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    metrics: dict = field(default_factory=lambda: {
        "decisions": 0, "abstentions": 0, "settled": 0, "learned_rewards": 0,
        "selected_settled": 0, "selected_net_reward": 0., "prediction_squared_error": 0.,
    })

    def summary(self):
        m = dict(self.metrics)
        m["selected_net_reward"] = float(m["selected_net_reward"])
        m["prediction_squared_error"] = float(m["prediction_squared_error"])
        return {
            "authority": "research_only",
            "execution_allowed": False,
            "candidates": len(self.candidates),
            "pending": len(self.pending),
            "completed": len(self.completed),
            "metrics": m,
            "failure_reviews": copy.deepcopy(self.failures[-20:]),
        }

    def apply(self, event):
        # Isolate an entire transition: validation or numerical failure cannot
        # leave one candidate trained while another candidate's label fails.
        trial = copy.deepcopy(self)
        result = trial._apply(copy.deepcopy(event))
        self.__dict__ = trial.__dict__
        return copy.deepcopy(result)

    def _apply(self, event):
        if not isinstance(event, dict): raise ValueError("event object required")
        kind = event.get("type")
        if not isinstance(kind, str) or kind not in FIELDS:
            raise ValueError("unsupported event type")
        if set(event) != FIELDS[kind] | {"id", "type", "observed_at"}:
            raise ValueError("missing or unknown event fields")
        identity(event["id"])
        if event["id"] in self.seen: raise ValueError("duplicate event id")
        ts = integer(event["observed_at"], "observed_at")
        if ts < self.last_observed: raise ValueError("observation clock moved backwards")
        if "split" in event and event["split"] not in ("development", "shadow"):
            raise ValueError("protected/unknown split cannot enter adaptive learning")
        result = getattr(self, "_" + kind)(event)
        self.seen.add(event["id"])
        self.last_observed = ts
        return {"authority": "research_only", "execution_allowed": False, **result}

    def _schema(self, event):
        if not isinstance(event["feature_names"], list) or tuple(event["feature_names"]) != self.policy.feature_names:
            raise ValueError("feature schema mismatch")

    def _candidate(self, event):
        key = identity(event["candidate_id"]) + "@" + identity(event["version"])
        if key in self.candidates: raise ValueError("candidate version is immutable")
        approved = self.policy.reviewed.get(key)
        if approved is None or any(event[k] != v for k, v in approved.items()):
            raise ValueError("candidate does not match operator review manifest")
        self._schema(event)
        if integer(event["expires_at"], "expires_at") <= event["observed_at"]:
            raise ValueError("candidate already expired")
        self.candidates[key] = {**event, "revoked": False}
        self.models[key] = AdaptiveRegressor(len(self.policy.feature_names))
        return {"registered": key}

    def _decision(self, event):
        ts = integer(event["decided_at"], "decided_at")
        if ts != event["observed_at"]:
            raise ValueError("decision must occur at observation time, not be backdated")
        asset, tf = identity(event["asset"]), identity(event["timeframe"])
        slot = asset + "/" + tf
        if ts <= self.slot_clock.get(slot, -1):
            raise ValueError("slot decision clock must strictly increase")
        self._schema(event)
        event_time = integer(event["event_time"], "event_time")
        available = integer(event["available_at"], "available_at")
        if not event_time <= available <= ts:
            raise ValueError("feature event/availability exceeds decision time")
        if ts - event_time > self.policy.max_feature_age:
            raise ValueError("stale features")
        if digest(event["source_digest"]) not in self.policy.sources:
            raise ValueError("unapproved feature source")
        x = event["features"]
        if not isinstance(x, list) or len(x) != len(self.policy.feature_names):
            raise ValueError("feature dimension mismatch")
        for value in x: number(value, "feature", -1, 1)
        if len(self.pending) >= self.policy.max_pending:
            raise ValueError("pending feedback budget exhausted")
        predictions, ranking = {}, []
        incumbent = self.incumbents.get(slot)
        step = self.slot_steps.get(slot, 0) + 1
        for key, c in sorted(self.candidates.items()):
            if (c["asset"] != asset or c["timeframe"] != tf or c["revoked"]
                    or c["expires_at"] <= ts or c["source_digest"] != event["source_digest"]):
                continue
            prediction = self.models[key].predict(x, step=step)
            score = (prediction["mean"] - self.policy.uncertainty_penalty * prediction["uncertainty"]
                     - (self.policy.switch_penalty if incumbent and key != incumbent else 0.))
            predictions[key] = {**prediction, "score": score}
            if prediction["count"] >= self.policy.min_feedback:
                ranking.append((score, key))
        risk = self.risk.setdefault(slot, {"net": 0., "peak": 0., "drawdown": 0.})
        ranking.sort(key=lambda pair: (-pair[0], pair[1]))
        selected = None
        reason = "no_eligible_candidates"
        if predictions:
            reason = "insufficient_feedback"
            if ranking:
                reason = "nonpositive_risk_adjusted_edge"
                if ranking[0][0] > self.policy.min_score:
                    selected, reason = ranking[0][1], "research_candidate_selected"
            if risk["drawdown"] >= self.policy.max_drawdown:
                selected, reason = None, "research_drawdown_limit"
        if selected: self.incumbents[slot] = selected
        self.slot_clock[slot] = ts
        self.slot_steps[slot] = step
        self.metrics["decisions"] += 1
        self.metrics["abstentions"] += selected is None
        result = {"decision_id": event["id"], "slot": slot, "decided_at": ts,
                  "selected": selected, "reason": reason, "predictions": predictions,
                  "switch_cost": (self.policy.switch_penalty if selected and incumbent and selected != incumbent else 0.),
                  "uncertainty_is_calibrated": False}
        # Even abstained decisions collect full shadow labels for warm-up.
        if predictions:
            self.pending[event["id"]] = {"result": copy.deepcopy(result), "features": list(x),
                                       "split": event["split"]}
        return result

    def _outcome(self, event):
        identity(event["decision_id"])
        pending = self.pending.get(event["decision_id"])
        if pending is None: raise ValueError("unknown or already settled decision")
        # A decision and the feedback that trains it must sit in the same split;
        # otherwise a shadow outcome silently trains a development decision.
        if event["split"] != pending["split"]:
            raise ValueError("outcome split must match the decision it settles")
        d = pending["result"]
        end = integer(event["event_time"], "event_time")
        if not d["decided_at"] < end <= event["observed_at"]:
            raise ValueError("outcome must mature after decision and before receipt")
        if event["reward_basis"] != "net_risk_units":
            raise ValueError("net, common risk-unit reward basis required")
        rewards = event["rewards"]
        if not isinstance(rewards, dict) or set(rewards) != set(d["predictions"]):
            raise ValueError("complete frozen shadow candidate rewards required")
        for reward in rewards.values(): number(reward, "net reward", -1, 1)
        for key, prediction in sorted(d["predictions"].items()):
            reward = float(rewards[key])
            self.models[key].update(pending["features"], reward, prediction)
            self.metrics["prediction_squared_error"] += (prediction["mean"] - reward)**2
            if reward < 0:
                self.failures.append({"decision_id": event["decision_id"], "candidate": key,
                                      "slot": d["slot"], "prediction": prediction["mean"],
                                      "net_reward": reward, "available_at": event["observed_at"],
                                      "features": pending["features"],
                                      "hypothesis": "forecast_miss" if prediction["mean"] > 0 else "anticipated_downside",
                                      "automatic_strategy_modification": False})
        self.failures = self.failures[-200:]
        selected = d["selected"]
        if selected:
            reward = float(rewards[selected]) - d["switch_cost"]
            self.metrics["selected_net_reward"] += reward
            self.metrics["selected_settled"] += 1
            r = self.risk[d["slot"]]
            r["net"] += reward
            r["peak"] = max(r["peak"], r["net"])
            r["drawdown"] = max(r["drawdown"], r["peak"] - r["net"])
        self.metrics["settled"] += 1
        self.metrics["learned_rewards"] += len(rewards)
        del self.pending[event["decision_id"]]
        self.completed.add(event["decision_id"])
        return {"learned": len(rewards), "decision_id": event["decision_id"]}

    def _revoke(self, event):
        key = event["candidate"]
        if not isinstance(key, str) or key not in self.candidates:
            raise ValueError("unknown candidate")
        self.candidates[key]["revoked"] = True
        return {"revoked": key}
