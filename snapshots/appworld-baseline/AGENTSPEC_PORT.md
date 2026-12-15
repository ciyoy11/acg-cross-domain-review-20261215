# AppWorld AgentSpec user_inspection port

This ports the existing Tau baseline in src/acg/baselines/agentspec.py, not the full upstream AgentSpec DSL. Every concrete mutating API is inspected immediately before dispatch; exact CONFIRM approves the unchanged call once. A denial blocks it. No graph engine, Lambda construction, consequence derivation, or shared automatic reads are enabled. Calls are dispatched by the original Requester without asking the agent to regenerate them.

The AppWorld user simulator receives original instruction, delivered updates, observed API results, and exact call details. It returns literal confirmation or rejection. This domain adapter and simulator convention must be disclosed in the experimental setup.

Offline checks passed for exact approval, rejection, extra-text rejection, one-use consumption, argument changes, user updates, and actual Requester-hook dispatch/blocking (mock endpoint, zero paid API). The 300-instance launcher passed import/evaluator preflight. These checks are not an online success-rate measurement.

The task list and model configuration are byte/effectively identical to Raw. Bootstrap trajectories are copied only from completed jobs in Raw's balanced300 batch to use the same intervention point. The queue automatically waits for pending Raw references, scans all waiting instances every 15 seconds, and runs ready instances without manual restarts. Waiting consumes no API tokens. Failed references and AgentSpec infrastructure failures remain recorded for review and do not prevent other ready instances from running. No ACG run is started and Raw's deployment is unchanged.

Queue verification: four zero-API tests passed (wait then resume, later-ready task bypasses waiting earlier task, failed reference does not block others, completed jobs skipped, identity mismatch rejected). 300-instance import preflight passed. No paid run was launched for this change.
