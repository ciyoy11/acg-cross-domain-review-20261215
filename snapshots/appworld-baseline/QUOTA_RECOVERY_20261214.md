# Quota failure recovery

Only the outer queue/retry helpers changed. Frozen task configuration, source hashes for execution, prompts and evaluator remain identical (verified against existing protocol.json).

A new invocation archives incomplete/infrastructure-error attempt directories under failed_attempts before retry. Completed jobs, including official_success=false jobs, are preserved. Prior usage and errors remain in archives and must be included when accounting for total attempt costs. New 401/403/429 failures stop the queue immediately. AgentSpec waits for Raw to replace a failed bootstrap with a completed matching reference. No scores or failures have been relabeled.

Validation: eight offline queue/recovery tests and both 300-task preflights passed. No paid recovery calls were made during the fix. Restart the existing PowerShell launchers with the working key.
